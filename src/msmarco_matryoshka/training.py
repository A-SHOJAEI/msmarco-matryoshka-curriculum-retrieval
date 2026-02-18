from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .modeling import build_model, matryoshka_loss, save_checkpoint
from .utils import atomic_write_json, ensure_dir, set_global_seed


def _make_grad_scaler(use_amp: bool):
    if not use_amp:
        return None
    # Torch AMP APIs moved across versions; support both entry points.
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=True)
        except TypeError:
            return torch.amp.GradScaler(enabled=True)
    if hasattr(torch.cuda, "amp") and hasattr(torch.cuda.amp, "GradScaler"):
        return torch.cuda.amp.GradScaler(enabled=True)
    return None


def _resolve_device(cfg: dict[str, Any]) -> torch.device:
    requested = cfg.get("device", "auto")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _batched_text_encoding(
    model,
    texts: list[str],
    batch_size: int,
    device: torch.device,
    max_length: int,
    is_query: bool,
) -> torch.Tensor:
    out: list[torch.Tensor] = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            if is_query:
                emb = model.encode_queries(chunk, device=device, max_length=max_length)
            else:
                emb = model.encode_passages(chunk, device=device, max_length=max_length)
            out.append(emb.detach().cpu())
    return torch.cat(out, dim=0)


def _mine_hard_negatives(
    model,
    triples_df: pd.DataFrame,
    cfg: dict[str, Any],
    device: torch.device,
) -> list[str]:
    max_rows = int(cfg.get("hard_negative_mining_subset", 50_000))
    batch_size = int(cfg.get("eval_batch_size", 256))
    top_k = int(cfg.get("hard_negative_top_k", 20))
    q_len = int(cfg.get("max_query_len", 32))
    p_len = int(cfg.get("max_passage_len", 180))

    if len(triples_df) > max_rows:
        triples_used = triples_df.iloc[:max_rows].copy()
    else:
        triples_used = triples_df

    query_texts = triples_used["query_text"].tolist()
    pos_texts = triples_used["positive_text"].tolist()

    q = _batched_text_encoding(
        model,
        query_texts,
        batch_size=batch_size,
        device=device,
        max_length=q_len,
        is_query=True,
    )
    p = _batched_text_encoding(
        model,
        pos_texts,
        batch_size=batch_size,
        device=device,
        max_length=p_len,
        is_query=False,
    )

    q = torch.nn.functional.normalize(q, dim=1)
    p = torch.nn.functional.normalize(p, dim=1)

    try:
        import faiss

        index = faiss.IndexFlatIP(p.shape[1])
        index.add(p.numpy().astype(np.float32))
        sims, idx = index.search(q.numpy().astype(np.float32), min(top_k + 1, len(pos_texts)))
        del sims

        mined = triples_df["negative_text"].tolist()
        for i in range(len(triples_used)):
            candidates = idx[i].tolist()
            replacement = None
            for cand in candidates:
                if cand != i:
                    replacement = pos_texts[cand]
                    break
            if replacement is not None:
                mined[i] = replacement
        return mined
    except Exception:
        # Deterministic fallback if FAISS is unavailable.
        sim = q @ p.T
        values, indices = torch.topk(sim, k=min(top_k + 1, sim.shape[1]), dim=1)
        del values

        mined = triples_df["negative_text"].tolist()
        for i in range(len(triples_used)):
            replacement = None
            for cand in indices[i].tolist():
                if cand != i:
                    replacement = pos_texts[cand]
                    break
            if replacement is not None:
                mined[i] = replacement
        return mined


def _train_one_experiment(
    experiment_cfg: dict[str, Any],
    train_df: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, Any]:
    training_cfg = config["training"]
    project_cfg = config["project"]
    paths_cfg = config["paths"]

    exp_name = experiment_cfg["name"]
    seed = int(project_cfg["seed"])
    deterministic = bool(project_cfg.get("deterministic", True))
    set_global_seed(seed, deterministic=deterministic)

    device = _resolve_device(training_cfg)
    model = build_model(training_cfg, experiment_cfg).to(device)

    lr = float(training_cfg.get("lr", 2e-5))
    weight_decay = float(training_cfg.get("weight_decay", 0.01))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    epochs = int(training_cfg.get("epochs", 2))
    batch_size = int(training_cfg.get("batch_size", 32))
    grad_accum = int(training_cfg.get("grad_accum_steps", 1))
    amp_requested = bool(training_cfg.get("amp", True)) and device.type == "cuda"
    scaler = _make_grad_scaler(amp_requested)
    amp = amp_requested and scaler is not None
    if amp_requested and not amp:
        print("[train] AMP requested but GradScaler is unavailable; falling back to fp32.")

    q_len = int(training_cfg.get("max_query_len", 32))
    p_len = int(training_cfg.get("max_passage_len", 180))
    temperature = float(training_cfg.get("temperature", 0.05))
    inbatch_weight = float(training_cfg.get("inbatch_weight", 0.7))

    refresh_epoch = int(training_cfg.get("hard_negative_refresh_epoch", 1))
    refresh_every = int(training_cfg.get("hard_negative_refresh_every", 1))

    use_curriculum = bool(experiment_cfg.get("use_curriculum", True))

    exp_dir = ensure_dir(Path(paths_cfg["artifacts_dir"]) / "checkpoints" / exp_name)
    log_path = exp_dir / "train_log.json"
    ckpt_path = exp_dir / "model.pt"

    negatives = train_df["negative_text"].tolist()
    history: list[dict[str, Any]] = []

    rng = np.random.default_rng(seed)
    step = 0
    t_start = time.time()

    for epoch in range(epochs):
        if use_curriculum and epoch >= refresh_epoch and (epoch - refresh_epoch) % max(refresh_every, 1) == 0:
            negatives = _mine_hard_negatives(model=model, triples_df=train_df, cfg=training_cfg, device=device)

        model.train()
        order = rng.permutation(len(train_df))
        running_loss = 0.0
        batches = 0

        optimizer.zero_grad(set_to_none=True)

        for b_start in tqdm(range(0, len(order), batch_size), desc=f"train:{exp_name}:epoch{epoch}"):
            idx = order[b_start : b_start + batch_size]
            q_texts = train_df.iloc[idx]["query_text"].tolist()
            p_texts = train_df.iloc[idx]["positive_text"].tolist()
            n_texts = [negatives[i] for i in idx]

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                q = model.encode_queries(q_texts, device=device, max_length=q_len)
                p = model.encode_passages(p_texts, device=device, max_length=p_len)
                n = model.encode_passages(n_texts, device=device, max_length=p_len)

                dims = model.active_dims()
                loss = matryoshka_loss(
                    q_full=q,
                    pos_full=p,
                    neg_full=n,
                    dims=dims,
                    temperature=temperature,
                    inbatch_weight=inbatch_weight,
                )
                loss = loss / grad_accum

            if amp:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if ((batches + 1) % grad_accum) == 0:
                if amp:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            running_loss += float(loss.detach().cpu().item()) * grad_accum
            batches += 1
            step += 1

        if batches % grad_accum != 0:
            if amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        epoch_loss = running_loss / max(batches, 1)
        history.append(
            {
                "epoch": epoch,
                "loss": epoch_loss,
                "use_curriculum": use_curriculum,
                "active_dims": model.active_dims(),
            }
        )

    wall_seconds = time.time() - t_start

    metadata = {
        "experiment": experiment_cfg,
        "training": training_cfg,
        "project": project_cfg,
        "history": history,
        "wall_seconds": wall_seconds,
        "device": str(device),
    }

    save_checkpoint(
        model=model,
        optimizer=optimizer,
        epoch=epochs - 1,
        step=step,
        checkpoint_path=str(ckpt_path),
        metadata=metadata,
    )
    atomic_write_json(metadata, log_path)

    return {
        "experiment": exp_name,
        "checkpoint": str(ckpt_path),
        "epochs": epochs,
        "steps": step,
        "final_loss": history[-1]["loss"] if history else None,
        "wall_seconds": wall_seconds,
    }


def run_training(config: dict[str, Any]) -> dict[str, Any]:
    train_path = Path(config["paths"]["processed_data_dir"]) / "train_triples.parquet"
    if not train_path.exists():
        raise RuntimeError(
            f"Missing processed training data: {train_path}. Run data pipeline first."
        )

    train_df = pd.read_parquet(train_path)
    required_cols = ["query_text", "positive_text", "negative_text"]
    missing = [c for c in required_cols if c not in train_df.columns]
    if missing:
        raise RuntimeError(f"train_triples.parquet missing columns: {missing}")

    max_train_examples = int(config["training"].get("max_train_examples", len(train_df)))
    train_df = train_df.iloc[:max_train_examples].reset_index(drop=True)

    dense_experiments = [
        exp for exp in config["experiments"] if exp.get("type", "dense") == "dense"
    ]
    if not dense_experiments:
        raise RuntimeError("No dense experiments configured for training")

    summaries = []
    for exp in dense_experiments:
        summaries.append(_train_one_experiment(exp, train_df, config))

    out = {
        "train_rows": int(len(train_df)),
        "experiments_trained": summaries,
    }
    atomic_write_json(out, Path(config["paths"]["artifacts_dir"]) / "train_summary.json")
    return out
