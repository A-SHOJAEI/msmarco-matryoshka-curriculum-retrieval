from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .modeling import build_model, load_checkpoint
from .reporting import render_report
from .utils import atomic_write_json, atomic_write_text


def _dcg(rels: list[int], k: int) -> float:
    score = 0.0
    for i, rel in enumerate(rels[:k], start=1):
        score += (2**rel - 1) / math.log2(i + 1)
    return score


def _rankings_to_metrics(
    rankings: dict[str, list[str]],
    qrels: dict[str, dict[str, int]],
    mrr_k: int = 10,
) -> tuple[dict[str, float], dict[str, float]]:
    rr_map: dict[str, float] = {}
    ndcg_vals: list[float] = []
    r100_vals: list[float] = []
    r1000_vals: list[float] = []

    for qid, ranked_docs in rankings.items():
        rels = qrels.get(qid, {})
        if not rels:
            rr_map[qid] = 0.0
            ndcg_vals.append(0.0)
            r100_vals.append(0.0)
            r1000_vals.append(0.0)
            continue

        rr = 0.0
        for rank, pid in enumerate(ranked_docs[:mrr_k], start=1):
            if rels.get(pid, 0) > 0:
                rr = 1.0 / rank
                break
        rr_map[qid] = rr

        ranked_rels_10 = [rels.get(pid, 0) for pid in ranked_docs[:10]]
        dcg10 = _dcg(ranked_rels_10, 10)
        ideal = sorted(rels.values(), reverse=True)
        idcg10 = _dcg(ideal, 10)
        ndcg_vals.append(0.0 if idcg10 == 0 else dcg10 / idcg10)

        total_rel = sum(1 for v in rels.values() if v > 0)
        if total_rel == 0:
            r100_vals.append(0.0)
            r1000_vals.append(0.0)
        else:
            hit100 = sum(1 for pid in ranked_docs[:100] if rels.get(pid, 0) > 0)
            hit1000 = sum(1 for pid in ranked_docs[:1000] if rels.get(pid, 0) > 0)
            r100_vals.append(hit100 / total_rel)
            r1000_vals.append(hit1000 / total_rel)

    rr_vals = np.array(list(rr_map.values()), dtype=np.float64)
    metrics = {
        "mrr@10": float(rr_vals.mean()) if len(rr_vals) else 0.0,
        "ndcg@10": float(np.mean(ndcg_vals)) if ndcg_vals else 0.0,
        "recall@100": float(np.mean(r100_vals)) if r100_vals else 0.0,
        "recall@1000": float(np.mean(r1000_vals)) if r1000_vals else 0.0,
    }
    return metrics, rr_map


def _bootstrap_ci(values: np.ndarray, seed: int, n_samples: int = 1000, alpha: float = 0.95) -> list[float]:
    if len(values) == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    idx = np.arange(len(values))
    means = np.empty(n_samples, dtype=np.float64)
    for i in range(n_samples):
        sample_idx = rng.choice(idx, size=len(values), replace=True)
        means[i] = values[sample_idx].mean()
    low_q = (1.0 - alpha) / 2.0
    high_q = 1.0 - low_q
    return [float(np.quantile(means, low_q)), float(np.quantile(means, high_q))]


def _paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    seed: int,
    n_samples: int = 1000,
    alpha: float = 0.95,
) -> tuple[float, list[float]]:
    if len(a) != len(b):
        raise RuntimeError("Paired bootstrap requires equal-length vectors")
    if len(a) == 0:
        return 0.0, [0.0, 0.0]

    delta = a - b
    delta_mean = float(delta.mean())

    rng = np.random.default_rng(seed)
    idx = np.arange(len(delta))
    sampled = np.empty(n_samples, dtype=np.float64)
    for i in range(n_samples):
        sample_idx = rng.choice(idx, size=len(delta), replace=True)
        sampled[i] = delta[sample_idx].mean()

    low_q = (1.0 - alpha) / 2.0
    high_q = 1.0 - low_q
    ci = [float(np.quantile(sampled, low_q)), float(np.quantile(sampled, high_q))]
    return delta_mean, ci


def _load_eval_tables(processed_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    corpus = pd.read_parquet(processed_dir / "corpus.parquet")
    queries = pd.read_parquet(processed_dir / "dev_queries.parquet")
    qrels = pd.read_parquet(processed_dir / "dev_qrels.parquet")
    candidates = pd.read_parquet(processed_dir / "dev_candidates.parquet")
    return corpus, queries, qrels, candidates


def _qrels_dict(qrels_df: pd.DataFrame) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = defaultdict(dict)
    for _, row in qrels_df.iterrows():
        out[str(row["query_id"])][str(row["passage_id"])] = int(row["relevance"])
    return out


def _bm25_from_candidates(candidates_df: pd.DataFrame, queries_df: pd.DataFrame) -> dict[str, list[str]]:
    rankings: dict[str, list[str]] = {}
    grouped = candidates_df.groupby("query_id", sort=False)
    for qid, frame in grouped:
        sub = frame.sort_values(by=["rank", "score"], ascending=[True, False])
        rankings[str(qid)] = [str(x) for x in sub["passage_id"].tolist()]

    # Ensure every query id appears.
    for qid in queries_df["query_id"].astype(str).tolist():
        rankings.setdefault(str(qid), [])

    return rankings


def _bm25_with_pyserini(
    corpus_df: pd.DataFrame,
    queries_df: pd.DataFrame,
    eval_cfg: dict[str, Any],
    artifacts_dir: Path,
) -> dict[str, list[str]]:
    try:
        from pyserini.search.lucene import LuceneSearcher
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("pyserini is not installed") from exc

    pyserini_cfg = eval_cfg.get("pyserini", {})
    index_dir = Path(pyserini_cfg.get("index_dir", artifacts_dir / "bm25_pyserini_index"))
    docs_dir = index_dir.parent / f"{index_dir.name}_docs"
    docs_jsonl = docs_dir / "docs.jsonl"

    if not index_dir.exists():
        docs_dir.mkdir(parents=True, exist_ok=True)
        with docs_jsonl.open("w", encoding="utf-8") as f:
            for _, row in corpus_df.iterrows():
                payload = {
                    "id": str(row["passage_id"]),
                    "contents": str(row["passage_text"]),
                }
                f.write(json.dumps(payload, ensure_ascii=True) + "\n")

        threads = str(int(pyserini_cfg.get("threads", 8)))
        cmd = [
            sys.executable,
            "-m",
            "pyserini.index.lucene",
            "--collection",
            "JsonCollection",
            "--input",
            str(docs_dir),
            "--index",
            str(index_dir),
            "--generator",
            "DefaultLuceneDocumentGenerator",
            "--threads",
            threads,
            "--storeRaw",
        ]
        subprocess.run(cmd, check=True)

    searcher = LuceneSearcher(str(index_dir))
    k1 = float(pyserini_cfg.get("k1", 0.82))
    b = float(pyserini_cfg.get("b", 0.68))
    searcher.set_bm25(k1=k1, b=b)

    top_k = int(eval_cfg.get("top_k", 1000))
    rankings: dict[str, list[str]] = {}
    for _, row in queries_df.iterrows():
        qid = str(row["query_id"])
        q_text = str(row["query_text"])
        hits = searcher.search(q_text, k=top_k)
        rankings[qid] = [str(h.docid) for h in hits]

    return rankings


def _resolve_bm25_rankings(
    config: dict[str, Any],
    corpus_df: pd.DataFrame,
    queries_df: pd.DataFrame,
    candidates_df: pd.DataFrame,
    artifacts_dir: Path,
) -> tuple[dict[str, list[str]], str]:
    mode = str(config["evaluation"].get("bm25_mode", "candidate_file"))
    if mode == "pyserini":
        try:
            rankings = _bm25_with_pyserini(
                corpus_df=corpus_df,
                queries_df=queries_df,
                eval_cfg=config["evaluation"],
                artifacts_dir=artifacts_dir,
            )
            return rankings, "pyserini"
        except Exception as exc:  # noqa: BLE001
            print(f"[bm25] pyserini mode failed ({exc}); falling back to candidate file baseline")
            return _bm25_from_candidates(candidates_df, queries_df), "candidate_file_fallback"

    return _bm25_from_candidates(candidates_df, queries_df), "candidate_file"


def _encode_texts(
    model,
    texts: list[str],
    is_query: bool,
    device: torch.device,
    batch_size: int,
    max_length: int,
) -> np.ndarray:
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            if is_query:
                emb = model.encode_queries(batch_texts, device=device, max_length=max_length)
            else:
                emb = model.encode_passages(batch_texts, device=device, max_length=max_length)
            emb = torch.nn.functional.normalize(emb, dim=1)
            chunks.append(emb.detach().cpu().numpy().astype(np.float32))
    return np.vstack(chunks)


def _build_faiss_index(vectors: np.ndarray, cfg: dict[str, Any]):
    try:
        import faiss
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("faiss is required for dense evaluation") from exc

    d = vectors.shape[1]
    ivf_nlist = int(cfg.get("ivf_nlist", 256))
    pq_m = int(cfg.get("pq_m", 16))
    pq_bits = int(cfg.get("pq_bits", 8))
    nprobe = int(cfg.get("nprobe", 16))

    # Fallback to exact search for tiny corpora or incompatible PQ settings.
    min_train_ivf = 39 * ivf_nlist
    min_train_pq = 39 * (2**pq_bits)
    if len(vectors) < max(min_train_ivf, min_train_pq) or d % max(pq_m, 1) != 0:
        index = faiss.IndexFlatIP(d)
        index.add(vectors)
        search_kind = "flat"
    else:
        quantizer = faiss.IndexFlatIP(d)
        index = faiss.IndexIVFPQ(quantizer, d, ivf_nlist, pq_m, pq_bits)
        index.train(vectors)
        index.add(vectors)
        index.nprobe = nprobe
        search_kind = "ivf_pq"

    mem_gb = len(faiss.serialize_index(index)) / (1024**3)
    return index, search_kind, mem_gb


def _dense_rankings_with_latency(index, query_vectors: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    lat_ms = np.empty(len(query_vectors), dtype=np.float64)
    out_idx = np.empty((len(query_vectors), top_k), dtype=np.int64)

    for i in range(len(query_vectors)):
        q = query_vectors[i : i + 1]
        t0 = time.perf_counter()
        _, idx = index.search(q, top_k)
        lat_ms[i] = (time.perf_counter() - t0) * 1000.0
        out_idx[i] = idx[0]

    return out_idx, lat_ms


def _evaluate_dense_experiment(
    config: dict[str, Any],
    exp_cfg: dict[str, Any],
    corpus_df: pd.DataFrame,
    queries_df: pd.DataFrame,
    qrels_dict: dict[str, dict[str, int]],
    bm25_rr: dict[str, float] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    paths_cfg = config["paths"]
    training_cfg = config["training"]
    eval_cfg = config["evaluation"]

    exp_name = exp_cfg["name"]
    ckpt = Path(paths_cfg["artifacts_dir"]) / "checkpoints" / exp_name / "model.pt"
    if not ckpt.exists():
        raise RuntimeError(f"Missing checkpoint for {exp_name}: {ckpt}. Run training first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(training_cfg, exp_cfg).to(device)
    _ = load_checkpoint(model, str(ckpt), map_location=str(device))

    corpus_ids = corpus_df["passage_id"].astype(str).tolist()
    corpus_texts = corpus_df["passage_text"].astype(str).tolist()
    query_ids = queries_df["query_id"].astype(str).tolist()
    query_texts = queries_df["query_text"].astype(str).tolist()

    batch_size = int(training_cfg.get("eval_batch_size", 256))
    q_len = int(training_cfg.get("max_query_len", 32))
    p_len = int(training_cfg.get("max_passage_len", 180))

    corpus_emb = _encode_texts(
        model,
        corpus_texts,
        is_query=False,
        device=device,
        batch_size=batch_size,
        max_length=p_len,
    )
    query_emb = _encode_texts(
        model,
        query_texts,
        is_query=True,
        device=device,
        batch_size=batch_size,
        max_length=q_len,
    )

    dims = [int(d) for d in exp_cfg.get("embedding_dims", [training_cfg.get("embedding_dim", 768)])]
    dims = sorted(set(dims))

    rows: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []

    for dim in dims:
        if dim > corpus_emb.shape[1]:
            continue

        c_dim = corpus_emb[:, :dim].astype(np.float32)
        q_dim = query_emb[:, :dim].astype(np.float32)

        index, search_kind, mem_gb = _build_faiss_index(c_dim, eval_cfg.get("faiss", {}))
        top_k = int(eval_cfg.get("top_k", 1000))
        idx, lat_ms = _dense_rankings_with_latency(index, q_dim, top_k)

        rankings: dict[str, list[str]] = {}
        for qi, qid in enumerate(query_ids):
            doc_ids = []
            for doc_idx in idx[qi]:
                if doc_idx < 0 or doc_idx >= len(corpus_ids):
                    continue
                doc_ids.append(corpus_ids[doc_idx])
            rankings[qid] = doc_ids

        metrics, rr_map = _rankings_to_metrics(rankings, qrels_dict)
        rr_vec = np.array([rr_map[qid] for qid in query_ids], dtype=np.float64)

        row = {
            "name": exp_name,
            "type": "dense",
            "dimension": dim,
            "search_kind": search_kind,
            "metrics": metrics,
            "ci95": {
                "mrr@10": _bootstrap_ci(rr_vec, seed=int(config["project"]["seed"]) + dim),
            },
            "latency_ms": {
                "p50": float(np.percentile(lat_ms, 50)),
                "p95": float(np.percentile(lat_ms, 95)),
            },
            "index_memory_gb": float(mem_gb),
        }
        rows.append(row)

        if bm25_rr is not None:
            bm25_vec = np.array([bm25_rr.get(qid, 0.0) for qid in query_ids], dtype=np.float64)
            delta, ci = _paired_bootstrap_ci(
                rr_vec,
                bm25_vec,
                seed=int(config["project"]["seed"]) + dim + 123,
                n_samples=int(eval_cfg.get("bootstrap_samples", 1000)),
            )
            comparisons.append(
                {
                    "system": f"{exp_name}@{dim}",
                    "baseline": "bm25_pyserini",
                    "delta_mrr@10": float(delta),
                    "ci95": ci,
                }
            )

    return rows, comparisons


def run_evaluation(config: dict[str, Any]) -> dict[str, Any]:
    paths_cfg = config["paths"]
    processed_dir = Path(paths_cfg["processed_data_dir"])
    artifacts_dir = Path(paths_cfg["artifacts_dir"])

    corpus_df, queries_df, qrels_df, candidates_df = _load_eval_tables(processed_dir)
    qrels = _qrels_dict(qrels_df)

    systems: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []

    bm25_rankings, bm25_search_kind = _resolve_bm25_rankings(
        config=config,
        corpus_df=corpus_df,
        queries_df=queries_df,
        candidates_df=candidates_df,
        artifacts_dir=artifacts_dir,
    )
    bm25_metrics, bm25_rr = _rankings_to_metrics(bm25_rankings, qrels)
    qid_order = queries_df["query_id"].astype(str).tolist()
    bm25_rr_vec = np.array([bm25_rr.get(qid, 0.0) for qid in qid_order], dtype=np.float64)
    systems.append(
        {
            "name": "bm25_pyserini",
            "type": "bm25",
            "dimension": None,
            "search_kind": bm25_search_kind,
            "metrics": bm25_metrics,
            "ci95": {
                "mrr@10": _bootstrap_ci(
                    bm25_rr_vec,
                    seed=int(config["project"]["seed"]) + 1,
                    n_samples=int(config["evaluation"].get("bootstrap_samples", 1000)),
                )
            },
            "latency_ms": {
                "p50": None,
                "p95": None,
            },
            "index_memory_gb": 0.0,
        }
    )

    dense_experiments = [e for e in config["experiments"] if e.get("type", "dense") == "dense"]
    for exp in dense_experiments:
        rows, comp = _evaluate_dense_experiment(
            config=config,
            exp_cfg=exp,
            corpus_df=corpus_df,
            queries_df=queries_df,
            qrels_dict=qrels,
            bm25_rr=bm25_rr,
        )
        systems.extend(rows)
        comparisons.extend(comp)

    result = {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "seed": int(config["project"]["seed"]),
            "data_source": config["data"]["source"],
        },
        "dataset": {
            "corpus_size": int(len(corpus_df)),
            "dev_queries": int(len(queries_df)),
            "qrels_rows": int(len(qrels_df)),
        },
        "systems": systems,
        "comparisons": comparisons,
    }

    results_path = artifacts_dir / "results.json"
    report_path = artifacts_dir / "report.md"

    atomic_write_json(result, results_path)
    atomic_write_text(render_report(result), report_path)

    return result
