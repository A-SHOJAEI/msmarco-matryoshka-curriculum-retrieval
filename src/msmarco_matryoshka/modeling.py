from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class EncoderBatch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor


class HashTextEncoder(nn.Module):
    """
    Lightweight text encoder for smoke tests and offline development.
    """

    def __init__(self, vocab_size: int, embed_dim: int):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.embed_dim = int(embed_dim)
        self.embedding = nn.EmbeddingBag(self.vocab_size, self.embed_dim, mode="mean")

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-zA-Z0-9_]+", text.lower())

    @staticmethod
    def _stable_hash(token: str) -> int:
        import hashlib

        digest = hashlib.sha1(token.encode("utf-8")).hexdigest()
        return int(digest[:16], 16)

    def batch_encode(self, texts: list[str], device: torch.device) -> EncoderBatch:
        ids: list[int] = []
        offsets = [0]
        for t in texts:
            toks = self._tokenize(t)
            hashed = [self._stable_hash(tok) % self.vocab_size for tok in toks] or [0]
            ids.extend(hashed)
            offsets.append(offsets[-1] + len(hashed))

        input_ids = torch.tensor(ids, dtype=torch.long, device=device)
        attention = torch.tensor(offsets[:-1], dtype=torch.long, device=device)
        return EncoderBatch(input_ids=input_ids, attention_mask=attention)

    def forward(self, batch: EncoderBatch) -> torch.Tensor:
        return self.embedding(batch.input_ids, batch.attention_mask)


class TransformerTextEncoder(nn.Module):
    def __init__(self, model_name: str):
        super().__init__()
        try:
            from transformers import AutoModel, AutoTokenizer
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "transformers is required for transformer encoder mode; install dependencies"
            ) from exc

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.encoder = AutoModel.from_pretrained(model_name)

    @property
    def hidden_size(self) -> int:
        return int(self.encoder.config.hidden_size)

    def batch_encode(
        self,
        texts: list[str],
        device: torch.device,
        max_length: int,
    ) -> EncoderBatch:
        enc = self.tokenizer(
            texts,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=max_length,
        )
        return EncoderBatch(
            input_ids=enc["input_ids"].to(device),
            attention_mask=enc["attention_mask"].to(device),
        )

    def forward(self, batch: EncoderBatch) -> torch.Tensor:
        out = self.encoder(input_ids=batch.input_ids, attention_mask=batch.attention_mask)
        hidden = out.last_hidden_state
        mask = batch.attention_mask.unsqueeze(-1).float()
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return pooled


class TextTower(nn.Module):
    def __init__(self, encoder_type: str, encoder_cfg: dict[str, Any], output_dim: int):
        super().__init__()
        self.encoder_type = encoder_type
        self.output_dim = int(output_dim)

        if encoder_type == "hash":
            vocab_size = int(encoder_cfg.get("hash_vocab_size", 50_000))
            embed_dim = int(encoder_cfg.get("hash_embed_dim", 256))
            self.base = HashTextEncoder(vocab_size=vocab_size, embed_dim=embed_dim)
            hidden_size = embed_dim
        elif encoder_type == "transformer":
            model_name = encoder_cfg["model_name"]
            self.base = TransformerTextEncoder(model_name=model_name)
            hidden_size = self.base.hidden_size
        else:
            raise RuntimeError(f"Unsupported encoder type: {encoder_type}")

        self.proj = nn.Linear(hidden_size, self.output_dim) if hidden_size != self.output_dim else nn.Identity()
        self.norm = nn.LayerNorm(self.output_dim)

    def encode(
        self,
        texts: list[str],
        device: torch.device,
        max_length: int,
    ) -> torch.Tensor:
        if self.encoder_type == "hash":
            batch = self.base.batch_encode(texts, device=device)
        else:
            batch = self.base.batch_encode(texts, device=device, max_length=max_length)
        hidden = self.base(batch)
        emb = self.norm(self.proj(hidden))
        return emb


class DualEncoder(nn.Module):
    def __init__(
        self,
        encoder_type: str,
        encoder_cfg: dict[str, Any],
        embedding_dim: int,
        matryoshka_dims: list[int],
        use_matryoshka: bool,
    ):
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.matryoshka_dims = sorted({int(d) for d in matryoshka_dims})
        self.use_matryoshka = bool(use_matryoshka)

        if self.embedding_dim not in self.matryoshka_dims:
            self.matryoshka_dims.append(self.embedding_dim)
            self.matryoshka_dims = sorted(self.matryoshka_dims)

        self.query_tower = TextTower(encoder_type=encoder_type, encoder_cfg=encoder_cfg, output_dim=self.embedding_dim)
        self.passage_tower = TextTower(encoder_type=encoder_type, encoder_cfg=encoder_cfg, output_dim=self.embedding_dim)

    def encode_queries(self, texts: list[str], device: torch.device, max_length: int) -> torch.Tensor:
        return self.query_tower.encode(texts=texts, device=device, max_length=max_length)

    def encode_passages(self, texts: list[str], device: torch.device, max_length: int) -> torch.Tensor:
        return self.passage_tower.encode(texts=texts, device=device, max_length=max_length)

    def active_dims(self) -> list[int]:
        if self.use_matryoshka:
            return [d for d in self.matryoshka_dims if d <= self.embedding_dim]
        return [self.embedding_dim]


def contrastive_loss(
    q: torch.Tensor,
    pos: torch.Tensor,
    neg: torch.Tensor,
    temperature: float,
    inbatch_weight: float,
) -> torch.Tensor:
    q = F.normalize(q, dim=1)
    pos = F.normalize(pos, dim=1)
    neg = F.normalize(neg, dim=1)

    logits_inbatch = (q @ pos.T) / temperature
    labels = torch.arange(q.size(0), device=q.device)
    inbatch = F.cross_entropy(logits_inbatch, labels)

    pair_pos = (q * pos).sum(dim=1, keepdim=True) / temperature
    pair_neg = (q * neg).sum(dim=1, keepdim=True) / temperature
    pair_logits = torch.cat([pair_pos, pair_neg], dim=1)
    pair_labels = torch.zeros(q.size(0), dtype=torch.long, device=q.device)
    pair = F.cross_entropy(pair_logits, pair_labels)

    return inbatch_weight * inbatch + (1.0 - inbatch_weight) * pair


def matryoshka_loss(
    q_full: torch.Tensor,
    pos_full: torch.Tensor,
    neg_full: torch.Tensor,
    dims: list[int],
    temperature: float,
    inbatch_weight: float,
) -> torch.Tensor:
    losses = []
    for d in dims:
        q = q_full[:, :d]
        p = pos_full[:, :d]
        n = neg_full[:, :d]
        losses.append(contrastive_loss(q=q, pos=p, neg=n, temperature=temperature, inbatch_weight=inbatch_weight))
    return torch.stack(losses).mean()


def build_model(training_cfg: dict[str, Any], experiment_cfg: dict[str, Any]) -> DualEncoder:
    encoder_cfg = training_cfg.get("encoder", {})
    encoder_type = encoder_cfg.get("type", "transformer")
    embedding_dim = int(training_cfg.get("embedding_dim", 768))
    mat_dims = [int(x) for x in training_cfg.get("matryoshka_dims", [128, 256, 768])]
    use_matryoshka = bool(experiment_cfg.get("use_matryoshka", True))
    return DualEncoder(
        encoder_type=encoder_type,
        encoder_cfg=encoder_cfg,
        embedding_dim=embedding_dim,
        matryoshka_dims=mat_dims,
        use_matryoshka=use_matryoshka,
    )


def save_checkpoint(
    model: DualEncoder,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    step: int,
    checkpoint_path: str,
    metadata: dict[str, Any],
) -> None:
    payload = {
        "epoch": int(epoch),
        "step": int(step),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "metadata": metadata,
    }
    torch.save(payload, checkpoint_path)


def load_checkpoint(model: DualEncoder, checkpoint_path: str, map_location: str = "cpu") -> dict[str, Any]:
    payload = torch.load(checkpoint_path, map_location=map_location)
    model.load_state_dict(payload["model_state"])
    return payload
