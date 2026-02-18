from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from .utils import (
    atomic_write_json,
    discover_remote_checksums,
    download_file,
    ensure_dir,
    file_fingerprint,
    safe_extract_tar,
    stable_sample_indices,
    verify_file_checksum,
)


@dataclass
class CanonicalPaths:
    corpus: Path
    train_triples: Path
    dev_queries: Path
    dev_qrels: Path
    dev_candidates: Path


def _find_first(root: Path, patterns: list[str]) -> Path | None:
    for pat in patterns:
        matches = list(root.rglob(pat))
        if matches:
            return matches[0]
    return None


def _validate_schema(df: pd.DataFrame, required_cols: list[str], name: str) -> None:
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise RuntimeError(f"{name}: missing required columns {missing}")
    if df.empty:
        raise RuntimeError(f"{name}: dataframe is empty")


def _load_tsv(path: Path, names: list[str] | None = None, usecols: list[int] | None = None) -> pd.DataFrame:
    return pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=names,
        usecols=usecols,
        quoting=3,
        keep_default_na=False,
        dtype=str,
        on_bad_lines="skip",
    )


def _count_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8", errors="replace") as f:
        return sum(1 for _ in f)


def _sample_triples_to_parquet(
    input_path: Path,
    output_path: Path,
    subset_size: int,
    seed: int,
    chunk_size: int = 200_000,
) -> int:
    total = _count_lines(input_path)
    selected = stable_sample_indices(total, subset_size, seed)

    schema = pa.schema(
        [
            ("query_text", pa.string()),
            ("positive_text", pa.string()),
            ("negative_text", pa.string()),
        ]
    )

    writer: pq.ParquetWriter | None = None
    q_buf: list[str] = []
    p_buf: list[str] = []
    n_buf: list[str] = []

    next_ptr = 0
    selected_count = len(selected)

    with input_path.open("r", encoding="utf-8", errors="replace") as f:
        for row_idx, line in enumerate(tqdm(f, total=total, desc="sample-triples")):
            if next_ptr >= selected_count:
                break
            if row_idx != int(selected[next_ptr]):
                continue

            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                next_ptr += 1
                continue

            query_text = parts[0].strip()
            positive_text = parts[1].strip()
            negative_text = parts[2].strip()
            if not query_text or not positive_text or not negative_text:
                next_ptr += 1
                continue

            q_buf.append(query_text)
            p_buf.append(positive_text)
            n_buf.append(negative_text)
            next_ptr += 1

            if len(q_buf) >= chunk_size:
                table = pa.Table.from_arrays(
                    [pa.array(q_buf), pa.array(p_buf), pa.array(n_buf)],
                    schema=schema,
                )
                if writer is None:
                    writer = pq.ParquetWriter(output_path, schema=schema)
                writer.write_table(table)
                q_buf.clear()
                p_buf.clear()
                n_buf.clear()

    if q_buf:
        table = pa.Table.from_arrays(
            [pa.array(q_buf), pa.array(p_buf), pa.array(n_buf)],
            schema=schema,
        )
        if writer is None:
            writer = pq.ParquetWriter(output_path, schema=schema)
        writer.write_table(table)

    if writer is not None:
        writer.close()

    return next_ptr


def _generate_mock_dataset(processed_dir: Path, seed: int, cfg: dict[str, Any]) -> CanonicalPaths:
    rng = np.random.default_rng(seed)
    corpus_size = int(cfg.get("corpus_size", 400))
    train_size = int(cfg.get("train_size", 2000))
    dev_queries = int(cfg.get("dev_queries", 80))

    topics = [
        "astronomy",
        "biology",
        "chemistry",
        "history",
        "physics",
        "music",
        "medicine",
        "geology",
        "sports",
        "mathematics",
    ]

    corpus_rows = []
    for pid in range(corpus_size):
        topic = topics[pid % len(topics)]
        text = f"Passage {pid} about {topic}. Key facts on {topic} and examples."
        corpus_rows.append((str(pid), text, topic))

    corpus_df = pd.DataFrame(corpus_rows, columns=["passage_id", "passage_text", "topic"])

    query_rows = []
    qrel_rows = []
    candidate_rows = []
    for qid in range(dev_queries):
        topic = topics[qid % len(topics)]
        qtext = f"What are core facts about {topic}?"
        relevant = corpus_df[corpus_df["topic"] == topic].sample(n=1, random_state=seed + qid).iloc[0]
        query_rows.append((str(qid), qtext))
        qrel_rows.append((str(qid), str(relevant["passage_id"]), 1))

        # Candidate list approximates lexical BM25 ranking in smoke mode.
        scores = []
        q_tokens = set(qtext.lower().split())
        for _, row in corpus_df.iterrows():
            d_tokens = set(str(row["passage_text"]).lower().split())
            overlap = len(q_tokens.intersection(d_tokens))
            scores.append((str(row["passage_id"]), float(overlap)))
        scores.sort(key=lambda x: x[1], reverse=True)
        for rank, (pid, score) in enumerate(scores[:200], start=1):
            candidate_rows.append((str(qid), pid, rank, score))

    train_rows = []
    for i in range(train_size):
        topic = topics[i % len(topics)]
        neg_topic = topics[(i + 3) % len(topics)]
        qtext = f"Explain fundamentals of {topic}"
        pos = corpus_df[corpus_df["topic"] == topic].sample(n=1, random_state=seed + 10_000 + i).iloc[0]
        neg = corpus_df[corpus_df["topic"] == neg_topic].sample(n=1, random_state=seed + 20_000 + i).iloc[0]
        train_rows.append((qtext, str(pos["passage_text"]), str(neg["passage_text"])))

    corpus_out = processed_dir / "corpus.parquet"
    train_out = processed_dir / "train_triples.parquet"
    dev_queries_out = processed_dir / "dev_queries.parquet"
    dev_qrels_out = processed_dir / "dev_qrels.parquet"
    dev_candidates_out = processed_dir / "dev_candidates.parquet"

    corpus_df[["passage_id", "passage_text"]].to_parquet(corpus_out, index=False)
    pd.DataFrame(train_rows, columns=["query_text", "positive_text", "negative_text"]).to_parquet(train_out, index=False)
    pd.DataFrame(query_rows, columns=["query_id", "query_text"]).to_parquet(dev_queries_out, index=False)
    pd.DataFrame(qrel_rows, columns=["query_id", "passage_id", "relevance"]).to_parquet(dev_qrels_out, index=False)
    pd.DataFrame(candidate_rows, columns=["query_id", "passage_id", "rank", "score"]).to_parquet(
        dev_candidates_out,
        index=False,
    )

    return CanonicalPaths(
        corpus=corpus_out,
        train_triples=train_out,
        dev_queries=dev_queries_out,
        dev_qrels=dev_qrels_out,
        dev_candidates=dev_candidates_out,
    )


def _prepare_msmarco(raw_dir: Path, processed_dir: Path, cfg: dict[str, Any], seed: int) -> CanonicalPaths:
    urls = cfg["urls"]
    checksum_cfg = cfg.get("checksums", {})
    subset_size = int(cfg.get("deterministic_subset_size", 10_000_000))

    downloaded: list[Path] = []
    checksum_manifest: dict[str, Any] = {}

    for url in urls:
        file_path = download_file(url, raw_dir)
        downloaded.append(file_path)

        expected_sha = checksum_cfg.get(file_path.name, {}).get("sha256")
        expected_md5 = checksum_cfg.get(file_path.name, {}).get("md5")

        if not expected_sha and not expected_md5:
            remote_sha, remote_md5 = discover_remote_checksums(url)
            expected_sha = remote_sha
            expected_md5 = remote_md5

        verified, computed = verify_file_checksum(
            file_path,
            expected_sha256=expected_sha,
            expected_md5=expected_md5,
        )

        checksum_manifest[file_path.name] = {
            "url": url,
            "expected_sha256": expected_sha,
            "expected_md5": expected_md5,
            "computed_sha256": computed["sha256"],
            "computed_md5": computed["md5"],
            "verified": verified,
            "verification_mode": "strict" if (expected_sha or expected_md5) else "best-effort",
        }

    extracted_root = ensure_dir(raw_dir / "extracted")
    for f in downloaded:
        if f.suffixes[-2:] == [".tar", ".gz"]:
            target_dir = extracted_root / f.name.replace(".tar.gz", "")
            if not target_dir.exists():
                target_dir.mkdir(parents=True, exist_ok=True)
                safe_extract_tar(f, target_dir)

    collection_path = _find_first(extracted_root, ["collection.tsv"])
    queries_dev_path = _find_first(extracted_root, ["queries.dev.tsv", "queries.dev.small.tsv"])
    qrels_path = _find_first(raw_dir, ["qrels.dev.tsv"])
    if qrels_path is None:
        qrels_path = _find_first(extracted_root, ["qrels.dev.tsv"])
    top1000_path = _find_first(extracted_root, ["top1000.dev.tsv", "top1000.dev"])
    triples_path = _find_first(extracted_root, ["triples.train.small.tsv"])

    required = {
        "collection.tsv": collection_path,
        "queries.dev.tsv": queries_dev_path,
        "qrels.dev.tsv": qrels_path,
        "top1000.dev.tsv": top1000_path,
        "triples.train.small.tsv": triples_path,
    }
    missing = [name for name, p in required.items() if p is None]
    if missing:
        raise RuntimeError(f"Missing required MS MARCO files after extraction: {missing}")

    collection_df = _load_tsv(collection_path, names=["passage_id", "passage_text"], usecols=[0, 1])
    _validate_schema(collection_df, ["passage_id", "passage_text"], "collection")
    collection_df.to_parquet(processed_dir / "corpus.parquet", index=False)

    queries_df = _load_tsv(queries_dev_path, names=["query_id", "query_text"], usecols=[0, 1])
    _validate_schema(queries_df, ["query_id", "query_text"], "queries_dev")
    queries_df.to_parquet(processed_dir / "dev_queries.parquet", index=False)

    qrels_df = _load_tsv(qrels_path, names=["query_id", "iter", "passage_id", "relevance"])
    qrels_df = qrels_df[["query_id", "passage_id", "relevance"]]
    qrels_df["relevance"] = pd.to_numeric(qrels_df["relevance"], errors="coerce").fillna(0).astype(int)
    _validate_schema(qrels_df, ["query_id", "passage_id", "relevance"], "qrels_dev")
    qrels_df.to_parquet(processed_dir / "dev_qrels.parquet", index=False)

    top1000_df = _load_tsv(top1000_path)
    if top1000_df.shape[1] >= 6:
        top1000_df = top1000_df.iloc[:, :6]
        top1000_df.columns = ["query_id", "iter", "passage_id", "rank", "score", "run"]
        top1000_df = top1000_df[["query_id", "passage_id", "rank", "score"]]
    elif top1000_df.shape[1] >= 4:
        top1000_df = top1000_df.iloc[:, :4]
        top1000_df.columns = ["query_id", "passage_id", "rank", "score"]
    else:
        raise RuntimeError("top1000.dev has unexpected schema")
    top1000_df["rank"] = pd.to_numeric(top1000_df["rank"], errors="coerce").fillna(999999).astype(int)
    top1000_df["score"] = pd.to_numeric(top1000_df["score"], errors="coerce").fillna(0.0)
    _validate_schema(top1000_df, ["query_id", "passage_id", "rank", "score"], "top1000_dev")
    top1000_df.to_parquet(processed_dir / "dev_candidates.parquet", index=False)

    sampled_rows = _sample_triples_to_parquet(
        triples_path,
        processed_dir / "train_triples.parquet",
        subset_size=subset_size,
        seed=seed,
    )

    checksum_manifest["triples_sampling"] = {
        "subset_size_requested": subset_size,
        "subset_rows_materialized": int(sampled_rows),
        "subset_seed": seed,
    }

    atomic_write_json(checksum_manifest, processed_dir / "download_checksums.json")

    return CanonicalPaths(
        corpus=processed_dir / "corpus.parquet",
        train_triples=processed_dir / "train_triples.parquet",
        dev_queries=processed_dir / "dev_queries.parquet",
        dev_qrels=processed_dir / "dev_qrels.parquet",
        dev_candidates=processed_dir / "dev_candidates.parquet",
    )


def run_data_pipeline(config: dict[str, Any]) -> CanonicalPaths:
    seed = int(config["project"]["seed"])
    paths_cfg = config["paths"]

    raw_dir = ensure_dir(paths_cfg["raw_data_dir"])
    processed_dir = ensure_dir(paths_cfg["processed_data_dir"])
    artifacts_dir = ensure_dir(paths_cfg["artifacts_dir"])

    source = config["data"]["source"]
    if source == "mock":
        canonical = _generate_mock_dataset(processed_dir, seed, config["data"]["mock"])
        checksum_manifest = {
            "source": "mock",
            "note": "Synthetic smoke dataset generated deterministically.",
        }
        atomic_write_json(checksum_manifest, processed_dir / "download_checksums.json")
    elif source == "msmarco":
        canonical = _prepare_msmarco(raw_dir, processed_dir, config["data"]["msmarco"], seed)
    else:
        raise RuntimeError(f"Unknown data.source: {source}")

    fingerprint = {
        "seed": seed,
        "source": source,
        "files": file_fingerprint(
            [
                canonical.corpus,
                canonical.train_triples,
                canonical.dev_queries,
                canonical.dev_qrels,
                canonical.dev_candidates,
            ]
        ),
    }
    atomic_write_json(fingerprint, artifacts_dir / "data_fingerprint.json")

    return canonical
