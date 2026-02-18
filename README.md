# MS MARCO Matryoshka Curriculum Retrieval

A research framework for first-stage passage retrieval on MS MARCO that combines:

- **Matryoshka embeddings** -- train once at full dimensionality (768-d) and evaluate at multiple prefix dimensions (128 / 256 / 768) to trade off quality vs. serving cost.
- **Curriculum hard-negative mining** -- periodically refresh training negatives using ANN retrieval against the current model, replacing easy negatives with near-miss passages.

## Problem Statement

Given a query, retrieve relevant passages from MS MARCO with high early precision (MRR@10, nDCG@10) while reducing serving cost (latency + index memory). The core question is whether Matryoshka training plus curriculum negatives can preserve retrieval quality at smaller embedding sizes.

## Architecture

### Dual Encoder

Separate query and passage towers (`src/msmarco_matryoshka/modeling.py`), each consisting of:

1. A text encoder backbone (DeBERTa-v3-base for full runs, or a hash-based `EmbeddingBag` encoder for fast smoke tests).
2. A linear projection layer (when the encoder hidden size differs from the target embedding dimension).
3. Layer normalization on the output embedding.

### Training Objective

For each mini-batch the loss combines:

- **In-batch InfoNCE** over all query-positive pairs in the batch.
- **Pairwise cross-entropy** between the positive and explicit negative for each query.
- Weighted blend: `inbatch_weight * L_inbatch + (1 - inbatch_weight) * L_pair`.
- In Matryoshka mode, this loss is averaged across all active prefix dimensions (e.g. 128, 256, 768).

### Curriculum Hard Negatives

When curriculum is enabled, after a configurable warm-up epoch the training loop:

1. Encodes all queries and positives with the current model.
2. Builds a FAISS index over positive embeddings.
3. For each query, retrieves the top-k nearest positives that are *not* the query's own positive.
4. Replaces the original BM25 negatives with these harder negatives for subsequent epochs.

### Evaluation

- **BM25 baseline**: via Pyserini (full config) or pre-computed candidate file (smoke config).
- **Dense retrieval**: FAISS index per embedding dimension, with IVF-PQ when corpus is large enough and automatic flat-index fallback for small corpora.
- **Metrics**: MRR@10, nDCG@10, Recall@100, Recall@1000.
- **Statistical testing**: bootstrap confidence intervals on per-query RR and paired bootstrap delta vs. BM25.

## Experiments

Configured in `configs/full.yaml`:

| Experiment | Curriculum | Matryoshka | Eval dims |
|---|---|---|---|
| `bm25_pyserini` | n/a | n/a | n/a |
| `vanilla_dpr_baseline` | off | off | 768 |
| `proposed_curriculum_matryoshka` | on | on | 128, 256, 768 |
| `ablation_no_curriculum` | off | on | 128, 256, 768 |
| `ablation_no_matryoshka` | on | off | 768 |

## Data

The full pipeline (`configs/full.yaml`) downloads and processes the canonical MS MARCO passage ranking dataset:

- `collectionandqueries.tar.gz` (8.8M passages + dev queries)
- `triples.train.small.tar.gz` (training triples with BM25 negatives)
- `top1000.dev.tar.gz` (BM25 top-1000 candidate lists for dev queries)
- `qrels.dev.tsv` (relevance judgments)

All downloads include checksum verification. Training triples are deterministically subsampled and stored as Parquet for efficient I/O.

A smoke config (`configs/smoke.yaml`) uses a small synthetic dataset with a hash encoder for rapid iteration and CI testing. Smoke results are not meaningful for retrieval quality evaluation.

## Usage

### Prerequisites

```bash
pip install -r requirements.txt
# For Pyserini-based BM25 (full runs):
pip install -r requirements.full.txt
```

### Smoke Test (synthetic data, hash encoder)

```bash
# Using make (Linux/macOS):
make all

# Or step by step:
PYTHONPATH=src python -m msmarco_matryoshka.cli data --config configs/smoke.yaml
PYTHONPATH=src python -m msmarco_matryoshka.cli train --config configs/smoke.yaml
PYTHONPATH=src python -m msmarco_matryoshka.cli eval --config configs/smoke.yaml
PYTHONPATH=src python -m msmarco_matryoshka.cli report --config configs/smoke.yaml
```

### Full MS MARCO Run

```bash
# Step 1: Download and process MS MARCO data
PYTHONPATH=src python -m msmarco_matryoshka.cli data --config configs/full.yaml

# Step 2: Train all experiments (DeBERTa-v3-base encoder, 4 epochs)
PYTHONPATH=src python -m msmarco_matryoshka.cli train --config configs/full.yaml

# Step 3: Evaluate (BM25 + dense retrieval at each dimension)
PYTHONPATH=src python -m msmarco_matryoshka.cli eval --config configs/full.yaml

# Step 4: Generate markdown report
PYTHONPATH=src python -m msmarco_matryoshka.cli report --config configs/full.yaml
```

Results are written to `artifacts/results.json` and `artifacts/report.md`.

### Configuration

Edit `configs/full.yaml` to adjust:

- `paths.raw_data_dir` / `paths.processed_data_dir` -- where to store downloaded and processed data (default: `H:/msmarco_data/`).
- `training.epochs`, `training.batch_size`, `training.lr` -- standard training hyperparameters.
- `training.encoder.model_name` -- swap the transformer backbone.
- `training.matryoshka_dims` -- which prefix dimensions to train and evaluate.
- `training.hard_negative_refresh_epoch` / `hard_negative_refresh_every` -- curriculum schedule.

## Project Structure

```
src/msmarco_matryoshka/
  cli.py            -- Command-line interface (data / train / eval / report)
  config.py         -- YAML config loading and validation
  data_pipeline.py  -- MS MARCO download, extraction, Parquet conversion
  modeling.py        -- DualEncoder, TextTower, Matryoshka loss, contrastive loss
  training.py        -- Training loop with curriculum hard-negative refresh
  evaluation.py      -- BM25 + dense retrieval evaluation with bootstrap CIs
  reporting.py       -- Markdown report generation from results.json
  utils.py           -- Seeding, checksums, downloads, atomic I/O
configs/
  full.yaml          -- Full MS MARCO config (DeBERTa-v3-base, Pyserini BM25)
  smoke.yaml         -- Smoke test config (synthetic data, hash encoder)
```

## Reproducibility

- Global seeding with `torch.use_deterministic_algorithms(True, warn_only=True)`.
- Deterministic triple subsampling via `stable_sample_indices`.
- Data fingerprints written to `artifacts/data_fingerprint.json` after each data pipeline run.
- All download checksums verified and logged.

## Limitations

- No cross-encoder reranking stage is included; this is first-stage retrieval only.
- Curriculum mining uses the positive passage pool rather than the full corpus for efficiency; this is an approximation.
- FAISS falls back to flat index for small corpora where IVF-PQ training data is insufficient.

## License

This project is provided for research and educational purposes.
