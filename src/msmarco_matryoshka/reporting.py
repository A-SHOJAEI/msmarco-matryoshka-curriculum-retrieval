from __future__ import annotations

from typing import Any


def _fmt(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def render_report(results: dict[str, Any]) -> str:
    lines: list[str] = []
    meta = results.get("metadata", {})

    lines.append("# Matryoshka Retrieval Evaluation Report")
    lines.append("")
    lines.append(f"- Generated UTC: {meta.get('generated_at_utc', 'unknown')}")
    lines.append(f"- Seed: {meta.get('seed', 'unknown')}")
    lines.append(f"- Dataset source: {meta.get('data_source', 'unknown')}")
    lines.append("")

    counts = results.get("dataset", {})
    lines.append("## Dataset Summary")
    lines.append("")
    lines.append(f"- Corpus passages: {counts.get('corpus_size', 'n/a')}")
    lines.append(f"- Dev queries: {counts.get('dev_queries', 'n/a')}")
    lines.append(f"- Qrels entries: {counts.get('qrels_rows', 'n/a')}")
    lines.append("")

    lines.append("## System Metrics")
    lines.append("")
    lines.append("| system | type | dim | MRR@10 | nDCG@10 | R@100 | R@1000 | latency p50 (ms) | latency p95 (ms) | index GB |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    for row in results.get("systems", []):
        metrics = row.get("metrics", {})
        latency = row.get("latency_ms", {})
        lines.append(
            "| {name} | {kind} | {dim} | {mrr} | {ndcg} | {r100} | {r1000} | {p50} | {p95} | {mem} |".format(
                name=row.get("name", "unknown"),
                kind=row.get("type", "unknown"),
                dim=row.get("dimension", "-") if row.get("dimension") is not None else "-",
                mrr=_fmt(metrics.get("mrr@10")),
                ndcg=_fmt(metrics.get("ndcg@10")),
                r100=_fmt(metrics.get("recall@100")),
                r1000=_fmt(metrics.get("recall@1000")),
                p50=_fmt(latency.get("p50"), digits=2),
                p95=_fmt(latency.get("p95"), digits=2),
                mem=_fmt(row.get("index_memory_gb"), digits=4),
            )
        )

    lines.append("")

    lines.append("## Statistical Testing")
    lines.append("")
    comparisons = results.get("comparisons", [])
    if not comparisons:
        lines.append("No paired bootstrap comparisons were produced.")
    else:
        lines.append("| system | baseline | delta MRR@10 | 95% CI low | 95% CI high |")
        lines.append("|---|---|---:|---:|---:|")
        for c in comparisons:
            lines.append(
                "| {system} | {baseline} | {delta} | {low} | {high} |".format(
                    system=c.get("system", "unknown"),
                    baseline=c.get("baseline", "unknown"),
                    delta=_fmt(c.get("delta_mrr@10")),
                    low=_fmt(c.get("ci95", [None, None])[0]),
                    high=_fmt(c.get("ci95", [None, None])[1]),
                )
            )

    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- Baselines included: BM25 and vanilla DPR-style bi-encoder.")
    lines.append("- Ablations included: no curriculum and no Matryoshka loss.")
    lines.append("- Dense retrieval latency and memory measured with FAISS settings in config.")

    lines.append("")
    return "\n".join(lines)
