"""Evaluación final sobre las 20 preguntas reservadas (test_questions.json):
Compara el mismo LLM (gemma2:9b) SIN documentos (baseline) vs CON sistema RAG (config ganadora).
Genera JSON, CSV y gráficos comparativos para el informe final.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.metrics import (
    compute_retrieval_metrics,
    exact_match,
    grounding_ratio,
    is_abstention,
    token_f1,
)
from src.config import get_settings
from src.indexing import load_index
from src.ollama_client import OllamaClient
from src.rag_pipeline import RAGPipeline
from src.retriever import HybridRetriever


def generate_plots(
    baseline_summary: dict[str, Any],
    rag_summary: dict[str, Any],
    dev_summaries: list[dict[str, Any]] | None,
    out_dir: Path,
) -> None:
    """Genera gráficos limpios en PNG para incorporar al informe final."""
    # Gráfico 1: Baseline vs RAG en Test
    metrics_labels = ["Exact Match", "F1 (tokens)", "Abstención\ncorrecta", "Sin falsas\nabstenciones"]
    base_vals = [
        baseline_summary["em"] * 100,
        baseline_summary["f1"] * 100,
        baseline_summary["correct_abstention_rate"] * 100,
        (1.0 - baseline_summary["false_abstention_rate"]) * 100,
    ]
    rag_vals = [
        rag_summary["em"] * 100,
        rag_summary["f1"] * 100,
        rag_summary["correct_abstention_rate"] * 100,
        (1.0 - rag_summary["false_abstention_rate"]) * 100,
    ]

    x = range(len(metrics_labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 4.5))
    b1 = ax.bar([i - width / 2 for i in x], base_vals, width, label="gemma2:9b sin documentos (Baseline)", color="#94a3b8")
    b2 = ax.bar([i + width / 2 for i in x], rag_vals, width, label="gemma2:9b + RAG", color="#0284c7")
    ax.set_ylabel("Porcentaje (%)")
    ax.set_title("Evaluación Final en Test (20 preguntas reservadas): Baseline vs. RAG")
    ax.set_xticks(list(x))
    ax.set_xticklabels(metrics_labels)
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h + 1.5), ha="center", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_test_baseline_vs_rag.png", dpi=150)
    plt.close(fig)

    # Gráfico 2: Comparación de configuraciones en DEV (si existe)
    if dev_summaries and len(dev_summaries) == 2:
        labels = ["Doc Recall@3", "Chunk Recall@3", "Chunk Prec@3", "EM", "F1", "Abstención"]
        c0, c1 = dev_summaries[0], dev_summaries[1]
        v0 = [
            c0["doc_recall_at_k"] * 100,
            c0["chunk_recall_at_k"] * 100,
            c0["chunk_precision_at_k"] * 100,
            c0["em"] * 100,
            c0["f1"] * 100,
            c0["correct_abstention_rate"] * 100,
        ]
        v1 = [
            c1["doc_recall_at_k"] * 100,
            c1["chunk_recall_at_k"] * 100,
            c1["chunk_precision_at_k"] * 100,
            c1["em"] * 100,
            c1["f1"] * 100,
            c1["correct_abstention_rate"] * 100,
        ]
        x2 = range(len(labels))
        fig, ax = plt.subplots(figsize=(9, 4.5))
        r1 = ax.bar([i - width / 2 for i in x2], v0, width, label=c0["config"], color="#f59e0b")
        r2 = ax.bar([i + width / 2 for i in x2], v1, width, label=c1["config"], color="#10b981")
        ax.set_ylabel("Porcentaje (%)")
        ax.set_title("Comparación de Recuperación en Desarrollo (20 preguntas dev)")
        ax.set_xticks(list(x2))
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 112)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend()
        for bars in (r1, r2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h + 1.5), ha="center", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "fig_dev_retrieval_comparison.png", dpi=150)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluación final en test_questions.json (Baseline vs RAG).")
    parser.add_argument("--mode", choices=["dense", "hybrid"], default=None, help="Modo de recuperación a evaluar.")
    parser.add_argument("--top-k", type=int, default=None, help="Top-K fragmentos.")
    args = parser.parse_args()

    settings = get_settings()
    settings.results_dir.mkdir(parents=True, exist_ok=True)

    use_mode = args.mode or settings.retriever_mode
    use_top_k = args.top_k or settings.top_k

    test_questions = json.loads((settings.eval_dir / "test_questions.json").read_text(encoding="utf-8"))
    ollama = OllamaClient(base_url=settings.ollama_base_url, timeout_s=settings.ollama_timeout_s)
    faiss_index, chunks, index_meta = load_index(settings.index_dir)

    retriever = HybridRetriever(
        faiss_index=faiss_index,
        chunks=chunks,
        ollama=ollama,
        embed_model=settings.embed_model,
        hybrid_alpha=settings.hybrid_alpha,
    )
    pipeline = RAGPipeline(
        settings=settings,
        ollama=ollama,
        retriever=retriever,
        index_metadata=index_meta,
    )

    baseline_records: list[dict[str, Any]] = []
    rag_records: list[dict[str, Any]] = []

    print(f"=== [1/2] Evaluando BASELINE ({settings.llm_model} sin documentos) en TEST (20 preguntas) ===")
    for idx, q in enumerate(test_questions, start=1):
        b_res = pipeline.query_baseline_no_docs(q["question"])
        ans = b_res["answer"]
        abstained = is_abstention(ans)
        em = exact_match(ans, q["reference_answers"]) if not q["is_impossible"] else None
        f1 = token_f1(ans, q["reference_answers"]) if not q["is_impossible"] else None
        baseline_records.append(
            {
                "system": "baseline_no_docs",
                "q_index": idx,
                "qas_id": q["qas_id"],
                "target_doc_id": q["doc_id"],
                "is_impossible": q["is_impossible"],
                "question": q["question"],
                "answer": ans,
                "abstained": abstained,
                "em": em,
                "f1": f1,
                "llm_inference_duration_s": b_res["llm_inference_duration_s"],
                "total_duration_s": b_res["total_duration_s"],
            }
        )
        print(f"  [Baseline] Q{idx:02d}/20 | imp={q['is_impossible']} | EM={em} | ans={ans[:50]!r}")

    print(f"\n=== [2/2] Evaluando RAG ({settings.llm_model} + {use_mode}, k={use_top_k}) en TEST (20 preguntas) ===")
    import time as _time
    pre_ret_list: list[tuple[list[dict[str, Any]], float]] = []
    for q in test_questions:
        t0 = _time.perf_counter()
        ret = retriever.retrieve(
            query=q["question"],
            top_k=use_top_k,
            mode=use_mode,
            min_score=settings.min_score_threshold,
        )
        pre_ret_list.append((ret, _time.perf_counter() - t0))

    for idx, (q, (pre_ret, pre_ret_s)) in enumerate(zip(test_questions, pre_ret_list), start=1):
        r_res = pipeline.query(
            question=q["question"],
            top_k=use_top_k,
            mode=use_mode,
            pre_retrieved=pre_ret,
            pre_retrieval_duration_s=pre_ret_s,
        )
        ans = r_res["answer"]
        abstained = is_abstention(ans)
        ret_metrics = (
            compute_retrieval_metrics(r_res["sources"], chunks, q, k=use_top_k)
            if not q["is_impossible"]
            else {}
        )
        em = exact_match(ans, q["reference_answers"]) if not q["is_impossible"] else None
        f1 = token_f1(ans, q["reference_answers"]) if not q["is_impossible"] else None
        gr = (
            grounding_ratio(ans, [s["text"] for s in r_res["sources"]])
            if (not q["is_impossible"] and not abstained)
            else None
        )
        rag_records.append(
            {
                "system": f"rag_{use_mode}",
                "q_index": idx,
                "qas_id": q["qas_id"],
                "target_doc_id": q["doc_id"],
                "is_impossible": q["is_impossible"],
                "question": q["question"],
                "answer": ans,
                "abstained": abstained,
                "em": em,
                "f1": f1,
                "grounding": gr,
                "retrieved_doc_ids": r_res["trace"]["retrieved_doc_ids"],
                "retrieved_chunk_ids": r_res["trace"]["retrieved_chunk_ids"],
                "retrieval_duration_s": r_res["trace"]["retrieval_duration_s"],
                "llm_inference_duration_s": r_res["trace"]["llm_inference_duration_s"],
                "total_duration_s": r_res["trace"]["total_duration_s"],
                **ret_metrics,
            }
        )
        print(
            f"  [RAG]      Q{idx:02d}/20 | imp={q['is_impossible']} | EM={em} | "
            f"docR@k={ret_metrics.get('doc_recall_at_k', '-')} | ans={ans[:50]!r}"
        )

    def summarize(records: list[dict[str, Any]], label: str, include_ret: bool) -> dict[str, Any]:
        ans_r = [r for r in records if not r["is_impossible"]]
        imp_r = [r for r in records if r["is_impossible"]]
        out = {
            "system": label,
            "em": round(mean(r["em"] for r in ans_r), 4),
            "f1": round(mean(r["f1"] for r in ans_r), 4),
            "false_abstention_rate": round(sum(1 for r in ans_r if r["abstained"]) / max(1, len(ans_r)), 4),
            "correct_abstention_rate": round(sum(1 for r in imp_r if r["abstained"]) / max(1, len(imp_r)), 4),
            "avg_inference_s": round(mean(r["llm_inference_duration_s"] for r in records), 4),
            "avg_total_s": round(mean(r["total_duration_s"] for r in records), 4),
        }
        if include_ret:
            out["doc_recall_at_k"] = round(mean(r["doc_recall_at_k"] for r in ans_r), 4)
            out["doc_precision_at_k"] = round(mean(r["doc_precision_at_k"] for r in ans_r), 4)
            out["chunk_recall_at_k"] = round(mean(r["chunk_recall_at_k"] for r in ans_r), 4)
            out["chunk_precision_at_k"] = round(mean(r["chunk_precision_at_k"] for r in ans_r), 4)
            gr_vals = [r["grounding"] for r in ans_r if r["grounding"] is not None]
            out["grounding"] = round(mean(gr_vals), 4) if gr_vals else 0.0
        return out

    baseline_summary = summarize(baseline_records, "baseline_no_docs", include_ret=False)
    rag_summary = summarize(rag_records, f"rag_{use_mode}", include_ret=True)

    payload = {
        "llm_model": settings.llm_model,
        "embed_model": settings.embed_model,
        "retriever_mode": use_mode,
        "top_k": use_top_k,
        "split": "test_questions.json (20 preguntas reservadas: 16 respondibles + 4 imposibles)",
        "baseline_summary": baseline_summary,
        "rag_summary": rag_summary,
        "baseline_records": baseline_records,
        "rag_records": rag_records,
    }

    out_json = settings.results_dir / "test_baseline_vs_rag.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    out_csv = settings.results_dir / "test_summary.csv"
    all_keys = list(dict.fromkeys(list(baseline_summary.keys()) + list(rag_summary.keys())))
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=all_keys)
        writer.writeheader()
        writer.writerow(baseline_summary)
        writer.writerow(rag_summary)

    dev_json = settings.results_dir / "dev_retrieval_comparison.json"
    dev_summaries = None
    if dev_json.exists():
        dev_summaries = json.loads(dev_json.read_text(encoding="utf-8")).get("summaries")
    generate_plots(baseline_summary, rag_summary, dev_summaries, settings.results_dir)

    print("\n=== RESUMEN FINAL EN TEST (20 PREGUNTAS RESERVADAS) ===")
    print(f"Baseline ({settings.llm_model}): EM={baseline_summary['em']:.2%} | F1={baseline_summary['f1']:.2%} | Abst={baseline_summary['correct_abstention_rate']:.2%} | t={baseline_summary['avg_total_s']:.2f}s")
    print(f"RAG ({use_mode}):         EM={rag_summary['em']:.2%} | F1={rag_summary['f1']:.2%} | Abst={rag_summary['correct_abstention_rate']:.2%} | Grounding={rag_summary['grounding']:.2%} | DocR@{use_top_k}={rag_summary['doc_recall_at_k']:.2%} | ChunkR@{use_top_k}={rag_summary['chunk_recall_at_k']:.2%} | t={rag_summary['avg_total_s']:.2f}s")
    print(f"Resultados y gráficos guardados en {settings.results_dir}")


if __name__ == "__main__":
    main()
