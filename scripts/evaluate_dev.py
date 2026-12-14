"""Comparación de dos configuraciones de recuperación usando EXCLUSIVAMENTE dev_questions.json.

Configuración A (dense_large):  chunk_size=100, overlap=20, modo='dense'  (FAISS puro), top_k=3
Configuración B (hybrid_focus): chunk_size=60,  overlap=15, modo='hybrid' (FAISS + BM25), top_k=3

Mantiene fijo el mismo LLM (gemma2:9b) y los mismos parámetros de inferencia.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from statistics import mean
from typing import Any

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
from src.indexing import build_index, load_index
from src.ollama_client import OllamaClient
from src.rag_pipeline import RAGPipeline
from src.retriever import HybridRetriever

CONFIGS: list[dict[str, Any]] = [
    {
        "name": "config_A_dense_c100",
        "description": "Recuperación densa pura (FAISS coseno), chunks=100 palabras, overlap=20, top_k=3",
        "mode": "dense",
        "chunk_size_words": 100,
        "chunk_overlap_words": 20,
        "top_k": 3,
        "min_score": 0.25,
    },
    {
        "name": "config_B_hybrid_c60",
        "description": "Recuperación híbrida (FAISS + BM25, alpha=0.65), chunks=60 palabras, overlap=15, top_k=3",
        "mode": "hybrid",
        "chunk_size_words": 60,
        "chunk_overlap_words": 15,
        "top_k": 3,
        "min_score": 0.25,
    },
]


def evaluate_configuration(
    cfg: dict[str, Any],
    corpus: list[dict[str, Any]],
    dev_questions: list[dict[str, Any]],
    ollama: OllamaClient,
) -> dict[str, Any]:
    settings = get_settings()
    tmp_index_dir = settings.data_dir / "eval_indices" / cfg["name"]
    tmp_chunks_dir = settings.data_dir / "eval_indices" / cfg["name"] / "chunks"

    meta = build_index(
        corpus=corpus,
        ollama=ollama,
        embed_model=settings.embed_model,
        index_dir=tmp_index_dir,
        chunks_dir=tmp_chunks_dir,
        chunk_size_words=cfg["chunk_size_words"],
        chunk_overlap_words=cfg["chunk_overlap_words"],
    )
    faiss_index, chunks, _ = load_index(tmp_index_dir)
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
        index_metadata=meta,
    )

    # Pre-recuperar todas las consultas primero (evita alternar embeddings y LLM en RAM)
    import time as _time
    pre_ret_list: list[tuple[list[dict[str, Any]], float]] = []
    for q in dev_questions:
        t0 = _time.perf_counter()
        ret = retriever.retrieve(
            query=q["question"],
            top_k=cfg["top_k"],
            mode=cfg["mode"],
            min_score=cfg["min_score"],
        )
        pre_ret_list.append((ret, _time.perf_counter() - t0))

    records: list[dict[str, Any]] = []
    for idx, (q, (pre_ret, pre_ret_s)) in enumerate(zip(dev_questions, pre_ret_list), start=1):
        res = pipeline.query(
            question=q["question"],
            top_k=cfg["top_k"],
            mode=cfg["mode"],
            min_score=cfg["min_score"],
            pre_retrieved=pre_ret,
            pre_retrieval_duration_s=pre_ret_s,
        )
        ans = res["answer"]
        abstained = is_abstention(ans)
        ret_metrics = (
            compute_retrieval_metrics(res["sources"], chunks, q, k=cfg["top_k"])
            if not q["is_impossible"]
            else {}
        )
        em = exact_match(ans, q["reference_answers"]) if not q["is_impossible"] else None
        f1 = token_f1(ans, q["reference_answers"]) if not q["is_impossible"] else None
        gr = (
            grounding_ratio(ans, [s["text"] for s in res["sources"]])
            if (not q["is_impossible"] and not abstained)
            else None
        )

        rec = {
            "config": cfg["name"],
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
            "retrieved_doc_ids": res["trace"]["retrieved_doc_ids"],
            "retrieved_chunk_ids": res["trace"]["retrieved_chunk_ids"],
            "retrieval_duration_s": res["trace"]["retrieval_duration_s"],
            "llm_inference_duration_s": res["trace"]["llm_inference_duration_s"],
            "total_duration_s": res["trace"]["total_duration_s"],
            **ret_metrics,
        }
        records.append(rec)
        print(
            f"  [{cfg['name']}] Q{idx:02d}/20 | imp={q['is_impossible']} | "
            f"EM={em} F1={f1 if f1 is None else round(f1, 2)} | "
            f"docR@k={ret_metrics.get('doc_recall_at_k', '-')} | t={res['trace']['total_duration_s']}s"
        )

    ans_recs = [r for r in records if not r["is_impossible"]]
    imp_recs = [r for r in records if r["is_impossible"]]

    summary = {
        "config": cfg["name"],
        "description": cfg["description"],
        "mode": cfg["mode"],
        "chunk_size_words": cfg["chunk_size_words"],
        "chunk_overlap_words": cfg["chunk_overlap_words"],
        "chunks_indexed": meta["chunks_indexed"],
        "top_k": cfg["top_k"],
        "doc_recall_at_k": round(mean(r["doc_recall_at_k"] for r in ans_recs), 4),
        "doc_precision_at_k": round(mean(r["doc_precision_at_k"] for r in ans_recs), 4),
        "chunk_recall_at_k": round(mean(r["chunk_recall_at_k"] for r in ans_recs), 4),
        "chunk_precision_at_k": round(mean(r["chunk_precision_at_k"] for r in ans_recs), 4),
        "em": round(mean(r["em"] for r in ans_recs), 4),
        "f1": round(mean(r["f1"] for r in ans_recs), 4),
        "grounding": round(mean(r["grounding"] for r in ans_recs if r["grounding"] is not None), 4)
        if any(r["grounding"] is not None for r in ans_recs)
        else 0.0,
        "false_abstention_rate": round(
            sum(1 for r in ans_recs if r["abstained"]) / max(1, len(ans_recs)), 4
        ),
        "correct_abstention_rate": round(
            sum(1 for r in imp_recs if r["abstained"]) / max(1, len(imp_recs)), 4
        ),
        "avg_retrieval_s": round(mean(r["retrieval_duration_s"] for r in records), 4),
        "avg_inference_s": round(mean(r["llm_inference_duration_s"] for r in records), 4),
        "avg_total_s": round(mean(r["total_duration_s"] for r in records), 4),
    }
    return {"summary": summary, "records": records}


def main() -> None:
    settings = get_settings()
    settings.results_dir.mkdir(parents=True, exist_ok=True)

    corpus = json.loads((settings.processed_dir / "corpus.json").read_text(encoding="utf-8"))
    dev_questions = json.loads((settings.eval_dir / "dev_questions.json").read_text(encoding="utf-8"))
    ollama = OllamaClient(base_url=settings.ollama_base_url, timeout_s=settings.ollama_timeout_s)

    summaries: list[dict[str, Any]] = []
    all_records: list[dict[str, Any]] = []

    for cfg in CONFIGS:
        print(f"\n=== Evaluando {cfg['name']} en dev_questions.json (20 preguntas) ===")
        out = evaluate_configuration(cfg, corpus, dev_questions, ollama)
        summaries.append(out["summary"])
        all_records.extend(out["records"])

    # Selección objetiva en dev: prioriza Recall@k + F1 + abstención correcta
    def composite_score(s: dict[str, Any]) -> float:
        return (
            0.35 * s["chunk_recall_at_k"]
            + 0.25 * s["doc_recall_at_k"]
            + 0.25 * s["f1"]
            + 0.15 * s["correct_abstention_rate"]
        )

    winner = max(summaries, key=composite_score)
    result_payload = {
        "llm_model": settings.llm_model,
        "embed_model": settings.embed_model,
        "split": "dev_questions.json (20 preguntas: 16 respondibles + 4 imposibles)",
        "summaries": summaries,
        "selected_config": winner["config"],
        "selected_composite_score": round(composite_score(winner), 4),
        "records": all_records,
    }

    out_json = settings.results_dir / "dev_retrieval_comparison.json"
    out_json.write_text(json.dumps(result_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    out_csv = settings.results_dir / "dev_retrieval_summary.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)

    print("\n=== RESUMEN COMPARATIVO EN DEV ===")
    for s in summaries:
        print(
            f"{s['config']:22s} | DocR@3={s['doc_recall_at_k']:.2%} | "
            f"ChunkR@3={s['chunk_recall_at_k']:.2%} | ChunkP@3={s['chunk_precision_at_k']:.2%} | "
            f"EM={s['em']:.2%} | F1={s['f1']:.2%} | Abst={s['correct_abstention_rate']:.2%} | "
            f"t={s['avg_total_s']:.2f}s"
        )
    print(f"\nConfiguración seleccionada en DEV: {winner['config']}")
    print(f"Resultados guardados en {out_json} y {out_csv}")


if __name__ == "__main__":
    main()
