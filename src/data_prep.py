"""Preparación reproducible y trazable del corpus documental (SQuAD 2.0).

Mantiene total compatibilidad con el Avance 1:
- Mismos 12 artículos introductorios (paragraphs[0]).
- Misma limpieza y deduplicación determinista.
- Mismas particiones disjuntas (seed=42): 20 dev + 20 test (16 respondibles + 4 imposibles).
- Separación estricta: raw/, processed/, docs/ y eval/.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

SELECTED_TITLES: list[str] = [
    "Oxygen",
    "Immune_system",
    "Prime_number",
    "Force",
    "Packet_switching",
    "Pharmacy",
    "Construction",
    "Steam_engine",
    "University_of_Chicago",
    "Harvard_University",
    "Southern_California",
    "Sky_(United_Kingdom)",
]

SOURCE_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
DATASET_VERSION = "SQuAD 2.0 (dev-v2.0)"
ACCESS_DATE = "2026-12-08"
LICENSE = "CC BY-SA 4.0"

ABSENCE_JUSTIFICATIONS: dict[str, str] = {
    "squad2_dev_Oxygen_p0": (
        "El texto indica que el oxígeno es el tercer elemento más abundante del universo "
        "después del hidrógeno y el helio, pero no afirma cuál es el elemento más abundante."
    ),
    "squad2_dev_Immune_system_p0": (
        "El texto describe el sistema inmune como un sistema que protege contra enfermedades "
        "y patógenos, sin mencionar ningún sistema que proteja contra el frío."
    ),
    "squad2_dev_Prime_number_p0": (
        "El teorema fundamental de la aritmética en el texto aplica a cualquier entero mayor "
        "que 1, no a números mayores que -3."
    ),
    "squad2_dev_Force_p0": (
        "El texto califica esa creencia explícitamente como un 'error fundamental' (no como un "
        "error 'no fundamental')."
    ),
    "squad2_dev_Packet_switching_p0": (
        "El texto solo menciona que Paul Baran investigó en la RAND Corporation, pero no "
        "describe qué hizo ni las actividades de la organización."
    ),
    "squad2_dev_Pharmacy_p0": (
        "El texto enumera productos que sí vendía el 'pharma' (ingredientes medicinales, "
        "tabaco, medicinas patentadas), pero no indica qué productos no vendía."
    ),
    "squad2_dev_Construction_p0": (
        "El texto señala que la industria de la construcción representa entre 6% y 9% ('six "
        "to nine percent') del PIB de países desarrollados, no 69%."
    ),
    "squad2_dev_Steam_engine_p0": (
        "El texto clasifica las fuentes geotérmica, nuclear y solar como fuentes de calor sin "
        "combustión ('non-combustion heat sources'), no de combustión."
    ),
}


def make_doc_id(title: str, paragraph_index: int = 0) -> str:
    """Genera un identificador único y limpio para cada unidad documental."""
    safe_title = title.replace("(", "").replace(")", "")
    if safe_title == "Sky_United_Kingdom":
        safe_title = "Sky_UK"
    return f"squad2_dev_{safe_title}_p{paragraph_index}"


def clean_text(text: str) -> str:
    """Limpia el texto preservando contenido semántico y fórmulas."""
    cleaned = text.replace("O\n2", "O2")
    cleaned = re.sub(r"[\r\n]+", " ", cleaned)
    cleaned = re.sub(r" {2,}", " ", cleaned).strip()
    return cleaned


def text_sha256(text: str) -> str:
    """Calcula el hash SHA-256 de un texto para control de duplicados y trazabilidad."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def find_evidence_sentence(context: str, answer_text: str) -> str:
    """Retorna la oración exacta del contexto que contiene la respuesta de referencia."""
    sentences = re.split(r"(?<=[.!?])\s+", context)
    for sent in sentences:
        if answer_text in sent:
            return sent
    lower_ans = answer_text.lower()
    for sent in sentences:
        if lower_ans in sent.lower():
            return sent
    return context


def prepare_corpus_and_eval(
    raw_squad_path: Path,
    data_dir: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Construye los directorios raw/, processed/ y eval/ desde dev-v2.0.json."""
    if not raw_squad_path.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo fuente SQuAD 2.0 en {raw_squad_path}. "
            f"Descárgalo desde {SOURCE_URL}."
        )

    raw_dir = data_dir / "raw"
    processed_dir = data_dir / "processed"
    docs_dir = processed_dir / "docs"
    eval_dir = data_dir / "eval"

    for directory in (raw_dir, processed_dir, docs_dir, eval_dir):
        directory.mkdir(parents=True, exist_ok=True)

    with raw_squad_path.open("r", encoding="utf-8") as f:
        raw_data = json.load(f)

    by_title = {art["title"]: art for art in raw_data["data"]}

    raw_extract: list[dict[str, Any]] = []
    built_corpus: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    answerable_pool: dict[str, list[dict[str, Any]]] = {}
    impossible_pool: dict[str, list[dict[str, Any]]] = {}

    for title in SELECTED_TITLES:
        para = by_title[title]["paragraphs"][0]
        raw_context = para["context"]
        cleaned = clean_text(raw_context)
        content_hash = text_sha256(cleaned)

        if content_hash in seen_hashes:
            continue
        seen_hashes.add(content_hash)

        doc_id = make_doc_id(title, 0)
        raw_extract.append(
            {
                "doc_id": doc_id,
                "article_title": title,
                "paragraph_index": 0,
                "source_url": SOURCE_URL,
                "dataset_version": DATASET_VERSION,
                "access_date": ACCESS_DATE,
                "license": LICENSE,
                "raw_text": raw_context,
            }
        )

        doc_entry = {
            "doc_id": doc_id,
            "article_title": title,
            "section": "paragraph_0",
            "paragraph_index": 0,
            "source_url": SOURCE_URL,
            "dataset_version": DATASET_VERSION,
            "access_date": ACCESS_DATE,
            "license": LICENSE,
            "language": "en",
            "word_count": len(cleaned.split()),
            "char_count": len(cleaned),
            "content_sha256": content_hash,
            "text": cleaned,
        }
        built_corpus.append(doc_entry)
        (docs_dir / f"{doc_id}.txt").write_text(cleaned, encoding="utf-8")

        ans_qas: list[dict[str, Any]] = []
        imp_qas: list[dict[str, Any]] = []
        for qa in para["qas"]:
            if not qa.get("is_impossible", False):
                ref_answers = list(dict.fromkeys(a["text"] for a in qa["answers"]))
                evidence = find_evidence_sentence(cleaned, ref_answers[0])
                ans_qas.append(
                    {
                        "qas_id": qa["id"],
                        "doc_id": doc_id,
                        "article_title": title,
                        "question": qa["question"],
                        "is_impossible": False,
                        "reference_answers": ref_answers,
                        "evidence_fragment": evidence,
                    }
                )
            else:
                imp_qas.append(
                    {
                        "qas_id": qa["id"],
                        "doc_id": doc_id,
                        "article_title": title,
                        "question": qa["question"],
                        "is_impossible": True,
                        "reference_answers": [],
                        "evidence_fragment": None,
                        "absence_justification": ABSENCE_JUSTIFICATIONS.get(doc_id, ""),
                    }
                )

        answerable_pool[doc_id] = ans_qas
        impossible_pool[doc_id] = imp_qas

    # Guardar originales extraídos y textos procesados separados
    (raw_dir / "selected_raw_documents.json").write_text(
        json.dumps(raw_extract, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (processed_dir / "corpus.json").write_text(
        json.dumps(built_corpus, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Partición reproducible dev (20) y test (20), idéntica al Avance 1
    rng = random.Random(seed)
    dev_ans: list[dict[str, Any]] = []
    test_ans: list[dict[str, Any]] = []
    extra_dev_docs = {d["doc_id"] for d in built_corpus[:4]}
    extra_test_docs = {d["doc_id"] for d in built_corpus[4:8]}

    for doc in built_corpus:
        doc_id = doc["doc_id"]
        pool = list(answerable_pool[doc_id])
        rng.shuffle(pool)
        n_dev = 2 if doc_id in extra_dev_docs else 1
        n_test = 2 if doc_id in extra_test_docs else 1
        dev_ans.extend(pool[:n_dev])
        test_ans.extend(pool[n_dev : n_dev + n_test])

    dev_imp: list[dict[str, Any]] = []
    test_imp: list[dict[str, Any]] = []
    for doc in built_corpus[:4]:
        pool = list(impossible_pool[doc["doc_id"]])
        rng.shuffle(pool)
        dev_imp.append(pool[0])
    for doc in built_corpus[4:8]:
        pool = list(impossible_pool[doc["doc_id"]])
        rng.shuffle(pool)
        test_imp.append(pool[0])

    dev_questions = dev_ans + dev_imp
    test_questions = test_ans + test_imp

    # Verificación de integridad
    overlap = {q["qas_id"] for q in dev_questions} & {q["qas_id"] for q in test_questions}
    if overlap:
        raise RuntimeError(f"Traslape detectado entre dev y test: {overlap}")

    (eval_dir / "dev_questions.json").write_text(
        json.dumps(dev_questions, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (eval_dir / "test_questions.json").write_text(
        json.dumps(test_questions, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    corpus_hash = text_sha256(
        json.dumps([d["content_sha256"] for d in built_corpus], sort_keys=True)
    )

    manifest = {
        "corpus_sha256": corpus_hash,
        "dataset_version": DATASET_VERSION,
        "source_url": SOURCE_URL,
        "access_date": ACCESS_DATE,
        "license": LICENSE,
        "documents_count": len(built_corpus),
        "total_words": sum(d["word_count"] for d in built_corpus),
        "total_chars": sum(d["char_count"] for d in built_corpus),
        "dev_questions": len(dev_questions),
        "test_questions": len(test_questions),
    }
    (processed_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest
