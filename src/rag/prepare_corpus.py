import hashlib
import json
import random
import re
from pathlib import Path

from src.rag.config import settings

SELECTED_TITLES = [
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

SOURCE_NAME = "Stanford Question Answering Dataset 2.0 (SQuAD 2.0)"
SOURCE_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
SOURCE_LICENSE = "CC BY-SA 4.0"
DATASET_VERSION = "v2.0"
ACCESS_DATE = "2026-12-08"

ABSENCE_JUSTIFICATIONS = {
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
    """Limpia saltos de línea anómalos y espacios duplicados sin alterar el contenido."""
    cleaned = text.replace("O\n2", "O2")
    cleaned = re.sub(r"[\r\n]+", " ", cleaned)
    cleaned = re.sub(r" {2,}", " ", cleaned).strip()
    return cleaned


def sha256_text(text: str) -> str:
    """Calcula el hash SHA-256 de un texto para control de duplicados y cambios."""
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


def build_dataset(raw_path: Path | None = None) -> dict:
    """Construye el corpus limpio con metadatos y las particiones disjuntas dev/test."""
    input_path = raw_path or settings.raw_squad_path
    if not input_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo fuente: {input_path}")

    with input_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    by_title = {art["title"]: art for art in raw["data"]}

    settings.corpus_dir.mkdir(parents=True, exist_ok=True)
    settings.docs_dir.mkdir(parents=True, exist_ok=True)
    settings.eval_dir.mkdir(parents=True, exist_ok=True)

    built_corpus = []
    seen_hashes = set()
    answerable_pool = {}
    impossible_pool = {}

    for title in SELECTED_TITLES:
        para = by_title[title]["paragraphs"][0]
        cleaned = clean_text(para["context"])
        content_hash = sha256_text(cleaned)

        if content_hash in seen_hashes:
            raise ValueError(f"Contexto duplicado detectado para {title}")
        seen_hashes.add(content_hash)

        doc_id = make_doc_id(title, 0)
        doc_entry = {
            "doc_id": doc_id,
            "article_title": title.replace("_", " "),
            "raw_title": title,
            "source_name": SOURCE_NAME,
            "source_url": SOURCE_URL,
            "license": SOURCE_LICENSE,
            "dataset_version": DATASET_VERSION,
            "access_date": ACCESS_DATE,
            "language": "en",
            "paragraph_index": 0,
            "location": "paragraph_0 (intro)",
            "sha256": content_hash,
            "word_count": len(cleaned.split()),
            "char_count": len(cleaned),
            "text": cleaned,
        }
        built_corpus.append(doc_entry)
        (settings.docs_dir / f"{doc_id}.txt").write_text(cleaned, encoding="utf-8")

        ans_qas = []
        imp_qas = []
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

    corpus_path = settings.corpus_dir / "corpus.json"
    corpus_path.write_text(
        json.dumps(built_corpus, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Partición determinista idéntica al Avance (semilla 42)
    rng = random.Random(42)
    dev_ans, test_ans = [], []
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

    dev_imp, test_imp = [], []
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

    overlap = {q["qas_id"] for q in dev_questions} & {q["qas_id"] for q in test_questions}
    assert len(overlap) == 0, f"Traslape detectado entre dev y test: {overlap}"

    (settings.eval_dir / "dev_questions.json").write_text(
        json.dumps(dev_questions, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (settings.eval_dir / "test_questions.json").write_text(
        json.dumps(test_questions, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    summary = {
        "docs": len(built_corpus),
        "unique_hashes": len(seen_hashes),
        "dev_total": len(dev_questions),
        "dev_answerable": len(dev_ans),
        "dev_impossible": len(dev_imp),
        "test_total": len(test_questions),
        "test_answerable": len(test_ans),
        "test_impossible": len(test_imp),
    }
    return summary


if __name__ == "__main__":
    info = build_dataset()
    print("Corpus y particiones generados correctamente:")
    for k, v in info.items():
        print(f"  - {k}: {v}")