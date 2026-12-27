import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Iterable, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANUAL_PATH = PROJECT_ROOT / "docs" / "quality_manual.md"


def chunk_manual(document_path: str | Path = MANUAL_PATH) -> list[dict]:
    text = Path(document_path).read_text(encoding="utf-8")
    chunks: list[dict] = []
    current_heading = None
    current_lines: list[str] = []

    for line in text.splitlines():
        match = re.match(r"^##\s+(.+?)\s*$", line)
        if match:
            if current_heading is not None:
                chunks.append(
                    {
                        "section": current_heading,
                        "text": "\n".join(current_lines).strip(),
                    }
                )
            current_heading = match.group(1).strip()
            current_lines = []
        elif current_heading is not None:
            current_lines.append(line)

    if current_heading is not None:
        chunks.append(
            {
                "section": current_heading,
                "text": "\n".join(current_lines).strip(),
            }
        )
    return [chunk for chunk in chunks if chunk["text"]]


class ManualRetriever:
    def __init__(self, chunks: Sequence[dict]):
        self.chunks = list(chunks)
        documents = [
            f'{chunk["section"]}\n{chunk["text"]}'
            for chunk in self.chunks
        ]
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words=None,
            ngram_range=(1, 2),
        )
        self.matrix = (
            self.vectorizer.fit_transform(documents)
            if documents
            else None
        )

    def retrieve(
        self,
        category: str,
        decision: str,
        limit: int = 2,
    ) -> list[dict]:
        if self.matrix is None:
            return []
        exact_section = f"{category.strip()} - {decision.strip()}".lower()
        exact_chunks = [
            dict(chunk)
            for chunk in self.chunks
            if chunk["section"].strip().lower() == exact_section
        ]
        return exact_chunks[:max(1, min(limit, 1))]


def _openai_json_chat(prompt: str, temperature: float) -> dict:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY no configurada")

    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    payload = {
        "model": model,
        "temperature": temperature,
        "max_tokens": 180,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Eres un copiloto técnico industrial. Usa únicamente el JSON "
                    "de inspección y los fragmentos del manual proporcionados."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "response_format": {"type": "json_object"},
    }
    request = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        result = json.loads(response.read().decode("utf-8"))
    content = result["choices"][0]["message"]["content"]
    return json.loads(content)


def generar_reporte_tecnico(
    inspection_result: dict,
    manual_chunks: Iterable[dict],
) -> dict:
    category = str(inspection_result.get("category", "desconocida"))
    decision = str(inspection_result.get("decision", "desconocida"))
    score = float(inspection_result.get("anomaly_score", 0.0))
    threshold = float(inspection_result.get("threshold", 0.0))
    chunks = list(manual_chunks)
    sections = [
        {
            "section": chunk["section"],
            "text": chunk["text"],
        }
        for chunk in chunks
    ]

    prompt = (
        "Genera un reporte técnico JSON conciso con las claves: "
        "title, actions, safety, source_sections.\n"
        "Incluye máximo 3 acciones breves y una nota de seguridad breve.\n"
        "No repitas categoría, decisión, puntaje ni umbral.\n"
        "Usa únicamente los datos y el fragmento del manual provistos.\n\n"
        f"INSPECTION_JSON={json.dumps(inspection_result, ensure_ascii=False)}\n"
        f"MANUAL_CHUNKS={json.dumps(sections, ensure_ascii=False)}"
    )

    if os.getenv("OPENAI_API_KEY"):
        try:
            llm_report = _openai_json_chat(prompt, temperature=0.0)
            llm_report.setdefault("title", "Recomendación del Copiloto")
            llm_report.setdefault("source_sections", [chunk["section"] for chunk in chunks])
            llm_report["summary"] = ""
            llm_report["actions"] = list(llm_report.get("actions", [])[:3])
            llm_report["mode"] = "llm"
            return llm_report
        except Exception:
            pass

    actions = []
    safety = "Verificar la seguridad del operario antes de manipular la pieza."
    for chunk in chunks[:1]:
        sentences = [
            sentence.strip()
            for sentence in re.split(r"[.!?]\s+", chunk["text"])
            if sentence.strip()
        ]
        actions.extend(sentences[:3])
        if "operario" in chunk["text"].lower():
            safety = next(
                (
                    sentence.strip()
                    for sentence in sentences
                    if "operario" in sentence.lower()
                ),
                safety,
            )

    return {
        "title": "Recomendación del Copiloto",
        "summary": "",
        "actions": actions[:3],
        "safety": safety,
        "source_sections": [chunk["section"] for chunk in chunks],
        "mode": "offline",
    }
