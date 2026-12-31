from collections.abc import Iterable, Sequence
import json
import logging
import math
import os
from pathlib import Path
import re
import urllib.parse
import urllib.request


logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANUAL_PATH = PROJECT_ROOT / "docs" / "quality_manual.md"
DEFAULT_OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"


def validate_https_url(url: str) -> str:
    """Enforce HTTPS scheme and non-empty host to prevent SSRF / file:// reads."""
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"URL no permitida (se requiere HTTPS): {url!r}")
    return url.strip()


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


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class ManualRetriever:
    """Hybrid retriever combining exact section lookup with TF-IDF cosine ranking."""

    def __init__(self, chunks: Sequence[dict]):
        self.chunks = list(chunks)
        self._section_index: dict[str, dict] = {
            chunk["section"].strip().lower(): chunk for chunk in self.chunks
        }
        documents = [
            f'{chunk["section"]}\n{chunk["text"]}'
            for chunk in self.chunks
        ]
        self.vectorizer = None
        self.matrix = None
        self._fallback_tokens: list[set[str]] = []

        if not documents:
            return
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer

            self.vectorizer = TfidfVectorizer(
                lowercase=True,
                stop_words=None,
                ngram_range=(1, 2),
            )
            self.matrix = self.vectorizer.fit_transform(documents)
        except ImportError:
            self._fallback_tokens = [set(_tokenize(doc)) for doc in documents]

    def _rank_by_similarity(self, query: str) -> list[tuple[int, float]]:
        if not self.chunks or not query.strip():
            return []
        if self.vectorizer is not None and self.matrix is not None:
            from sklearn.metrics.pairwise import cosine_similarity

            q_vec = self.vectorizer.transform([query])
            sims = cosine_similarity(q_vec, self.matrix).ravel()
            scored = [
                (idx, float(score))
                for idx, score in enumerate(sims)
                if float(score) > 0.05
            ]
        else:
            q_tokens = set(_tokenize(query))
            if not q_tokens:
                return []
            scored = []
            for idx, doc_tokens in enumerate(self._fallback_tokens):
                if not doc_tokens:
                    continue
                cosine = len(q_tokens & doc_tokens) / math.sqrt(
                    len(q_tokens) * len(doc_tokens)
                )
                if cosine > 0.05:
                    scored.append((idx, cosine))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored

    def retrieve(
        self,
        category: str,
        decision: str,
        limit: int = 2,
    ) -> list[dict]:
        if not self.chunks or limit <= 0:
            return []
        cat_clean = category.strip().lower()
        dec_clean = decision.strip().lower()
        if not cat_clean:
            return []

        exact_section = f"{cat_clean} - {dec_clean}"
        results: list[dict] = []
        seen_sections: set[str] = set()

        exact_chunk = self._section_index.get(exact_section)
        if exact_chunk is not None:
            results.append(dict(exact_chunk))
            seen_sections.add(exact_section)

        if len(results) < limit:
            for idx, _ in self._rank_by_similarity(f"{cat_clean} {dec_clean}"):
                chunk = self.chunks[idx]
                sec_key = chunk["section"].strip().lower()
                if sec_key in seen_sections:
                    continue
                if cat_clean in sec_key:
                    results.append(dict(chunk))
                    seen_sections.add(sec_key)
                    if len(results) >= limit:
                        break
        return results[:limit]


def openai_json_chat(
    *,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.0,
    max_tokens: int = 180,
) -> dict:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY no configurada")

    endpoint = validate_https_url(
        os.getenv("OPENAI_API_URL", DEFAULT_OPENAI_CHAT_URL)
    )
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    payload = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "response_format": {"type": "json_object"},
    }
    request = urllib.request.Request(  # noqa: S310  # nosec B310
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310  # nosec B310
        result = json.loads(response.read().decode("utf-8"))
    content = result["choices"][0]["message"]["content"]
    return json.loads(content)


def _openai_json_chat(prompt: str, temperature: float) -> dict:
    return openai_json_chat(
        system_prompt=(
            "Eres un copiloto técnico industrial. Usa únicamente el JSON "
            "de inspección y los fragmentos del manual proporcionados."
        ),
        user_prompt=prompt,
        temperature=temperature,
    )


def generar_reporte_tecnico(
    inspection_result: dict,
    manual_chunks: Iterable[dict],
) -> dict:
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
        except Exception as exc:
            logger.warning("Fallo consulta LLM en copiloto RAG; usando modo offline: %s", exc)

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
