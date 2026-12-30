from __future__ import annotations

import html


DECISION_LABELS = {
    "APROBADA": "Aprobada",
    "REVISION_HUMANA": "Revisión humana",
    "RECHAZADA": "Rechazada",
}


def format_stats_cards_html(cards: list[tuple[str, str]]) -> str:
    items = "".join(
        (
            '<div class="stats-card">'
            f'<span class="stats-label">{html.escape(str(label), quote=True)}</span>'
            f'<span class="stats-value">{html.escape(str(value), quote=True)}</span>'
            "</div>"
        )
        for label, value in cards
    )
    return f'<div class="stats-grid">{items}</div>'


def format_decision_card_html(result: dict, card_color: str) -> str:
    decision = str(result.get("decision", ""))
    label = html.escape(DECISION_LABELS.get(decision, decision), quote=True)
    safe_color = html.escape(card_color, quote=True)
    threshold = float(result.get("threshold", 0.0))
    anomaly_score = float(result.get("anomaly_score", 0.0))
    latency_ms = float(result.get("latency_ms", 0.0))
    pct = anomaly_score / threshold * 100.0 if threshold > 0 else 0.0
    return (
        f'<div class="status-card" style="--status-color:{safe_color};">'
        f"<div><strong>{label}</strong></div>"
        f"<div>Puntaje de anomalía: <b>{pct:.1f}%</b> | "
        f"Umbral: <b>100.0%</b> | "
        f"Latencia: <b>{latency_ms / 1000:.3f} s</b></div>"
        "</div>"
    )


def format_copilot_card_html(
    technical_report: dict,
    retrieved_sections: list[dict],
) -> str:
    title = html.escape(
        str(technical_report.get("title", "Recomendación técnica")),
        quote=True,
    )
    actions = "".join(
        f"<li>{html.escape(str(action), quote=True)}</li>"
        for action in list(technical_report.get("actions", []))[:3]
    )
    safety = html.escape(str(technical_report.get("safety", "")), quote=True)
    source_sections = html.escape(
        ", ".join(str(section.get("section", "")) for section in retrieved_sections),
        quote=True,
    )
    return (
        '<div class="status-card" style="--status-color:#2563EB;">'
        f"<strong>{title}</strong>"
        "<b>Acciones recomendadas</b>"
        f"<ul>{actions}</ul>"
        f"<p><b>Seguridad:</b> {safety}</p>"
        f"<p><b>Sección aplicada:</b> {source_sections}</p>"
        "</div>"
    )
