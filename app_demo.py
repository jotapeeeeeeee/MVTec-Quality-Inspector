import base64
import os
from pathlib import Path

import matplotlib.pyplot as plt
import requests
import streamlit as st


API_URL = os.getenv("INSPECTOR_API_URL", "http://127.0.0.1:8000").rstrip("/")
CATEGORIES = ("bottle", "cable", "metal_nut")
PROJECT_ROOT = Path(__file__).resolve().parent

DECISION_LABELS = {
    "APROBADA": "Aprobada",
    "REVISION_HUMANA": "Revisión humana",
    "RECHAZADA": "Rechazada",
}

CATEGORY_LABELS = {
    "bottle": "Botella",
    "cable": "Cable",
    "metal_nut": "Tuerca metálica",
}

DRIFT_LABELS = {
    "OK": "Sin deriva detectada",
    "ALERTA_DRIFT": "Alerta de deriva",
    "INSUFICIENTES_DATOS": "Datos insuficientes",
}

VNG_PRIMARY = "#2563eb"
VNG_PRIMARY_HOVER = "#1d4ed8"
VNG_PRIMARY_FOREGROUND = "#ffffff"


def render_stats_cards(cards: list[tuple[str, str]]) -> None:
    items = "".join(
        (
            '<div class="stats-card">'
            f'<span class="stats-label">{label}</span>'
            f'<span class="stats-value">{value}</span>'
            "</div>"
        )
        for label, value in cards
    )
    st.markdown(
        f'<div class="stats-grid">{items}</div>',
        unsafe_allow_html=True,
    )


st.set_page_config(
    page_title="MVTec Quality Inspector",
    page_icon="🛡",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root {
        --vng-primary: #2563eb;
        --vng-primary-hover: #1d4ed8;
        --vng-primary-foreground: #ffffff;
        --vng-radius-md: 10px;
        --vng-transition-speed: 200ms;
        --accent: var(--vng-primary);
        --accent-strong: var(--vng-primary-hover);
        --surface: rgba(22, 27, 34, 0.92);
        --surface-strong: #171b22;
        --border: rgba(255, 255, 255, 0.09);
        --muted: #9da7b3;
    }
    .dark {
        --vng-primary: #60a5fa;
        --vng-primary-hover: #93c5fd;
        --vng-primary-foreground: #09090b;
        --accent: var(--vng-primary);
        --accent-strong: var(--vng-primary-hover);
    }
    .stApp {
        background:
            radial-gradient(circle at 82% 0%, rgba(139, 92, 246, 0.16), transparent 28rem),
            linear-gradient(145deg, #0d1117 0%, #11151c 55%, #0d1117 100%);
    }
    section[data-testid="stSidebar"] {
        background: rgba(13, 17, 23, 0.96);
        border-right: 1px solid var(--border);
    }
    section[data-testid="stSidebar"] > div {
        padding-top: 1.5rem;
    }
    .block-container {
        max-width: 1320px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    h1, h2, h3, [data-testid="stMetricLabel"] {
        color: #f7f8fa !important;
    }
    h1 {
        letter-spacing: -0.035em;
        font-size: 2.25rem !important;
    }
    .flip-text {
        display: inline-flex;
        flex-wrap: wrap;
        perspective: 1000px;
        letter-spacing: -0.035em;
    }
    .flip-word {
        display: inline-flex;
        white-space: nowrap;
        margin-right: 0.24em;
    }
    .flip-char {
        display: inline-block;
        transform-origin: 50% 55%;
        animation: vengeance-flip 2.2s cubic-bezier(.2,.75,.25,1) both;
        animation-delay: calc(var(--flip-index) * 45ms);
    }
    @keyframes vengeance-flip {
        0% { opacity: 0; transform: rotateX(-75deg) translateY(12px); filter: blur(3px); }
        55% { opacity: 1; transform: rotateX(12deg) translateY(-2px); filter: blur(0); }
        100% { opacity: 1; transform: rotateX(0deg) translateY(0); }
    }
    .hero {
        display: flex;
        align-items: center;
        gap: 16px;
        margin-bottom: 1.15rem;
        padding: 18px 20px;
        border: 1px solid var(--border);
        border-radius: 18px;
        background: linear-gradient(135deg, color-mix(in srgb, var(--vng-primary) 13%, transparent), rgba(255,255,255,.025));
        box-shadow: 0 18px 40px rgba(0,0,0,.18);
    }
    .hero-mark {
        display: grid;
        width: 48px;
        height: 48px;
        place-items: center;
        border-radius: 14px;
        background: linear-gradient(135deg, var(--vng-primary), var(--vng-primary-hover));
        font-size: 24px;
        box-shadow: 0 10px 30px color-mix(in srgb, var(--vng-primary) 28%, transparent);
    }
    .hero h1 {
        margin: 0;
    }
    .hero p {
        margin: 4px 0 0;
        color: var(--muted);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid var(--border);
    }
    .stTabs [data-baseweb="tab"] {
        height: 48px;
        padding: 0 18px;
        border-radius: 10px 10px 0 0;
        color: var(--muted);
    }
    .stTabs [aria-selected="true"] {
        color: #ffffff !important;
        border: 1px solid color-mix(in srgb, var(--vng-primary) 28%, transparent) !important;
        border-bottom: 2px solid var(--vng-primary) !important;
        background:
            radial-gradient(90px 24px at 50% 100%, color-mix(in srgb, var(--vng-primary) 30%, transparent), transparent 70%),
            linear-gradient(180deg, color-mix(in srgb, var(--vng-primary) 10%, transparent), transparent);
        box-shadow: 0 -8px 22px color-mix(in srgb, var(--vng-primary) 12%, transparent);
        border-radius: var(--vng-radius-md) var(--vng-radius-md) 0 0;
    }
    .stTabs [data-baseweb="tab"] {
        position: relative;
        overflow: hidden;
        transition: color var(--vng-transition-speed) ease, background var(--vng-transition-speed) ease, box-shadow var(--vng-transition-speed) ease;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #ffffff;
        background: radial-gradient(120px 30px at var(--spotlight-x,50%) 100%, color-mix(in srgb, var(--vng-primary) 18%, transparent), transparent 70%);
    }
    .stats-grid {
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 12px;
        margin: 12px 0 18px;
    }
    .stats-card {
        position: relative;
        min-height: 104px;
        padding: 16px;
        overflow: hidden;
        border: 1px solid var(--border);
        border-radius: 14px;
        background:
            linear-gradient(145deg, rgba(255,255,255,.035), transparent),
            var(--surface);
        box-shadow: 0 12px 30px rgba(0,0,0,.12);
        animation: stats-enter 1.25s cubic-bezier(.2,.75,.25,1) both;
    }
    .stats-card:nth-child(2) { animation-delay: .08s; }
    .stats-card:nth-child(3) { animation-delay: .16s; }
    .stats-card:nth-child(4) { animation-delay: .24s; }
    .stats-card:nth-child(5) { animation-delay: .32s; }
    .stats-card::after {
        content: "";
        position: absolute;
        width: 70px;
        height: 70px;
        right: -38px;
        bottom: -38px;
        border-radius: 50%;
        background: color-mix(in srgb, var(--vng-primary) 12%, transparent);
        filter: blur(2px);
    }
    .stats-label {
        color: var(--muted);
        font-size: .78rem;
        font-weight: 700;
        letter-spacing: .02em;
        text-transform: uppercase;
    }
    .stats-value {
        display: block;
        margin-top: 9px;
        color: #ffffff;
        font-size: 1.55rem;
        font-weight: 750;
        line-height: 1;
        font-variant-numeric: tabular-nums;
    }
    @keyframes stats-enter {
        0% { opacity: 0; transform: translateY(14px) scale(.98); filter: blur(5px); }
        100% { opacity: 1; transform: translateY(0) scale(1); filter: blur(0); }
    }
    @media (max-width: 900px) {
        .stats-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    [data-testid="stMetric"] {
        padding: 16px;
        border: 1px solid var(--border);
        border-radius: 14px;
        background: var(--surface);
        box-shadow: 0 12px 30px rgba(0,0,0,.12);
    }
    [data-testid="stMetricValue"] {
        color: #ffffff;
    }
    .stButton > button,
    [data-testid="stFormSubmitButton"] > button {
        position: relative;
        isolation: isolate;
        overflow: hidden;
        border: 1.5px solid color-mix(in srgb, var(--vng-primary) 72%, transparent);
        border-radius: 999px;
        background: transparent;
        color: var(--vng-primary-foreground);
        font-weight: 700;
        box-shadow: inset 0 0 0 1px color-mix(in srgb, var(--vng-primary) 8%, transparent), 0 8px 22px color-mix(in srgb, var(--vng-primary-hover) 16%, transparent);
        transition: transform var(--vng-transition-speed) ease, box-shadow var(--vng-transition-speed) ease, border-color var(--vng-transition-speed) ease;
    }
    .stButton > button::before,
    [data-testid="stFormSubmitButton"] > button::before {
        content: "";
        position: absolute;
        z-index: -1;
        left: -25%;
        bottom: -145%;
        width: 150%;
        aspect-ratio: 1;
        border-radius: 43% 57% 46% 54%;
        background: radial-gradient(circle at 50% 35%, var(--vng-primary) 0, var(--vng-primary-hover) 100%);
        transform: translateY(42%);
        transition: bottom .55s cubic-bezier(.2,.75,.25,1), transform .55s cubic-bezier(.2,.75,.25,1);
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        border-color: var(--vng-primary);
        box-shadow: 0 12px 30px color-mix(in srgb, var(--vng-primary-hover) 28%, transparent);
    }
    .stButton > button:hover::before,
    [data-testid="stFormSubmitButton"] > button:hover::before {
        bottom: -34%;
        transform: translateY(0) rotate(8deg);
    }
    .stButton > button:active,
    [data-testid="stFormSubmitButton"] > button:active {
        transform: scale(.985);
    }
    [data-testid="stFileUploader"] {
        border: 1px dashed color-mix(in srgb, var(--vng-primary) 45%, transparent);
        border-radius: 12px;
        padding: 8px;
    }
    hr {
        border-color: var(--border);
    }
    .status-card {
        margin: 12px 0 20px;
        padding: 18px 20px;
        border: 1px solid var(--border);
        border-left: 4px solid var(--status-color);
        border-radius: 14px;
        background: var(--surface);
        box-shadow: 0 14px 34px rgba(0,0,0,.14);
    }
    .status-card strong {
        color: var(--status-color);
        font-size: 1.15rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <div class="hero-mark">S</div>
        <div>
            <h1 class="flip-text" aria-label="MVTec Quality Inspector">
    """
    + "".join(
        (
            f'<span class="flip-word">'
            + "".join(
                f'<span class="flip-char" style="--flip-index:{index}">{char}</span>'
                if char != " "
                else " "
                for index, char in enumerate(word)
            )
            + "</span>"
        )
        for word in ["MVTec", "Quality", "Inspector"]
    )
    + """
            </h1>
            <p>Inspección visual industrial con ResNet18 y memoria de parches</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_inspect, tab_monitoring = st.tabs(["Inspección y puntaje", "Monitoreo y deriva"])

with st.sidebar:
    st.header("Configuración")
    category_label = st.selectbox(
        "Categoría",
        [CATEGORY_LABELS[item] for item in CATEGORIES],
    )
    category = next(
        key for key, label in CATEGORY_LABELS.items() if label == category_label
    )
    review_band_pct = st.slider(
        "Banda de revisión humana",
        min_value=1,
        max_value=15,
        value=5,
        format="%d%%",
    ) / 100.0
    source = st.radio("Fuente de imagen", ("Ejemplo", "Subir foto"))

    uploaded = None
    if source == "Subir foto":
        uploaded = st.file_uploader(
            "Imagen PNG, JPG o JPEG",
            type=["png", "jpg", "jpeg"],
        )
    else:
        test_dir = PROJECT_ROOT / "data" / "raw" / category / "test"
        image_paths = sorted(
            path for path in test_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )
        if not image_paths:
            st.warning("No hay imágenes de ejemplo para esta categoría.")
        else:
            labels = [str(path.relative_to(PROJECT_ROOT)) for path in image_paths]
            selected_label = st.selectbox("Imagen de ejemplo", labels)
            selected_path = PROJECT_ROOT / selected_label

    inspect_button = st.button("Inspeccionar", type="primary", use_container_width=True)

with tab_inspect:
    if inspect_button:
        if source == "Subir foto":
            if uploaded is None:
                st.warning("Seleccione una imagen.")
                st.stop()
            image_name = uploaded.name
            image_bytes = uploaded.getvalue()
        else:
            if not image_paths:
                st.warning("No hay imágenes de ejemplo.")
                st.stop()
            image_name = selected_path.name
            image_bytes = selected_path.read_bytes()

        try:
            response = requests.post(
                f"{API_URL}/inspect",
                files={"file": (image_name, image_bytes)},
                data={
                    "category": category,
                    "review_band_pct": str(review_band_pct),
                    "include_report": "true",
                },
                timeout=120,
            )
            response.raise_for_status()
            result = response.json()
        except requests.RequestException as exc:
            st.error(f"No se pudo consultar la API: {exc}")
            st.stop()

        decision = result["decision"]
        if decision == "APROBADA":
            card_color = "#1B7F3B"
        elif decision == "REVISION_HUMANA":
            card_color = "#B7791F"
        else:
            card_color = "#C53030"

        st.markdown(
            f"""
            <div class="status-card" style="--status-color:{card_color};">
                <div>
                    <strong>{DECISION_LABELS.get(decision, decision)}</strong>
                </div>
                <div>Puntaje de anomalía: <b>{(result["anomaly_score"] / result["threshold"] * 100.0 if result["threshold"] > 0 else 0):.1f}%</b> |
                     Umbral: <b>100.0%</b> |
                     Latencia: <b>{result["latency_ms"] / 1000:.3f} s</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        technical_report = result.get("technical_report")
        retrieved_sections = result.get("retrieved_manual_sections", [])
        if technical_report:
            actions = "".join(
                f"<li>{action}</li>"
                for action in technical_report.get("actions", [])[:3]
            )
            source_sections = ", ".join(
                section["section"] for section in retrieved_sections
            )
            st.subheader("Recomendación del Copiloto (RAG)")
            st.markdown(
                f"""
                <div class="status-card" style="--status-color:#2563EB;">
                    <strong>{technical_report.get("title", "Recomendación técnica")}</strong>
                    <b>Acciones recomendadas</b>
                    <ul>{actions}</ul>
                    <p><b>Seguridad:</b> {technical_report.get("safety", "")}</p>
                    <p><b>Sección aplicada:</b> {source_sections}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        original_bytes = base64.b64decode(result["original_base64"])
        heatmap_bytes = base64.b64decode(result["heatmap_base64"])
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Imagen original")
            st.image(original_bytes, use_container_width=True)
        with col2:
            st.subheader("Mapa de calor")
            st.image(heatmap_bytes, use_container_width=True)

    st.divider()
    st.subheader("Métricas en vivo")
    try:
        metrics_response = requests.get(f"{API_URL}/metrics", timeout=10)
        metrics_response.raise_for_status()
        metrics = metrics_response.json()
    except requests.RequestException as exc:
        st.warning(f"Metricas no disponibles: {exc}")
    else:
        render_stats_cards([
            ("Inspecciones", str(metrics["total_inspections"])),
            ("Aprobadas", f'{metrics["approved_pct"]:.2f}%'),
            ("Revisión humana", f'{metrics["human_review_pct"]:.2f}%'),
            ("Rechazadas", f'{metrics["rejected_pct"]:.2f}%'),
            (
                "Latencia p50 / p95 / p99",
                f'{metrics["p50_latency_ms"]:.1f} / '
                f'{metrics["p95_latency_ms"]:.1f} / '
                f'{metrics["p99_latency_ms"]:.1f} ms',
            ),
        ])

with tab_monitoring:
    window_size = st.slider("Ventana deslizante", 10, 200, 30, 10)
    if st.button("Actualizar monitoreo", type="primary"):
        st.session_state.monitoring_refresh = True

    try:
        response = requests.get(
            f"{API_URL}/monitoring/drift",
            params={"category": category, "window_size": window_size},
            timeout=30,
        )
        response.raise_for_status()
        report = response.json()
    except requests.RequestException as exc:
        st.error(f"No se pudo consultar el monitoreo: {exc}")
        st.stop()

    drift_status = report["drift"]["drift_status"]
    if drift_status == "OK":
        status_color = "#22C55E"
        status_label = DRIFT_LABELS["OK"]
    elif drift_status == "ALERTA_DRIFT":
        status_color = "#EF4444"
        status_label = DRIFT_LABELS["ALERTA_DRIFT"]
    else:
        status_color = "#F59E0B"
        status_label = DRIFT_LABELS["INSUFICIENTES_DATOS"]
    p_value = report["drift"]["p_value"]
    p_text = "N/D" if p_value is None else f"{p_value:.6f}"
    st.markdown(
        f'<div class="status-card" style="--status-color:{status_color};">'
        f"<strong>{status_label}</strong>"
        f"<div style='margin-top:8px'><b>Valor p de Kolmogorov-Smirnov:</b> {p_text}</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    operational = report["operational"]
    ml = report["ml"]
    render_stats_cards([
        ("Peticiones", str(operational["total_requests"])),
        ("Éxito", f'{operational["success_rate_pct"]:.2f}%'),
        ("Aprobada", f'{ml["approved_pct"]:.2f}%'),
        ("Revisión humana", f'{ml["human_review_pct"]:.2f}%'),
        ("Rechazada", f'{ml["rejected_pct"]:.2f}%'),
    ])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_facecolor("#11151c")
    reference = report["reference_scores"]
    recent = report["timeseries"]["anomaly_score"]
    for axis in axes:
        axis.set_facecolor("#171b22")
        axis.tick_params(colors="#aeb7c2")
        for spine in axis.spines.values():
            spine.set_edgecolor("#394150")
        axis.xaxis.label.set_color("#d9dee7")
        axis.yaxis.label.set_color("#d9dee7")
        axis.title.set_color("#f7f8fa")
    axes[0].hist(reference, bins=20, alpha=0.55, color=VNG_PRIMARY, label="Validación sin anomalías")
    if recent:
        axes[0].hist(recent, bins=20, alpha=0.55, color="#22c55e", label="Producción reciente")
    axes[0].set_title("Distribución del puntaje de anomalía")
    axes[0].set_xlabel("Puntaje de anomalía")
    axes[0].set_ylabel("Frecuencia")
    legend = axes[0].legend(facecolor="#171b22", edgecolor="#394150")
    for text in legend.get_texts():
        text.set_color("#d9dee7")

    if recent:
        axes[1].plot(
            range(1, len(recent) + 1),
            recent,
            marker="o",
            color=VNG_PRIMARY,
            linewidth=2,
        )
    axes[1].set_title("Evolución temporal")
    axes[1].set_xlabel("Solicitud reciente")
    axes[1].set_ylabel("Puntaje de anomalía")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    st.pyplot(fig)
