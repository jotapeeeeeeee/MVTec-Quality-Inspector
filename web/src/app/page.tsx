"use client";

import { useEffect, useRef, useState } from "react";
import { LiquidButton } from "@/components/ui/liquid-button";
import { FlipText } from "@/components/ui/flip-text";
import StatsCounter from "@/components/ui/stats-counter";
import { SpotlightNavbar } from "@/components/ui/spotlight-navbar";
import { PerspectiveGrid } from "@/components/ui/perspective-grid";

type Section = "inspection" | "monitoring";

type Metrics = {
  total_inspections: number;
  approved_pct: number;
  human_review_pct: number;
  rejected_pct: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  p99_latency_ms: number;
};

type InspectResult = {
  decision: "APROBADA" | "REVISION_HUMANA" | "RECHAZADA";
  anomaly_score: number;
  threshold: number;
  latency_ms: number;
  original_base64: string;
  heatmap_base64: string;
  technical_report?: {
    title: string;
    summary: string;
    actions: string[];
    safety: string;
    source_sections: string[];
  };
  retrieved_manual_sections?: Array<{ section: string; text: string }>;
};

type DriftReport = {
  operational: {
    total_requests: number;
    success_rate_pct: number;
  };
  ml: {
    approved_pct: number;
    human_review_pct: number;
    rejected_pct: number;
  };
  drift: {
    drift_status: "OK" | "ALERTA_DRIFT" | "INSUFICIENTES_DATOS";
    p_value: number | null;
  };
  timeseries: {
    anomaly_score: number[];
  };
  reference_scores: number[];
};

const CATEGORY_LABELS = {
  bottle: "Botella",
  cable: "Cable",
  metal_nut: "Tuerca metálica",
};

const DECISION_LABELS = {
  APROBADA: "Aprobada",
  REVISION_HUMANA: "Revisión humana",
  RECHAZADA: "Rechazada",
};

const DRIFT_LABELS = {
  OK: "Sin deriva detectada",
  ALERTA_DRIFT: "Alerta de deriva",
  INSUFICIENTES_DATOS: "Datos insuficientes",
};

function formatAnomalyPercent(score: number, threshold: number) {
  if (!Number.isFinite(threshold) || threshold <= 0) return "N/D";
  return `${((score / threshold) * 100).toFixed(1)}%`;
}

function formatLatencySeconds(milliseconds: number) {
  return `${(milliseconds / 1000).toFixed(3)} s`;
}

export default function Home() {
  const [section, setSection] = useState<Section>("inspection");
  const [category, setCategory] = useState<keyof typeof CATEGORY_LABELS>("bottle");
  const [reviewBand, setReviewBand] = useState(5);
  const [windowSize, setWindowSize] = useState(30);
  const [file, setFile] = useState<File | null>(null);
  const [result, setResult] = useState<InspectResult | null>(null);
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [drift, setDrift] = useState<DriftReport | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const chartRef = useRef<HTMLCanvasElement>(null);

  async function loadMetrics() {
    try {
      const response = await fetch("/api/metrics", { cache: "no-store" });
      if (!response.ok) throw new Error("No se pudieron cargar las métricas.");
      setMetrics(await response.json());
    } catch (exception) {
      setError(exception instanceof Error ? exception.message : "Error de conexión.");
    }
  }

  async function loadDrift() {
    try {
      const response = await fetch(
        `/api/monitoring/drift?category=${category}&window_size=${windowSize}`,
        { cache: "no-store" },
      );
      if (!response.ok) throw new Error("No se pudo consultar el monitoreo.");
      setDrift(await response.json());
    } catch (exception) {
      setError(exception instanceof Error ? exception.message : "Error de conexión.");
    }
  }

  useEffect(() => {
    loadMetrics();
  }, []);

  useEffect(() => {
    if (section === "monitoring") loadDrift();
  }, [section, category, windowSize]);

  useEffect(() => {
    if (!drift || !chartRef.current) return;
    const canvas = chartRef.current;
    const context = canvas.getContext("2d");
    if (!context) return;

    const width = canvas.width;
    const height = canvas.height;
    context.clearRect(0, 0, width, height);
    context.fillStyle = "#111827";
    context.fillRect(0, 0, width, height);

    const values = drift.timeseries.anomaly_score;
    if (!values.length) return;
    const min = Math.min(...values);
    const max = Math.max(...values);
    const span = Math.max(max - min, 0.000001);
    context.strokeStyle = "#60a5fa";
    context.lineWidth = 3;
    context.beginPath();
    values.forEach((value, index) => {
      const x = values.length === 1 ? width / 2 : (index / (values.length - 1)) * (width - 32) + 16;
      const y = height - 16 - ((value - min) / span) * (height - 32);
      if (index === 0) context.moveTo(x, y);
      else context.lineTo(x, y);
    });
    context.stroke();
  }, [drift]);

  async function inspectImage() {
    if (!file) {
      setError("Selecciona una imagen antes de inspeccionar.");
      return;
    }
    setLoading(true);
    setError("");
    try {
      const form = new FormData();
      form.append("file", file);
      form.append("category", category);
      form.append("review_band_pct", String(reviewBand / 100));
      form.append("include_report", "true");
      const response = await fetch("/api/inspect", { method: "POST", body: form });
      if (!response.ok) {
        const body = await response.json();
        throw new Error(body.detail ?? "No se pudo procesar la imagen.");
      }
      setResult(await response.json());
      await loadMetrics();
    } catch (exception) {
      setError(exception instanceof Error ? exception.message : "Error de inspección.");
    } finally {
      setLoading(false);
    }
  }

  const decisionColor =
    result?.decision === "APROBADA"
      ? "#22c55e"
      : result?.decision === "REVISION_HUMANA"
        ? "#f59e0b"
        : "#ef4444";

  return (
    <div className="app-shell">
      <PerspectiveGrid
        className="perspective-bg"
        gridSize={20}
        showOverlay
        fadeRadius={82}
      />
      <main className="content">
        <header className="hero">
          <FlipText className="hero-title" duration={2.2} loop={false}>
            MVTec Quality Inspector
          </FlipText>
        </header>

        <SpotlightNavbar
          className="main-nav"
          defaultActiveIndex={section === "inspection" ? 0 : 1}
          items={[
            { label: "Inspección y puntaje", href: "#inspection" },
            { label: "Monitoreo y deriva", href: "#monitoring" },
          ]}
          onItemClick={(_, index) => setSection(index === 0 ? "inspection" : "monitoring")}
        />

        {error && <div className="alert">{error}</div>}

        {section === "inspection" ? (
          <section id="inspection" className="panel">
            <aside className="controls">
              <h2>Configuración</h2>
              <label>
                Categoría
                <select value={category} onChange={(event) => setCategory(event.target.value as keyof typeof CATEGORY_LABELS)}>
                  {Object.entries(CATEGORY_LABELS).map(([key, label]) => (
                    <option key={key} value={key}>{label}</option>
                  ))}
                </select>
              </label>
              <label>
                Banda de revisión humana
                <div className="range-row">
                  <input type="range" min="1" max="15" value={reviewBand} onChange={(event) => setReviewBand(Number(event.target.value))} />
                  <span>{reviewBand}%</span>
                </div>
              </label>
              <label>
                Imagen
                <input
                  id="inspection-file"
                  className="file-input"
                  type="file"
                  accept="image/png,image/jpeg"
                  onChange={(event) => setFile(event.target.files?.[0] ?? null)}
                />
                <label className="file-picker" htmlFor="inspection-file" title="Seleccionar imagen">
                  <span aria-hidden="true">+</span>
                  {file ? <small>{file.name}</small> : null}
                </label>
              </label>
              <LiquidButton
                variant="accent"
                size="lg"
                fillColor="#2563eb"
                textColor="#60a5fa"
                activeTextColor="#ffffff"
                borderColor="#60a5fa"
                disabled={loading}
                onClick={inspectImage}
              >
                {loading ? "Inspeccionando..." : "Inspeccionar"}
              </LiquidButton>
            </aside>

            <div className="inspection-area">
              {result ? (
                <>
                  <div className="decision" style={{ "--decision": decisionColor } as React.CSSProperties}>
                    <strong>{DECISION_LABELS[result.decision]}</strong>
                    <div>
                      Puntaje de anomalía: <b>{formatAnomalyPercent(result.anomaly_score, result.threshold)}</b>
                      {" · "}Umbral: <b>100.0%</b>
                      {" · "}Latencia: <b>{formatLatencySeconds(result.latency_ms)}</b>
                    </div>
                  </div>
                  {result.technical_report && (
                    <article className="copilot-card">
                      <h3>Recomendación del Copiloto (RAG)</h3>
                      <ul>
                        {result.technical_report.actions.map((action, index) => (
                          <li key={index}>{action}</li>
                        ))}
                      </ul>
                      <p><strong>Seguridad:</strong> {result.technical_report.safety}</p>
                      <p>
                        <strong>Sección aplicada:</strong>{" "}
                        {result.retrieved_manual_sections?.map((section) => section.section).join(", ") ??
                          result.technical_report.source_sections.join(", ")}
                      </p>
                    </article>
                  )}
                  <div className="image-grid">
                    <article>
                      <h3>Imagen original</h3>
                      <img src={`data:image/png;base64,${result.original_base64}`} alt="Imagen original" />
                    </article>
                    <article>
                      <h3>Mapa de calor</h3>
                      <img src={`data:image/png;base64,${result.heatmap_base64}`} alt="Mapa de calor" />
                    </article>
                  </div>
                </>
              ) : (
                <div className="empty-state">
                  <span>Vista de inspección</span>
                  <p>Selecciona una imagen y ejecuta el análisis.</p>
                </div>
              )}
            </div>
          </section>
        ) : (
          <section id="monitoring" className="panel monitoring-panel">
            <div className="monitoring-controls">
              <label>
                Ventana deslizante
                <div className="range-row">
                  <input type="range" min="10" max="200" step="10" value={windowSize} onChange={(event) => setWindowSize(Number(event.target.value))} />
                  <span>{windowSize}</span>
                </div>
              </label>
              <LiquidButton variant="accent" size="default" fillColor="#2563eb" textColor="#60a5fa" activeTextColor="#ffffff" borderColor="#60a5fa" onClick={loadDrift}>
                Actualizar monitoreo
              </LiquidButton>
            </div>

            {drift && (
              <>
                <div className={`drift-status drift-${drift.drift.drift_status}`}>
                  <strong>{DRIFT_LABELS[drift.drift.drift_status]}</strong>
                  <span>Valor p de Kolmogorov-Smirnov: {drift.drift.p_value?.toFixed(6) ?? "N/D"}</span>
                </div>
                <div className="stats-grid">
                  <StatsCard label="Peticiones" value={drift.operational.total_requests} />
                  <StatsCard label="Éxito" value={drift.operational.success_rate_pct} suffix="%" decimals={2} />
                  <StatsCard label="Aprobada" value={drift.ml.approved_pct} suffix="%" decimals={2} />
                  <StatsCard label="Revisión humana" value={drift.ml.human_review_pct} suffix="%" decimals={2} />
                  <StatsCard label="Rechazada" value={drift.ml.rejected_pct} suffix="%" decimals={2} />
                </div>
                <article className="chart-card">
                  <h3>Evolución del puntaje de anomalía</h3>
                  <canvas ref={chartRef} width="900" height="280" />
                </article>
              </>
            )}
          </section>
        )}

        {section === "inspection" && metrics && (
          <section className="stats-section">
            <h2>Métricas en vivo</h2>
            <div className="stats-grid">
              <StatsCard label="Inspecciones" value={metrics.total_inspections} />
              <StatsCard label="Aprobadas" value={metrics.approved_pct} suffix="%" decimals={2} />
              <StatsCard label="Revisión humana" value={metrics.human_review_pct} suffix="%" decimals={2} />
              <StatsCard label="Rechazadas" value={metrics.rejected_pct} suffix="%" decimals={2} />
              <StatsCard
                label="Latencia p50 / p95 / p99"
                value={metrics.p50_latency_ms}
                suffix={` / ${metrics.p95_latency_ms.toFixed(1)} / ${metrics.p99_latency_ms.toFixed(1)} ms`}
                decimals={1}
              />
            </div>
          </section>
        )}
      </main>
    </div>
  );
}

function StatsCard({
  label,
  value,
  suffix = "",
  decimals = 0,
}: {
  label: string;
  value: number;
  suffix?: string;
  decimals?: number;
}) {
  return (
    <article className="stats-card">
      <span>{label}</span>
      <StatsCounter value={value} suffix={suffix} decimals={decimals} duration={1.5} />
    </article>
  );
}
