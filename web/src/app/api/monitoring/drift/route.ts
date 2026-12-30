import { NextRequest, NextResponse } from "next/server";

const API_URL = (process.env.INSPECTOR_API_URL ?? "http://127.0.0.1:8000").replace(/\/+$/, "");
const ALLOWED_CATEGORIES = new Set(["bottle", "cable", "metal_nut"]);

export async function GET(request: NextRequest) {
  const category = (request.nextUrl.searchParams.get("category") ?? "bottle").trim().toLowerCase();
  const rawWindow = Number.parseInt(request.nextUrl.searchParams.get("window_size") ?? "30", 10);
  if (!ALLOWED_CATEGORIES.has(category)) {
    return NextResponse.json({ detail: "Categoría inválida." }, { status: 400 });
  }
  if (!Number.isFinite(rawWindow) || rawWindow < 1 || rawWindow > 1000) {
    return NextResponse.json({ detail: "window_size inválido." }, { status: 400 });
  }

  const params = new URLSearchParams({
    category,
    window_size: String(rawWindow),
  });
  try {
    const response = await fetch(`${API_URL}/monitoring/drift?${params.toString()}`, {
      cache: "no-store",
      signal: AbortSignal.timeout(15_000),
    });
    const body = await response.text();
    return new NextResponse(body, {
      status: response.status,
      headers: { "content-type": response.headers.get("content-type") ?? "application/json" },
    });
  } catch {
    return NextResponse.json(
      { detail: "Monitoreo de deriva no disponible temporalmente." },
      { status: 502 },
    );
  }
}
