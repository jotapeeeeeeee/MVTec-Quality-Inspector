import { NextResponse } from "next/server";

const API_URL = (process.env.INSPECTOR_API_URL ?? "http://127.0.0.1:8000").replace(/\/+$/, "");

export async function GET() {
  try {
    const response = await fetch(`${API_URL}/metrics`, {
      cache: "no-store",
      signal: AbortSignal.timeout(10_000),
    });
    const body = await response.text();
    return new NextResponse(body, {
      status: response.status,
      headers: { "content-type": response.headers.get("content-type") ?? "application/json" },
    });
  } catch {
    return NextResponse.json(
      { detail: "Métricas no disponibles temporalmente." },
      { status: 502 },
    );
  }
}
