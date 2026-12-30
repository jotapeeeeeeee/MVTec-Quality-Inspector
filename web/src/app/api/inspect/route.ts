import { NextResponse } from "next/server";

const API_URL = (process.env.INSPECTOR_API_URL ?? "http://127.0.0.1:8000").replace(/\/+$/, "");

export async function POST(request: Request) {
  try {
    const form = await request.formData();
    const response = await fetch(`${API_URL}/inspect`, {
      method: "POST",
      body: form,
      signal: AbortSignal.timeout(60_000),
    });
    const body = await response.text();
    return new NextResponse(body, {
      status: response.status,
      headers: { "content-type": response.headers.get("content-type") ?? "application/json" },
    });
  } catch {
    return NextResponse.json(
      { detail: "Servicio de inspección no disponible temporalmente." },
      { status: 502 },
    );
  }
}
