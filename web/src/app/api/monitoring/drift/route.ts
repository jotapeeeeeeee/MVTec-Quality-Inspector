import { NextRequest, NextResponse } from "next/server";

const API_URL = process.env.INSPECTOR_API_URL ?? "http://127.0.0.1:8000";

export async function GET(request: NextRequest) {
  const search = request.nextUrl.search;
  const response = await fetch(`${API_URL}/monitoring/drift${search}`, { cache: "no-store" });
  const body = await response.text();
  return new NextResponse(body, {
    status: response.status,
    headers: { "content-type": response.headers.get("content-type") ?? "application/json" },
  });
}
