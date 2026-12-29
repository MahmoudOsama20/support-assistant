import { NextRequest, NextResponse } from "next/server";
import { BACKEND_URL, authHeader, clearSession } from "@/lib/session-cookie";

export async function GET(req: NextRequest) {
  const headers = authHeader(req);
  if (!headers.Authorization) return NextResponse.json({ user: null });
  try {
    const backendRes = await fetch(`${BACKEND_URL}/me`, { headers, signal: AbortSignal.timeout(5000), cache: "no-store" });
    if (backendRes.ok) return NextResponse.json({ user: (await backendRes.json()).user });
    const res = NextResponse.json({ user: null });
    if (backendRes.status === 401) clearSession(res);
    return res;
  } catch {
    return NextResponse.json({ user: null }, { status: 503 });
  }
}
