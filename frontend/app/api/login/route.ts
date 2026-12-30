import { NextRequest, NextResponse } from "next/server";
import { BACKEND_URL, setSession, visitorHeader } from "@/lib/session-cookie";

export async function POST(req: NextRequest) {
  try {
    const { name, password } = await req.json();
    const backendRes = await fetch(`${BACKEND_URL}/login`, {
      method: "POST",
      headers: { "Content-Type": "application/json; charset=utf-8", ...visitorHeader(req) },
      body: JSON.stringify({ name, password }),
      signal: AbortSignal.timeout(10000),
      cache: "no-store",
    });
    const data = await backendRes.json();
    if (!backendRes.ok) {
      const code = typeof data?.code === "string" ? data.code : "wrong_login";
      return NextResponse.json({ code }, { status: backendRes.status });
    }
    // The token goes into the cookie only. The page gets the name and the role.
    const res = NextResponse.json({ user: data.user });
    setSession(req, res, data.token, data.expires_in);
    return res;
  } catch {
    return NextResponse.json({ code: "backend_unavailable" }, { status: 503 });
  }
}
