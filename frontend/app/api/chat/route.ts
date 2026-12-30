import { NextRequest, NextResponse } from "next/server";
import { BACKEND_URL, authHeader, visitorHeader } from "@/lib/session-cookie";

/** The page talks to this server, and this server to the backend. So no script in the page ever sees the login token. */
export async function POST(req: NextRequest) {
  try {
    const backend = await fetch(`${BACKEND_URL}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeader(req), ...visitorHeader(req) },
      body: await req.text(),
      signal: AbortSignal.timeout(70_000), // the backend gives up after 60 s
    });
    const canned = backend.headers.get("x-backend-mode") === "demo-stub";
    return NextResponse.json({ ...(await backend.json()), canned }, { status: backend.status });
  } catch (error) {
    const slow = (error as Error).name === "TimeoutError";
    return NextResponse.json({ type: "error", code: slow ? "timeout" : "unreachable", retryable: true }, { status: slow ? 504 : 503 });
  }
}
