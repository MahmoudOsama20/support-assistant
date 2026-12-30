import { NextRequest, NextResponse } from "next/server";
import { BACKEND_URL, authHeader } from "@/lib/session-cookie";

/** The backend decides who may see this: support agents only. */
export async function GET(req: NextRequest) {
  try {
    const backend = await fetch(`${BACKEND_URL}/ops`, { headers: authHeader(req), signal: AbortSignal.timeout(10_000), cache: "no-store" });
    return NextResponse.json(await backend.json(), { status: backend.status });
  } catch {
    return NextResponse.json({ code: "unreachable" }, { status: 503 });
  }
}
