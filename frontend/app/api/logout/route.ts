import { NextResponse } from "next/server";
import { clearSession } from "@/lib/session-cookie";

export async function POST() {
  const res = NextResponse.json({ user: null });
  clearSession(res);
  return res;
}
