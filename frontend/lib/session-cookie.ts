import { NextRequest, NextResponse } from "next/server";

export const BACKEND_URL = (process.env.BACKEND_URL || "http://127.0.0.1:8000").replace(/\/$/, "");

/** Holds the login token. Scripts in the page cannot read it (httpOnly), and other sites cannot send it (strict). */
export const SESSION_COOKIE = "support_session";

export function setSession(req: NextRequest, res: NextResponse, token: string, maxAge: number): void {
  res.cookies.set(SESSION_COOKIE, token, {
    httpOnly: true,
    sameSite: "strict",
    secure: req.nextUrl.protocol === "https:",
    path: "/",
    maxAge,
  });
}

export function clearSession(res: NextResponse): void {
  res.cookies.delete(SESSION_COOKIE);
}

/** The Authorization header for the backend, or nothing when nobody is signed in. */
export function authHeader(req: NextRequest): Record<string, string> {
  const token = req.cookies.get(SESSION_COOKIE)?.value;
  return token ? { Authorization: `Bearer ${token}` } : {};
}

/** The address of the visitor, so the backend can limit each guest. Next.js fills this header in. */
export function visitorHeader(req: NextRequest): Record<string, string> {
  const address = req.headers.get("x-forwarded-for");
  return address ? { "X-Forwarded-For": address } : {};
}
