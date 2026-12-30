import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, render, screen } from "@testing-library/react";
import OpsPage from "../app/ops/page";
import type { Ops } from "../lib/types";

const OPS: Ops = {
  now: { ready: true, llm: "open", active: 2, router: "router-x@abc", index: "def" },
  requests: 200,
  from: "2027-01-04T10:00:00Z",
  to: "2027-01-04T12:00:00Z",
  p50_ms: 1800,
  p95_ms: 6300,
  status: { success: 180, error: 20 },
  degraded: 7,
  routes: [{ route: "rag", requests: 150, p50_ms: 2000, p95_ms: 7000 }],
  newest: [
    { id: "r1", ts: "2027-01-04T12:00:00Z", status: "error", error: "timeout", route: "rag", confidence: 0.9, basis: "single", language: "ar", chars: 40, ms: 45000, steps: { rag: 44900 }, degraded: false, router: "router-x@abc" },
  ],
  drift: {
    checked_at: "2027-01-04T11:00:00Z",
    n: 300,
    n_reference: 500,
    limit: 0.25,
    scores: { message_length: 4.93, confidence: 0.02 },
    changed: ["message_length"],
    alert: true,
    now: { refused: 0.51 },
    before: { refused: 0.1 },
  },
};

const answer = (status: number, data: unknown) => vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(data), { status })));

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("Ops page", () => {
  it("shows the numbers, the alert and the newest requests", async () => {
    answer(200, OPS);
    render(<OpsPage />);
    await screen.findByText("10.0%");
    const page = document.body.textContent ?? "";
    for (const text of ["6.3 s", "not in use", "7 short answers", "over 5%", "router-x@abc", "Alert: Length", "4.93", "51.0%, before 10.0%", "error (timeout)", "45.0 s"]) {
      expect(page).toContain(text);
    }
  });

  it("works before the first drift check and without requests", async () => {
    answer(200, { ...OPS, drift: null, requests: 0, routes: [], newest: [], status: {}, p50_ms: null, p95_ms: null });
    render(<OpsPage />);
    await screen.findByText(/Not checked yet/);
    expect(document.body.textContent).not.toContain("NaN");
  });

  it("is for support agents", async () => {
    answer(403, { code: "unauthorized" });
    render(<OpsPage />);
    expect((await screen.findByRole("alert")).textContent).toContain("sign in as a support agent");
  });
});
