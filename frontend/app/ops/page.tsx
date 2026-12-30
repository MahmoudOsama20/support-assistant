"use client";

import Link from "next/link";
import { useEffect, useState, type ReactNode } from "react";
import type { Ops, OpsRequest } from "@/lib/types";

const EVERY_MS = 15_000;
const LLM = { closed: "in use", half_open: "one test call", open: "not in use" };
const COLUMN = { message_length: "Length", confidence: "Confidence", route: "Decision", decided_by: "Basis of the decision", language: "Language" };
/** The parts of a request that take time, each with its own colour. Everything else is "other". */
const STEPS = [
  { name: "models", label: "router", color: "bg-[#257de0] dark:bg-[#338ced]" },
  { name: "rag", label: "search and policy answer", color: "bg-[#f47230] dark:bg-[#e76624]" },
  { name: "sql", label: "database answer", color: "bg-[#00b894] dark:bg-[#00a888]" },
];

const seconds = (ms: number | null) => (ms === null ? "–" : `${(ms / 1000).toFixed(1)} s`);
const percent = (part: number, all: number) => (all ? `${((100 * part) / all).toFixed(1)}%` : "–");
const when = (iso: string | null) =>
  iso ? new Date(iso).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }) : "–";

function Card({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
      <h2 className="mb-3 font-semibold">{title}</h2>
      {children}
    </section>
  );
}

function Tile({ label, value, note }: { label: string; value: string; note: string }) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
      <p className="text-sm text-slate-500 dark:text-slate-400">{label}</p>
      <p className="mt-1 text-2xl font-semibold">{value}</p>
      <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">{note}</p>
    </div>
  );
}

function Routes({ routes }: Pick<Ops, "routes">) {
  const most = Math.max(1, ...routes.map((r) => r.requests));
  return (
    <table className="w-full text-sm">
      <thead className="text-left text-xs text-slate-500 dark:text-slate-400">
        <tr>
          <th className="font-normal">Decision</th>
          <th className="font-normal">Requests</th>
          <th className="ps-4 text-right font-normal">half under</th>
          <th className="ps-4 text-right font-normal">95% under</th>
        </tr>
      </thead>
      <tbody>
        {routes.map((r) => (
          <tr key={r.route}>
            <td className="py-1.5 pe-3 whitespace-nowrap">{r.route}</td>
            <td className="w-1/2 py-1.5">
              <span className="flex items-center gap-2">
                <span className="h-3 rounded-e bg-[#257de0] dark:bg-[#338ced]" style={{ width: `${(80 * r.requests) / most}%` }} />
                <span className="tabular-nums">{r.requests}</span>
              </span>
            </td>
            <td className="text-right tabular-nums">{seconds(r.p50_ms)}</td>
            <td className="text-right tabular-nums">{seconds(r.p95_ms)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function Drift({ drift }: Pick<Ops, "drift">) {
  if (!drift) {
    return (
      <p className="text-sm">
        Not checked yet. <code>python -m mlops.drift check</code> compares the newest messages with older ones.
      </p>
    );
  }
  const names = COLUMN as Record<string, string>;
  return (
    <div className="space-y-3 text-sm">
      <p className="font-medium">
        {drift.alert ? (
          <>
            <span className="text-[#dc3c3d]">▲</span> Alert: {drift.changed.map((name) => names[name] ?? name).join(", ")}
          </>
        ) : (
          <>
            <span className="text-[#0aac23]">●</span> No change
          </>
        )}
      </p>
      <table className="w-full">
        <tbody>
          {Object.entries(drift.scores).map(([name, score]) => (
            <tr key={name}>
              <th scope="row" className="py-1.5 pe-3 text-left font-normal whitespace-nowrap">
                {names[name] ?? name}
              </th>
              <td className="w-3/5">
                <span className="relative block h-3 rounded-e bg-slate-100 dark:bg-slate-800">
                  <span className="absolute inset-y-0 left-0 rounded-e bg-[#257de0] dark:bg-[#338ced]" style={{ width: `${100 * Math.min(1, score)}%` }} />
                  <span className="absolute -inset-y-1 border-l-2 border-dashed border-slate-500" style={{ left: `${100 * drift.limit}%` }} />
                </span>
              </td>
              <td className="ps-3 text-right tabular-nums">{score.toFixed(2)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="text-xs text-slate-500 dark:text-slate-400">
        How far {drift.n} new messages are from {drift.n_reference} older ones. The dashed line is the limit for an alert, {drift.limit}. Refused:{" "}
        {percent(drift.now.refused, 1)}, before {percent(drift.before.refused, 1)}. Checked {when(drift.checked_at)}.
      </p>
    </div>
  );
}

function Request({ r, longest }: { r: OpsRequest; longest: number }) {
  const parts = STEPS.map((step) => ({ ...step, ms: r.steps[step.name] ?? 0 }));
  const other = Math.max(0, r.ms - parts.reduce((sum, part) => sum + part.ms, 0));
  return (
    <tr className="border-t border-slate-100 dark:border-slate-800">
      <td className="py-1.5 pe-3 whitespace-nowrap">{when(r.ts)}</td>
      <td className="pe-3 whitespace-nowrap">
        {r.status}
        {r.error && ` (${r.error})`}
      </td>
      <td className="pe-3 whitespace-nowrap">{r.route}</td>
      <td className="pe-3 text-right tabular-nums">{r.confidence === null ? "–" : percent(r.confidence, 1)}</td>
      <td className="pe-3 text-right tabular-nums">{r.chars}</td>
      <td className="w-2/5">
        <span className="flex items-center gap-2" title={Object.entries(r.steps).map(([step, ms]) => `${step} ${ms} ms`).join(", ")}>
          <span className="flex h-3 gap-0.5" style={{ width: `${Math.max(1, (75 * r.ms) / longest)}%` }}>
            {[...parts, { name: "other", color: "bg-slate-300 dark:bg-slate-600", ms: other }]
              .filter((part) => part.ms > 0)
              .map((part) => (
                <span key={part.name} className={part.color} style={{ flexGrow: part.ms }} />
              ))}
          </span>
          <span className="whitespace-nowrap tabular-nums">{seconds(r.ms)}</span>
        </span>
      </td>
    </tr>
  );
}

function Newest({ newest }: Pick<Ops, "newest">) {
  const longest = Math.max(1, ...newest.map((r) => r.ms));
  return (
    <div className="overflow-x-auto">
      <p className="mb-2 flex flex-wrap gap-4 text-xs text-slate-500 dark:text-slate-400">
        {[...STEPS, { name: "other", label: "other", color: "bg-slate-300 dark:bg-slate-600" }].map((step) => (
          <span key={step.name} className="flex items-center gap-1.5">
            <span className={`h-2.5 w-2.5 rounded-sm ${step.color}`} /> {step.label}
          </span>
        ))}
      </p>
      <table className="w-full text-sm">
        <thead className="text-left text-xs text-slate-500 dark:text-slate-400">
          <tr>
            <th className="font-normal">When</th>
            <th className="font-normal">Result</th>
            <th className="font-normal">Decision</th>
            <th className="pe-3 text-right font-normal">Confidence</th>
            <th className="pe-3 text-right font-normal">Length</th>
            <th className="font-normal">Time</th>
          </tr>
        </thead>
        <tbody>
          {newest.map((r) => (
            <Request key={r.id} r={r} longest={longest} />
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function OpsPage() {
  const [ops, setOps] = useState<Ops | null>(null);
  const [problem, setProblem] = useState<string | null>(null);

  useEffect(() => {
    async function load() {
      const res = await fetch("/api/ops").catch(() => null);
      if (res?.ok) setOps(await res.json());
      setProblem(res?.ok ? null : res?.status === 401 || res?.status === 403 ? "Please sign in as a support agent first." : "The service cannot be reached.");
    }
    load();
    const timer = setInterval(load, EVERY_MS);
    return () => clearInterval(timer);
  }, []);

  const errors = ops?.status.error ?? 0;
  return (
    <main dir="ltr" lang="en" className="mx-auto max-w-6xl space-y-5 px-4 py-6">
      <header className="flex flex-wrap items-baseline gap-x-5 gap-y-1">
        <h1 className="text-xl font-semibold">Operations</h1>
        <Link href="/" className="text-sm hover:underline">
          Back to the chat
        </Link>
        {ops && (
          <p className="text-xs text-slate-500 sm:ms-auto dark:text-slate-400">
            {ops.now.ready ? "Ready" : "Starting"}. Router {ops.now.router ?? "unknown"}, search index {ops.now.index ?? "unknown"}
          </p>
        )}
      </header>
      {problem && <p role="alert">{problem}</p>}
      {ops && !problem && (
        <>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <Tile label="Requests" value={ops.requests.toLocaleString("en")} note={`since ${when(ops.from)}, ${ops.now.active} at work now`} />
            <Tile label="Errors" value={percent(errors, ops.requests)} note={`${errors > ops.requests * 0.05 ? "▲ over 5%: " : ""}${errors} requests`} />
            <Tile label="95% are faster than" value={seconds(ops.p95_ms)} note={`half are faster than ${seconds(ops.p50_ms)}`} />
            <Tile label="First language model" value={ops.now.llm ? LLM[ops.now.llm] : "–"} note={`${ops.degraded} short answers without it`} />
          </div>
          <div className="grid gap-5 lg:grid-cols-2">
            <Card title="What the router decided">
              <Routes routes={ops.routes} />
            </Card>
            <Card title="Have the messages changed?">
              <Drift drift={ops.drift} />
            </Card>
          </div>
          <Card title="Newest requests">
            <Newest newest={ops.newest} />
          </Card>
        </>
      )}
    </main>
  );
}
