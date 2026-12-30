"use client";

import { RowsTable } from "@/components/rows-table";
import { useText } from "@/lib/text";
import type { Answer, Citation } from "@/lib/types";

interface Props {
  answer: Answer;
  onSource: (source: Citation) => void;
  onAgain: () => void;
}

export function AnswerCard({ answer, onSource, onAgain }: Props) {
  const { t } = useText();
  const label = answer.type in t.labels ? t.labels[answer.type as keyof typeof t.labels] : null;
  const text = answer.answer ?? answer.message ?? t.problems[answer.code as keyof typeof t.problems];
  const { timings_ms: times = {}, degraded = false } = answer.metadata ?? {};

  return (
    <article className="max-w-full rounded-2xl rounded-ss-sm border border-slate-200 bg-white px-4 py-3 dark:border-slate-800 dark:bg-slate-900">
      {(label || answer.canned) && (
        <p className="mb-1 text-xs font-semibold text-slate-500 dark:text-slate-400">{[answer.canned && t.canned, label].filter(Boolean).join(" · ")}</p>
      )}
      <p dir="auto" className="leading-relaxed whitespace-pre-line">
        {text}
      </p>
      {degraded && answer.type !== "error" && <p className="mt-2 text-xs text-slate-500 dark:text-slate-400">{t.short}</p>}

      {answer.columns && answer.rows && <RowsTable columns={answer.columns} rows={answer.rows} truncated={answer.truncated} />}

      {answer.citations && answer.citations.length > 0 && (
        <div className="mt-3 flex flex-wrap items-center gap-2 text-xs">
          <span className="text-slate-500 dark:text-slate-400">{t.sources}</span>
          {answer.citations.map((source) => (
            <button
              key={source.chunk_id}
              onClick={() => onSource(source)}
              className="rounded-full border border-emerald-600/40 px-3 py-1 text-emerald-800 hover:bg-emerald-50 dark:text-emerald-300 dark:hover:bg-emerald-950"
            >
              {source.title}
            </button>
          ))}
        </div>
      )}

      {answer.retryable && (
        <button onClick={onAgain} className="mt-3 text-sm font-medium text-emerald-700 underline dark:text-emerald-400">
          {t.again}
        </button>
      )}

      {answer.request_id && (
        <details className="mt-3 text-xs text-slate-500 dark:text-slate-400">
          <summary className="cursor-pointer">{t.details}</summary>
          <dl dir="ltr" className="mt-2 grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-left font-mono">
            <dt>decision</dt>
            <dd>
              {answer.route} ({Math.round((answer.route_confidence ?? 0) * 100)}%)
            </dd>
            <dt>time</dt>
            <dd>{Object.entries(times).map(([step, ms]) => `${step} ${Math.round(ms)} ms`).join(", ")}</dd>
            {answer.sql && (
              <>
                <dt>SQL</dt>
                <dd className="break-words">{answer.sql}</dd>
              </>
            )}
            <dt>request</dt>
            <dd className="break-all">{answer.request_id}</dd>
          </dl>
        </details>
      )}
    </article>
  );
}
