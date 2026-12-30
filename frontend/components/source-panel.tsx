"use client";

import { useEffect } from "react";
import { useText } from "@/lib/text";
import type { Citation } from "@/lib/types";

/** Cuts the passage at the quotes of the answer. A quote that is not in it word for word is left unmarked. */
export function cutAtQuotes(passage: string, quotes: string[]): { text: string; quoted: boolean }[] {
  const found = quotes
    .flatMap((quote) => quote.split(/\.{3}|…/).map((part) => part.trim())) // "..." stands for words that were left out
    .filter((part) => part && passage.includes(part))
    .map((part) => ({ start: passage.indexOf(part), end: passage.indexOf(part) + part.length }))
    .sort((a, b) => a.start - b.start || b.end - a.end);
  const parts = [];
  let at = 0;
  for (const { start, end } of found) {
    if (start < at) continue; // two quotes share words
    parts.push({ text: passage.slice(at, start), quoted: false }, { text: passage.slice(start, end), quoted: true });
    at = end;
  }
  parts.push({ text: passage.slice(at), quoted: false });
  return parts.filter((part) => part.text);
}

export function SourcePanel({ source, onClose }: { source: Citation; onClose: () => void }) {
  const { t } = useText();

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => event.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <aside
      aria-label={source.title}
      className="fixed inset-x-0 bottom-0 z-10 max-h-[70dvh] overflow-y-auto border-t border-slate-200 bg-white p-5 shadow-xl lg:static lg:max-h-none lg:w-96 lg:shrink-0 lg:border-s lg:border-t-0 lg:shadow-none dark:border-slate-800 dark:bg-slate-900"
    >
      <div className="flex items-start justify-between gap-3">
        <h2 dir="auto" className="font-semibold">
          {source.title}
        </h2>
        <button onClick={onClose} className="rounded px-2 text-sm text-slate-500 hover:text-slate-900 dark:hover:text-white">
          {t.close}
        </button>
      </div>
      <p dir="auto" className="text-sm text-slate-500 dark:text-slate-400">
        {source.heading} · <span dir="ltr">{source.doc_id}</span>
        {source.status && source.status !== "active" && ` · ${t.old}`}
      </p>
      <p dir="auto" className="mt-4 text-sm leading-relaxed whitespace-pre-line">
        {cutAtQuotes(source.passage || source.snippet || "", source.quotes).map((part, n) =>
          part.quoted ? (
            <mark key={n} className="rounded bg-emerald-200/70 px-0.5 text-inherit dark:bg-emerald-800/70">
              {part.text}
            </mark>
          ) : (
            part.text
          )
        )}
      </p>
      {source.quotes.length > 0 && <p className="mt-4 text-xs text-slate-500 dark:text-slate-400">{t.marked}</p>}
    </aside>
  );
}
