"use client";

import { useText } from "@/lib/text";
import type { Cell } from "@/lib/types";

/** The rows that the SQL query found, as they are in the database. */
export function RowsTable({ columns, rows, truncated }: { columns: string[]; rows: Cell[][]; truncated?: boolean }) {
  const { t } = useText();
  if (rows.length === 0) return <p className="mt-3 text-sm text-slate-500 dark:text-slate-400">{t.noRows}</p>;
  const side = columns.map((_, i) => (rows.every((row) => row[i] === null || typeof row[i] === "number") ? "text-right tabular-nums" : "text-left"));
  return (
    <figure className="mt-3">
      <div dir="ltr" className="max-h-80 overflow-auto rounded-lg border border-slate-200 dark:border-slate-700">
        <table className="w-full text-sm">
          <thead className="sticky top-0 bg-slate-100 dark:bg-slate-800">
            <tr>
              {columns.map((name, i) => (
                <th key={i} scope="col" className={`px-3 py-2 font-medium whitespace-nowrap ${side[i]}`}>
                  {name}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
            {rows.map((row, n) => (
              <tr key={n}>
                {row.map((cell, i) => (
                  <td key={i} className={`px-3 py-1.5 whitespace-nowrap ${side[i]}`}>
                    {cell === null ? "–" : String(cell)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <figcaption className="mt-1 text-xs text-slate-500 dark:text-slate-400">
        {t.table}. {truncated && t.firstRows}
      </figcaption>
    </figure>
  );
}
