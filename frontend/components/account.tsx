"use client";

import { useState, type FormEvent } from "react";
import { useText } from "@/lib/text";
import type { User } from "@/lib/types";
import type { LoginProblem } from "@/lib/use-account";

interface Props {
  user: User | null;
  onSignIn: (name: string, password: string) => Promise<LoginProblem | null>;
  onSignOut: () => void;
}

const FIELD = "mt-1 block w-full rounded-lg border border-slate-300 bg-transparent px-3 py-2 dark:border-slate-600";

export function Account({ user, onSignIn, onSignOut }: Props) {
  const { t } = useText();
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<LoginProblem | null>(null);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    setBusy(true);
    const result = await onSignIn(String(form.get("name")), String(form.get("password")));
    setBusy(false);
    setProblem(result);
    if (!result) setOpen(false);
  }

  if (user) {
    return (
      <>
        <span className="font-medium">{user.name}</span>
        <button onClick={onSignOut} className="hover:underline">
          {t.signOut}
        </button>
      </>
    );
  }
  return (
    <div className="relative">
      <button onClick={() => setOpen(!open)} aria-expanded={open} className="rounded-lg bg-emerald-700 px-3 py-1.5 font-medium text-white hover:bg-emerald-800">
        {t.signIn}
      </button>
      {open && (
        <form
          onSubmit={submit}
          className="absolute end-0 z-20 mt-2 w-64 space-y-3 rounded-xl border border-slate-200 bg-white p-4 shadow-xl dark:border-slate-700 dark:bg-slate-900"
        >
          <label className="block">
            {t.name}
            <input name="name" autoComplete="username" required maxLength={64} autoFocus dir="ltr" className={FIELD} />
          </label>
          <label className="block">
            {t.password}
            <input name="password" type="password" autoComplete="current-password" required maxLength={128} dir="ltr" className={FIELD} />
          </label>
          {problem && (
            <p role="alert" className="text-rose-700 dark:text-rose-400">
              {t.loginProblems[problem]}
            </p>
          )}
          <button disabled={busy} className="w-full rounded-lg bg-emerald-700 py-2 font-medium text-white hover:bg-emerald-800 disabled:opacity-50">
            {t.signIn}
          </button>
        </form>
      )}
    </div>
  );
}
