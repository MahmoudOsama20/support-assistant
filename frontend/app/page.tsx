"use client";

import Link from "next/link";
import { useCallback, useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { Account } from "@/components/account";
import { AnswerCard } from "@/components/answer-card";
import { SourcePanel } from "@/components/source-panel";
import { useText } from "@/lib/text";
import type { Citation } from "@/lib/types";
import { useAccount } from "@/lib/use-account";
import { useChat } from "@/lib/use-chat";

export default function ChatPage() {
  const { t, toggle } = useText();
  const account = useAccount(() => startAgain());
  const { turns, ask, clear, waiting } = useChat(account.expired);
  const [source, setSource] = useState<Citation | null>(null);
  const closeSource = useCallback(() => setSource(null), []);
  const end = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (turns.length) end.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [turns]);

  function startAgain() {
    clear();
    setSource(null);
  }

  function send(form: HTMLFormElement) {
    const question = String(new FormData(form).get("question")).trim();
    if (!question || waiting) return;
    form.reset();
    ask(question);
  }

  function onKey(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key !== "Enter" || event.shiftKey || event.nativeEvent.isComposing) return;
    event.preventDefault();
    send(event.currentTarget.form!);
  }

  return (
    <div className="flex h-dvh flex-col">
      <header className="flex flex-wrap items-center gap-x-3 gap-y-2 border-b sm:gap-x-5 border-slate-200 px-4 py-3 text-sm dark:border-slate-800">
        <h1 className="me-auto text-base font-semibold">{t.title}</h1>
        {turns.length > 0 && (
          <button onClick={startAgain} className="hover:underline">
            {t.newChat}
          </button>
        )}
        {account.user?.role === "agent" && (
          <Link href="/ops" className="hover:underline">
            Operations
          </Link>
        )}
        <button onClick={toggle} className="hover:underline">
          {t.other}
        </button>
        <Account user={account.user} onSignIn={account.signIn} onSignOut={account.signOut} />
      </header>

      <div className="flex min-h-0 flex-1">
        <main className="flex min-w-0 flex-1 flex-col">
          <div className="flex-1 overflow-y-auto px-4 py-6">
            <div className="mx-auto max-w-3xl space-y-5" aria-live="polite">
              {turns.length === 0 && (
                <section className="py-10">
                  <h2 className="text-2xl font-semibold">{t.hello}</h2>
                  <p className="mt-2 text-slate-600 dark:text-slate-300">{t.intro}</p>
                  <ul className="mt-6 grid gap-2 sm:grid-cols-2">
                    {t.examples.map((question) => (
                      <li key={question}>
                        <button
                          dir="auto"
                          onClick={() => ask(question)}
                          className="w-full rounded-xl border border-slate-200 bg-white px-4 py-3 text-start hover:border-emerald-600 dark:border-slate-800 dark:bg-slate-900"
                        >
                          {question}
                        </button>
                      </li>
                    ))}
                  </ul>
                </section>
              )}
              {turns.map(({ id, question, answer }) => (
                <div key={id} className="space-y-3">
                  <div className="ms-auto w-fit max-w-[85%] rounded-2xl rounded-ee-sm bg-emerald-700 px-4 py-2 whitespace-pre-line text-white">
                    <p dir="auto">{question}</p>
                  </div>
                  {answer ? (
                    <AnswerCard answer={answer} onSource={setSource} onAgain={() => !waiting && ask(question)} />
                  ) : (
                    <p className="animate-pulse text-sm text-slate-500 dark:text-slate-400">{t.thinking}</p>
                  )}
                </div>
              ))}
              <div ref={end} />
            </div>
          </div>

          <form
            onSubmit={(event: FormEvent<HTMLFormElement>) => {
              event.preventDefault();
              send(event.currentTarget);
            }}
            className="mx-auto flex w-full max-w-[50rem] gap-2 px-4 pb-4"
          >
            <textarea
              name="question"
              rows={2}
              maxLength={2000}
              dir="auto"
              autoFocus
              aria-label={t.placeholder}
              placeholder={t.placeholder}
              onKeyDown={onKey}
              className="flex-1 resize-none rounded-xl border border-slate-300 bg-white px-4 py-2.5 dark:border-slate-700 dark:bg-slate-900"
            />
            <button disabled={waiting} className="rounded-xl bg-emerald-700 px-5 py-3 font-medium text-white hover:bg-emerald-800 disabled:opacity-50">
              {t.send}
            </button>
          </form>
        </main>
        {source && <SourcePanel source={source} onClose={closeSource} />}
      </div>
    </div>
  );
}
