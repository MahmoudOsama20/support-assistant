"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { AnswerCard } from "@/components/answer-card";
import { SourcePanel } from "@/components/source-panel";
import { useText } from "@/lib/text";
import type { Answer, Citation } from "@/lib/types";

const REPO = "https://github.com/MahmoudOsama20/support-assistant";

const WORDS = {
  en: {
    notice: "Recorded demo.",
    what: "The real assistant gave these answers on {date}, and nobody changed them. The questions were chosen for this page. In the last full test, with an earlier version, 86% of 162 answers were right.",
    code: "Code, measurements, and how to run it live",
    pick: "Pick a question",
    who: { guest: "Guest, not signed in", mona: "Mona, customer", karim: "Karim, another customer", agent: "Support agent" },
    data: "The shop does not exist. Its orders are real, anonymous orders of Olist (CC BY-NC-SA 4.0), changed to places and prices in Egypt.",
  },
  ar: {
    notice: "عرض مسجّل.",
    what: "المساعد الحقيقي أعطى هذه الإجابات بتاريخ {date}، ولم يغيّرها أحد. الأسئلة مختارة لهذه الصفحة. وفي آخر اختبار كامل، على نسخة سابقة، كانت 86% من الإجابات على 162 سؤالاً صحيحة.",
    code: "الكود والقياسات وطريقة التشغيل",
    pick: "اختر سؤالاً",
    who: { guest: "زائر بدون تسجيل دخول", mona: "منى، عميلة", karim: "كريم، عميل آخر", agent: "موظف دعم" },
    data: "المتجر غير حقيقي. الطلبات من بيانات Olist الحقيقية بدون أسماء (CC BY-NC-SA 4.0)، بعد تغيير الأماكن والأسعار إلى مصر.",
  },
};

type Who = keyof typeof WORDS.en.who;

export interface Recording {
  recorded: string;
  router: string;
  conversations: { who: Who; turns: { question: string; answer: Answer }[] }[];
}

/** The chat page with recorded conversations. It uses the parts of the real page and needs no server. */
export function RecordedChat({ recording }: { recording: Recording }) {
  const { t, toggle } = useText();
  const words = t.other === "English" ? WORDS.ar : WORDS.en;
  const [picked, setPicked] = useState(0);
  const [source, setSource] = useState<Citation | null>(null);
  const closeSource = useCallback(() => setSource(null), []);
  const chat = useRef<HTMLElement>(null);
  const first = useRef(true);
  const { who, turns } = recording.conversations[picked];
  const groups = (Object.keys(words.who) as Who[]).map((name) => ({
    name,
    items: recording.conversations.map((c, n) => ({ n, question: c.turns[0].question, who: c.who })).filter((c) => c.who === name),
  }));

  useEffect(() => {
    if (!first.current) chat.current?.scrollIntoView({ behavior: "smooth", block: "start" }); // on a phone the chat is below the list
    first.current = false;
  }, [picked]);

  function pick(n: number) {
    setPicked(n);
    setSource(null);
  }

  return (
    <div className="flex min-h-dvh flex-col lg:h-dvh">
      <header className="flex items-center gap-5 border-b border-slate-200 px-4 py-3 text-sm dark:border-slate-800">
        <h1 className="me-auto text-base font-semibold">{t.title}</h1>
        <button onClick={toggle} className="hover:underline">
          {t.other}
        </button>
      </header>
      <p className="border-b border-amber-300 bg-amber-50 px-4 py-2 text-sm text-amber-950 dark:border-amber-900 dark:bg-amber-950 dark:text-amber-100">
        <strong>{words.notice}</strong> {words.what.replace("{date}", recording.recorded)}{" "}
        <a href={REPO} className="font-medium underline">
          {words.code}
        </a>
      </p>

      <div className="flex min-h-0 flex-1 flex-col lg:flex-row">
        <nav aria-label={words.pick} className="shrink-0 space-y-4 overflow-y-auto border-slate-200 p-4 max-lg:border-b lg:w-80 lg:border-e dark:border-slate-800">
          <h2 className="font-semibold">{words.pick}</h2>
          {groups.map(({ name, items }) => (
            <section key={name}>
              <h3 className="mb-1.5 text-xs font-semibold text-slate-500 dark:text-slate-400">{words.who[name]}</h3>
              <ul className="space-y-1">
                {items.map(({ n, question }) => (
                  <li key={n}>
                    <button
                      dir="auto"
                      onClick={() => pick(n)}
                      aria-current={n === picked}
                      className="w-full rounded-lg px-3 py-1.5 text-start text-sm hover:bg-slate-200/60 aria-[current=true]:bg-emerald-100 aria-[current=true]:font-medium dark:hover:bg-slate-800 dark:aria-[current=true]:bg-emerald-950"
                    >
                      <span className="line-clamp-2">{question}</span>
                    </button>
                  </li>
                ))}
              </ul>
            </section>
          ))}
          <p className="text-xs text-slate-500 dark:text-slate-400">{words.data}</p>
        </nav>

        <main ref={chat} className="min-w-0 flex-1 scroll-mt-4 overflow-y-auto px-4 py-6">
          <div className="mx-auto max-w-3xl space-y-5" aria-live="polite">
            <p className="text-sm text-slate-500 dark:text-slate-400">{words.who[who]}</p>
            {turns.map(({ question, answer }, n) => (
              <div key={`${picked}-${n}`} className="space-y-3">
                {/* The place comes from the page, the direction of the letters from the text. */}
                <div className="ms-auto w-fit max-w-[85%] rounded-2xl rounded-ee-sm bg-emerald-700 px-4 py-2 whitespace-pre-line text-white">
                  <p dir="auto">{question}</p>
                </div>
                <AnswerCard answer={answer} onSource={setSource} onAgain={() => {}} />
              </div>
            ))}
          </div>
        </main>
        {source && <SourcePanel source={source} onClose={closeSource} />}
      </div>
    </div>
  );
}
