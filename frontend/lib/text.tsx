"use client";

import { createContext, useContext, useEffect, useState, type ReactNode } from "react";

const en = {
  title: "Delta Cart support",
  other: "عربي",
  hello: "How can I help?",
  intro: "Ask about delivery, returns and payment, in English or Arabic. Sign in to ask about your own orders.",
  placeholder: "Write your question",
  send: "Send",
  thinking: "One moment…",
  newChat: "New chat",
  again: "Try again",
  details: "Details",
  sources: "Sources",
  marked: "The answer is based on the marked words.",
  old: "Old version",
  close: "Close",
  table: "From the database",
  canned: "Demo text, not a real answer",
  noRows: "No records found.",
  firstRows: "Only the first rows are shown.",
  short: "The language model is not available right now, so this answer is short.",
  labels: { clarification: "One question first", handoff: "For our team", refusal: "Not answered", error: "Something went wrong" },
  problems: { timeout: "This took too long.", unreachable: "The service cannot be reached.", too_long: "The question is too long." },
  signIn: "Sign in",
  signOut: "Sign out",
  name: "Name",
  password: "Password",
  loginProblems: {
    wrong_login: "The name or the password is wrong.",
    too_many_tries: "Too many tries. Please wait 5 minutes.",
    unreachable: "The service cannot be reached.",
  },
  examples: ["How many days do I have to return an item?", "Can I pay in installments?", "Where is my last order?", "Can I still return my last order?"],
};

type Words = typeof en;

const ar: Words = {
  title: "دعم دلتا كارت",
  other: "English",
  hello: "كيف أقدر أساعدك؟",
  intro: "اسأل عن التوصيل والإرجاع والدفع، بالعربي أو بالإنجليزي. وسجّل الدخول لتسأل عن طلباتك.",
  placeholder: "اكتب سؤالك",
  send: "إرسال",
  thinking: "لحظة واحدة…",
  newChat: "محادثة جديدة",
  again: "حاول مرة أخرى",
  details: "التفاصيل",
  sources: "المصادر",
  marked: "الإجابة مبنية على الكلام المظلل.",
  old: "نسخة قديمة",
  close: "إغلاق",
  table: "من قاعدة البيانات",
  canned: "نص تجريبي وليس إجابة حقيقية",
  noRows: "لا توجد سجلات.",
  firstRows: "تظهر الصفوف الأولى فقط.",
  short: "نموذج اللغة غير متاح الآن، لذلك الإجابة مختصرة.",
  labels: { clarification: "سؤال واحد أولاً", handoff: "لفريق الدعم", refusal: "بدون إجابة", error: "حدث خطأ" },
  problems: { timeout: "استغرق هذا وقتًا طويلاً.", unreachable: "الخدمة غير متاحة الآن.", too_long: "السؤال طويل جدًا." },
  signIn: "تسجيل الدخول",
  signOut: "تسجيل الخروج",
  name: "الاسم",
  password: "كلمة المرور",
  loginProblems: {
    wrong_login: "الاسم أو كلمة المرور غير صحيحة.",
    too_many_tries: "محاولات كثيرة. انتظر 5 دقائق.",
    unreachable: "الخدمة غير متاحة الآن.",
  },
  examples: ["لو الأوردر اتأخر ليا تعويض؟", "ينفع أقسط على كام شهر؟", "آخر أوردر بتاعي فين؟", "ينفع أرجع آخر أوردر؟"],
};

const WORDS = { en, ar };
type Language = keyof typeof WORDS;

const TextContext = createContext<{ t: Words; toggle: () => void }>({ t: en, toggle: () => {} });

/** The words of the page in the chosen language, and a function that changes it. */
export const useText = () => useContext(TextContext);

export function TextProvider({ children }: { children: ReactNode }) {
  const [language, setLanguage] = useState<Language>("en");

  useEffect(() => {
    if (localStorage.getItem("language") === "ar") setLanguage("ar");
  }, []);

  useEffect(() => {
    document.documentElement.lang = language;
    document.documentElement.dir = language === "ar" ? "rtl" : "ltr";
  }, [language]);

  function toggle() {
    const next = language === "en" ? "ar" : "en";
    localStorage.setItem("language", next);
    setLanguage(next);
  }

  return <TextContext value={{ t: WORDS[language], toggle }}>{children}</TextContext>;
}
