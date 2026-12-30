"use client";

import { useRef, useState } from "react";
import type { Answer } from "@/lib/types";

export interface Turn {
  id: string;
  question: string;
  answer?: Answer; // not there yet: the backend is still working
}

/** Long and random, so nobody can guess the conversation of a guest. */
function newId(): string {
  return Array.from(crypto.getRandomValues(new Uint8Array(12)), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

/** One conversation. It lives in this page only, and the backend knows it under the same id for an hour. */
export function useChat(onLoginEnded: () => void) {
  const [turns, setTurns] = useState<Turn[]>([]);
  const conversation = useRef("");

  async function ask(question: string) {
    conversation.current ||= newId();
    const id = newId();
    setTurns((all) => [...all, { id, question }]);
    let answer: Answer;
    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: question, conversation_id: conversation.current }),
      });
      answer = { type: "error", ...(await res.json()) };
    } catch {
      answer = { type: "error", code: "unreachable", retryable: true };
    }
    if (answer.code === "unauthorized") onLoginEnded();
    setTurns((all) => all.map((turn) => (turn.id === id ? { ...turn, answer } : turn))); // after clear() there is no such turn
  }

  function clear() {
    conversation.current = "";
    setTurns([]);
  }

  return { turns, ask, clear, waiting: turns.some((turn) => !turn.answer) };
}
