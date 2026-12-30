import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { NextRequest } from "next/server";
import { POST } from "../app/api/chat/route";
import ChatPage from "../app/page";
import { cutAtQuotes } from "../components/source-panel";
import { TextProvider } from "../lib/text";
import type { Answer } from "../lib/types";

const META = { timings_ms: { models: 40.2, total: 900 }, degraded: false };
const POLICY: Answer = {
  type: "rag_answer",
  request_id: "req_1",
  route: "rag",
  route_confidence: 0.93,
  metadata: META,
  answer: "You have 14 days.",
  citations: [{ doc_id: "shop_004", chunk_id: "shop_004#1", title: "Returns", passage: "First line.\nYou have 14 days to return an item.", quotes: ["14 days to return"] }],
};
const ORDERS: Answer = {
  type: "sql_answer",
  request_id: "req_2",
  route: "sql",
  route_confidence: 0.99,
  metadata: META,
  answer: "Found 1 record.",
  sql: "SELECT order_id FROM orders",
  columns: ["order_id", "courier"],
  rows: [[150100, null]],
};

const reply = (status: number, data: unknown) => new Response(JSON.stringify(data), { status });
let answers: (Answer | Error)[];
let sent: { query: string; conversation_id: string }[];

beforeEach(() => {
  localStorage.clear();
  Element.prototype.scrollIntoView = vi.fn();
  sent = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init?: RequestInit) => {
      if (url !== "/api/chat") return reply(200, { user: null });
      sent.push(JSON.parse(String(init?.body)));
      const next = answers.shift()!;
      if (next instanceof Error) throw next;
      return reply(200, next);
    })
  );
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function open() {
  render(
    <TextProvider>
      <ChatPage />
    </TextProvider>
  );
}

function ask(question: string) {
  const box = screen.getByRole("textbox");
  fireEvent.change(box, { target: { value: question } });
  fireEvent.keyDown(box, { key: "Enter" });
}

describe("Chat", () => {
  it("shows the answer, and the passage with the quoted words", async () => {
    answers = [POLICY];
    open();
    ask("  How long can I return it? ");
    expect(screen.getByText("One moment…")).toBeTruthy();
    await screen.findByText("You have 14 days.");
    expect(sent[0].query).toBe("How long can I return it?");
    fireEvent.click(screen.getByRole("button", { name: "Returns" }));
    const panel = screen.getByRole("complementary", { name: "Returns" });
    expect(panel.querySelector("mark")?.textContent).toBe("14 days to return");
    expect(within(panel).getByText(/First line/)).toBeTruthy();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByRole("complementary")).toBeNull();
  });

  it("keeps one conversation until a new chat starts", async () => {
    answers = [POLICY, ORDERS, POLICY];
    open();
    ask("one");
    await screen.findByText("You have 14 days.");
    ask("two");
    await screen.findByText("Found 1 record.");
    expect(sent[0].conversation_id).toMatch(/^[0-9a-f]{24}$/);
    expect(sent[1].conversation_id).toBe(sent[0].conversation_id);
    fireEvent.click(screen.getByRole("button", { name: "New chat" }));
    expect(screen.queryByText("You have 14 days.")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Can I pay in installments?" }));
    await screen.findByText("You have 14 days.");
    expect(sent[2].conversation_id).not.toBe(sent[0].conversation_id);
  });

  it("shows rows of the database and the SQL", async () => {
    answers = [ORDERS];
    open();
    ask("where is order 150100");
    const table = await screen.findByRole("table");
    expect(within(table).getAllByRole("columnheader").map((cell) => cell.textContent)).toEqual(["order_id", "courier"]);
    expect(within(table).getAllByRole("cell").map((cell) => cell.textContent)).toEqual(["150100", "–"]);
    expect(screen.getByText("SELECT order_id FROM orders")).toBeTruthy();
  });

  it("asks the same question again after a problem", async () => {
    answers = [new Error("offline"), POLICY];
    open();
    ask("one");
    await screen.findByText("The service cannot be reached.");
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    await screen.findByText("You have 14 days.");
    expect(sent.map((s) => s.query)).toEqual(["one", "one"]);
  });

  it("does not send while an answer is on its way", async () => {
    answers = [POLICY, ORDERS];
    open();
    ask("one");
    ask("two");
    await screen.findByText("You have 14 days.");
    expect(sent.length).toBe(1);
  });

  it("speaks Arabic from right to left, also after a reload", async () => {
    open();
    fireEvent.click(screen.getByRole("button", { name: "عربي" }));
    expect(document.documentElement.dir).toBe("rtl");
    cleanup();
    open();
    await waitFor(() => expect(screen.getByRole("heading", { level: 1 }).textContent).toBe("دعم دلتا كارت"));
  });
});

describe("Quotes in a passage", () => {
  const texts = (passage: string, quotes: string[]) => cutAtQuotes(passage, quotes).map((part) => (part.quoted ? `[${part.text}]` : part.text)).join("");

  it("marks what is there, once, and leaves the rest", () => {
    expect(texts("a b c d", ["b c"])).toBe("a [b c] d");
    expect(texts("a b c d", ["a ... c", "c d"])).toBe("[a] b [c d]");
    expect(texts("a b c d", ["x y"])).toBe("a b c d");
  });
});

describe("The way to the backend", () => {
  const post = () => POST(new NextRequest("http://localhost:3000/api/chat", { method: "POST", body: '{"query":"hi"}' }));

  it("says what is wrong when there is no answer", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("fetch failed")));
    expect(await (await post()).json()).toEqual({ type: "error", code: "unreachable", retryable: true });
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new DOMException("late", "TimeoutError")));
    const slow = await post();
    expect([slow.status, (await slow.json()).code]).toEqual([504, "timeout"]);
  });
});
