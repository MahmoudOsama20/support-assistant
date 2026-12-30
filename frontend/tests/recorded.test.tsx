import { existsSync, readFileSync } from "node:fs";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { RecordedChat, type Recording } from "../components/recorded-chat";
import { TextProvider } from "../lib/text";

const answer = (text: string) => ({ type: "rag_answer" as const, request_id: "req_1", route: "rag", route_confidence: 0.9, answer: text });
const RECORDING: Recording = {
  recorded: "2026-12-30",
  router: "router-x@1",
  conversations: [
    { who: "guest", turns: [{ question: "one", answer: answer("answer one") }] },
    { who: "mona", turns: [{ question: "two", answer: answer("answer two") }, { question: "and then", answer: answer("answer three") }] },
  ],
};

const open = (recording: Recording) =>
  render(
    <TextProvider>
      <RecordedChat recording={recording} />
    </TextProvider>
  );

beforeEach(() => {
  localStorage.clear();
  Element.prototype.scrollIntoView = vi.fn();
});
afterEach(cleanup);

describe("Recorded demo", () => {
  it("says that it is recorded, and has no field for a question", () => {
    open(RECORDING);
    expect(screen.getByText("Recorded demo.")).toBeTruthy();
    expect(screen.getByText(/2026-12-30/)).toBeTruthy();
    expect(screen.queryByRole("textbox")).toBeNull();
  });

  it("shows the whole conversation of the question that was picked", () => {
    open(RECORDING);
    expect(screen.getByText("answer one")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "two" }));
    expect(screen.queryByText("answer one")).toBeNull();
    expect(screen.getByText("answer two")).toBeTruthy();
    expect(screen.getByText("answer three")).toBeTruthy();
    expect(within(screen.getByRole("main")).getByText("Mona, customer")).toBeTruthy();
  });

  it("speaks Arabic", () => {
    open(RECORDING);
    fireEvent.click(screen.getByRole("button", { name: "عربي" }));
    expect(screen.getByText("عرض مسجّل.")).toBeTruthy();
  });

  it("can show every recorded answer", () => {
    if (!existsSync("demo/answers.json")) return;
    const real: Recording = JSON.parse(readFileSync("demo/answers.json", "utf-8"));
    open(real);
    const buttons = within(screen.getByRole("navigation")).getAllByRole("button");
    expect(buttons.length).toBe(real.conversations.length);
    for (const [n, { turns }] of real.conversations.entries()) {
      expect(buttons[n].textContent).toBe(turns[0].question);
      fireEvent.click(buttons[n]);
      expect(within(screen.getByRole("main")).getAllByRole("article").length).toBe(turns.length);
    }
  });
});
