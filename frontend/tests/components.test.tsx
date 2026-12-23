import { describe, it, expect } from "vitest";
import React from "react";
import { render, screen } from "@testing-library/react";
import { formatAsCsv } from "../components/results/csv-export";
import { SourceCard } from "../components/evidence/source-card";
import { SqlTable } from "../components/results/sql-table";
import { LanguageProvider } from "../lib/i18n/context";
import { AssistantMessage } from "../components/chat/assistant-message";
import { ChatResponse } from "../lib/api/types";

const base = {
  request_id: "req_12345678",
  language: "en" as const,
  intent: null,
  intent_confidence: null,
  route: "rag+sql",
  route_confidence: 0.9,
  metadata: { flags: {}, timings_ms: {}, degraded: false },
};

function renderResponse(response: ChatResponse) {
  render(
    <LanguageProvider>
      <AssistantMessage
        message={{ id: "1", role: "assistant", content: "", timestamp: "2026-08-15T10:00:00Z", status: "success", response }}
      />
    </LanguageProvider>
  );
}

describe("UI Components & Helpers", () => {
  it("renders a combined answer with its order rows and its sources", () => {
    renderResponse({
      ...base,
      type: "combined_answer",
      status: "success",
      tool: "rag+sql",
      answer: "You can return it within 14 days.",
      citations: [{ doc_id: "kb_009", chunk_id: "kb_009#1", title: "Returns Policy", snippet: "within 14 days" }],
      sql: "SELECT status FROM orders",
      columns: ["status"],
      rows: [["delivered"]],
      row_count: 1,
      truncated: false,
    });
    expect(screen.getByText("You can return it within 14 days.")).toBeDefined();
    expect(screen.getByText("delivered")).toBeDefined();
    expect(screen.getByText(/Returns Policy/)).toBeDefined();
  });

  it("renders a hand-off message", () => {
    renderResponse({ ...base, type: "handoff", status: "handoff", message: "Please contact support in the app chat." });
    expect(screen.getByText("Please contact support in the app chat.")).toBeDefined();
  });

  it("formats CSV correctly with comma escaping and null values", () => {
    const columns = ["id", "name", "notes"];
    const rows = [
      [1, "Mona, Adel", "Active account"],
      [2, 'Omar "Fast" Fathy', null],
    ];

    const csv = formatAsCsv(columns, rows);
    const lines = csv.split("\n");

    expect(lines[0]).toBe("id,name,notes");
    expect(lines[1]).toBe('1,"Mona, Adel",Active account');
    expect(lines[2]).toBe('2,"Omar ""Fast"" Fathy",');
  });

  it("renders SourceCard with doc_id, title, and snippet", () => {
    const citation = {
      doc_id: "kb_001",
      chunk_id: "kb_001#c1",
      title: "Account Opening and Identity Verification",
      heading: "Verification levels",
      status: "active",
      snippet: "Nile Wallet has three account tiers: Basic, Plus, and Premium.",
    };

    render(
      <LanguageProvider>
        <SourceCard citation={citation} index={0} />
      </LanguageProvider>
    );

    expect(screen.getByText("Account Opening and Identity Verification")).toBeDefined();
    expect(screen.getByText("Verification levels")).toBeDefined();
    expect(screen.getByText("kb_001")).toBeDefined();
    expect(screen.getByText(/Nile Wallet has three account tiers/)).toBeDefined();
  });

  it("renders SqlTable with headers, rows, and count", () => {
    const columns = ["customer_id", "full_name", "tier", "balance"];
    const rows = [
      [1, "Mona Adel", "Premium", 84250.5],
      [2, "Omar Fathy", "Basic", 2300.0],
    ];

    render(
      <LanguageProvider>
        <SqlTable columns={columns} rows={rows} rowCount={2} />
      </LanguageProvider>
    );

    expect(screen.getByText("customer_id")).toBeDefined();
    expect(screen.getByText("Mona Adel")).toBeDefined();
    expect(screen.getByText("Omar Fathy")).toBeDefined();
    expect(screen.getByText(/84250.5/)).toBeDefined();
  });
});
