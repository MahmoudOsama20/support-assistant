import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import React from "react";
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react";
import { NextRequest } from "next/server";
import { POST as login } from "../app/api/login/route";
import { POST as chat } from "../app/api/chat/route";
import { GET as me } from "../app/api/me/route";
import { AccountMenu } from "../components/account/account-menu";
import { useAccount } from "../hooks/use-account";
import { LanguageProvider } from "../lib/i18n/context";

const reply = (status: number, data: unknown) => new Response(JSON.stringify(data), { status });
const MONA = { name: "mona", role: "customer" as const };

describe("Login", () => {
  const originalFetch = global.fetch;

  beforeEach(() => localStorage.clear());

  afterEach(() => {
    cleanup();
    global.fetch = originalFetch;
  });

  it("puts the token in a cookie that scripts cannot read, and not in the answer", async () => {
    global.fetch = vi.fn().mockResolvedValue(reply(200, { token: "secret.token", expires_in: 3600, user: MONA }));
    const res = await login(
      new NextRequest("http://localhost:3000/api/login", { method: "POST", body: JSON.stringify({ name: "mona", password: "pw" }) })
    );
    expect(await res.json()).toEqual({ user: MONA });
    const cookie = res.headers.get("set-cookie") ?? "";
    expect(cookie).toContain("support_session=secret.token");
    expect(cookie).toMatch(/HttpOnly/i);
    expect(cookie).toMatch(/SameSite=strict/i);
  });

  it("sends the token of the cookie to the backend", async () => {
    const fetchMock = vi.fn().mockResolvedValue(reply(200, { type: "refusal" }));
    global.fetch = fetchMock;
    const request = (headers: Record<string, string>) =>
      new NextRequest("http://localhost:3000/api/chat", { method: "POST", body: JSON.stringify({ query: "hi there" }), headers });
    await chat(request({ cookie: "support_session=secret.token" }));
    await chat(request({}));
    expect(fetchMock.mock.calls[0][1].headers.Authorization).toBe("Bearer secret.token");
    expect(fetchMock.mock.calls[1][1].headers.Authorization).toBeUndefined();
  });

  it("removes the cookie when the login has ended", async () => {
    global.fetch = vi.fn().mockResolvedValue(reply(401, { code: "unauthorized" }));
    const res = await me(new NextRequest("http://localhost:3000/api/me", { headers: { cookie: "support_session=old" } }));
    expect(await res.json()).toEqual({ user: null });
    expect(res.headers.get("set-cookie")).toMatch(/support_session=;/);
  });

  it("removes the saved chats at sign-out and when somebody else signs in", async () => {
    let name = "mona";
    global.fetch = vi.fn().mockImplementation(async (url: string) =>
      url === "/api/login" ? reply(200, { user: { name, role: "customer" } }) : reply(200, { user: null })
    );
    const clear = vi.fn();
    const { result } = renderHook(() => useAccount(clear));
    await act(async () => void (await result.current.signIn("mona", "pw")));
    await act(async () => void (await result.current.signIn("mona", "pw")));
    expect(clear).toHaveBeenCalledTimes(0);
    name = "karim";
    await act(async () => void (await result.current.signIn("karim", "pw")));
    expect(clear).toHaveBeenCalledTimes(1);
    expect(result.current.user?.name).toBe("karim");
    await act(async () => void (await result.current.signOut()));
    expect(clear).toHaveBeenCalledTimes(2);
    expect(result.current.user).toBeNull();
  });

  it("shows why a login failed", async () => {
    const onSignIn = vi.fn().mockResolvedValue("wrong_login");
    render(
      <LanguageProvider>
        <AccountMenu user={null} onSignIn={onSignIn} onSignOut={() => {}} />
      </LanguageProvider>
    );
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    fireEvent.change(screen.getByLabelText("Name"), { target: { value: "mona" } });
    fireEvent.change(screen.getByLabelText("Password"), { target: { value: "nope" } });
    fireEvent.submit(screen.getByLabelText("Name").closest("form")!);
    await waitFor(() => expect(screen.getByRole("alert").textContent).toBe("The name or the password is wrong."));
    expect(onSignIn).toHaveBeenCalledWith("mona", "nope");
  });
});
