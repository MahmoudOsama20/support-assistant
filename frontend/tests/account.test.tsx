import { afterEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react";
import { NextRequest } from "next/server";
import { POST as chat } from "../app/api/chat/route";
import { POST as login } from "../app/api/login/route";
import { GET as me } from "../app/api/me/route";
import { GET as ops } from "../app/api/ops/route";
import { Account } from "../components/account";
import { useAccount } from "../lib/use-account";

const reply = (status: number, data: unknown) => new Response(JSON.stringify(data), { status });
const MONA = { name: "mona", role: "customer" as const };
const URL = "http://localhost:3000/api";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("The login token", () => {
  it("goes into a cookie that scripts cannot read, and not into the answer", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(reply(200, { token: "secret.token", expires_in: 3600, user: MONA })));
    const res = await login(new NextRequest(`${URL}/login`, { method: "POST", body: JSON.stringify({ name: "mona", password: "pw" }) }));
    expect(await res.json()).toEqual({ user: MONA });
    const cookie = res.headers.get("set-cookie") ?? "";
    expect(cookie).toContain("support_session=secret.token");
    expect(cookie).toMatch(/HttpOnly/i);
    expect(cookie).toMatch(/SameSite=strict/i);
  });

  it("goes from the cookie to the backend", async () => {
    const backend = vi.fn().mockImplementation(async () => reply(200, {}));
    vi.stubGlobal("fetch", backend);
    const headers = { cookie: "support_session=secret.token" };
    await chat(new NextRequest(`${URL}/chat`, { method: "POST", body: "{}", headers }));
    await ops(new NextRequest(`${URL}/ops`, { headers }));
    await chat(new NextRequest(`${URL}/chat`, { method: "POST", body: "{}" }));
    expect(backend.mock.calls.map(([, init]) => init.headers.Authorization)).toEqual(["Bearer secret.token", "Bearer secret.token", undefined]);
  });

  it("is removed when the login has ended", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(reply(401, { code: "unauthorized" })));
    const res = await me(new NextRequest(`${URL}/me`, { headers: { cookie: "support_session=old" } }));
    expect(await res.json()).toEqual({ user: null });
    expect(res.headers.get("set-cookie")).toMatch(/support_session=;/);
  });
});

describe("Account", () => {
  it("clears the chat at sign-out and when somebody else signs in, not after an ended login", async () => {
    let name = "mona";
    vi.stubGlobal("fetch", vi.fn(async (url: string) => (url === "/api/login" ? reply(200, { user: { name, role: "customer" } }) : reply(200, { user: null }))));
    const clear = vi.fn();
    const { result } = renderHook(() => useAccount(clear));
    const signIn = () => act(async () => void (await result.current.signIn(name, "pw")));
    await signIn();
    act(() => result.current.expired());
    expect(result.current.user).toBeNull();
    await signIn();
    expect(clear).toHaveBeenCalledTimes(0);
    name = "karim";
    await signIn();
    expect(clear).toHaveBeenCalledTimes(1);
    act(() => result.current.signOut());
    expect(clear).toHaveBeenCalledTimes(2);
    expect(result.current.user).toBeNull();
  });

  it("shows why a login failed", async () => {
    const signIn = vi.fn().mockResolvedValueOnce("too_many_tries").mockResolvedValueOnce(null);
    render(<Account user={null} onSignIn={signIn} onSignOut={vi.fn()} />);
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    fireEvent.change(screen.getByLabelText("Name"), { target: { value: "mona" } });
    fireEvent.change(screen.getByLabelText("Password"), { target: { value: "pw" } });
    fireEvent.submit(screen.getByLabelText("Name").closest("form")!);
    expect((await screen.findByRole("alert")).textContent).toContain("5 minutes");
    fireEvent.submit(screen.getByLabelText("Name").closest("form")!);
    await waitFor(() => expect(screen.queryByLabelText("Name")).toBeNull());
    expect(signIn).toHaveBeenCalledWith("mona", "pw");
  });
});
