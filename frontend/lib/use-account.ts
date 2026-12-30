"use client";

import { useEffect, useRef, useState } from "react";
import type { User } from "@/lib/types";

export type LoginProblem = "wrong_login" | "too_many_tries" | "unreachable";

/** Who is signed in. `onOtherPerson` runs when the chat on the screen must go: at sign-out, and when somebody else signs in. */
export function useAccount(onOtherPerson: () => void) {
  const [user, setUser] = useState<User | null>(null);
  const last = useRef<string | null>(null);

  useEffect(() => {
    fetch("/api/me")
      .then((res) => res.json())
      .then((data) => {
        last.current = data.user?.name ?? null;
        setUser(data.user ?? null);
      })
      .catch(() => {});
  }, []);

  async function signIn(name: string, password: string): Promise<LoginProblem | null> {
    try {
      const res = await fetch("/api/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, password }),
      });
      const data = await res.json();
      if (!data.user) return data.code === "too_many_tries" || data.code === "unreachable" ? data.code : "wrong_login";
      if (last.current && last.current !== data.user.name) onOtherPerson();
      last.current = data.user.name;
      setUser(data.user);
      return null;
    } catch {
      return "unreachable";
    }
  }

  /** The backend does not accept the login any more. The chat stays: the same person can sign in again. */
  function expired() {
    setUser(null);
    fetch("/api/logout", { method: "POST" }).catch(() => {});
  }

  function signOut() {
    expired();
    last.current = null;
    onOtherPerson();
  }

  return { user, signIn, signOut, expired };
}
