"use client";

import { useCallback, useEffect, useState } from "react";

export interface AccountUser {
  name: string;
  role: "customer" | "agent";
}

export type LoginError = "wrong_login" | "too_many_tries" | "backend_unavailable";

const OWNER_KEY = "support_chats_owner_v1";

/**
 * Who is signed in. The saved chats of this browser belong to one person: `onOtherPerson` runs when they must be removed,
 * at sign-out and when somebody else signs in.
 */
export function useAccount(onOtherPerson: () => void) {
  const [user, setUser] = useState<AccountUser | null>(null);

  useEffect(() => {
    fetch("/api/me")
      .then((res) => res.json())
      .then((data) => setUser(data.user ?? null))
      .catch(() => {});
  }, []);

  const signIn = useCallback(
    async (name: string, password: string): Promise<LoginError | null> => {
      try {
        const res = await fetch("/api/login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name, password }),
        });
        const data = await res.json();
        if (!res.ok || !data.user) return data.code === "too_many_tries" || data.code === "backend_unavailable" ? data.code : "wrong_login";
        const owner = localStorage.getItem(OWNER_KEY);
        if (owner && owner !== data.user.name) onOtherPerson();
        localStorage.setItem(OWNER_KEY, data.user.name);
        setUser(data.user);
        return null;
      } catch {
        return "backend_unavailable";
      }
    },
    [onOtherPerson]
  );

  const signOut = useCallback(async () => {
    try {
      await fetch("/api/logout", { method: "POST" });
    } finally {
      onOtherPerson();
      localStorage.removeItem(OWNER_KEY);
      setUser(null);
    }
  }, [onOtherPerson]);

  /** The backend says that the login has ended. */
  const expired = useCallback(() => {
    setUser(null);
    fetch("/api/logout", { method: "POST" }).catch(() => {});
  }, []);

  return { user, signIn, signOut, expired };
}
