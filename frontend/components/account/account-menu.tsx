"use client";

import React, { useState } from "react";
import { LogIn, LogOut } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Modal } from "@/components/ui/dialog";
import { AccountUser, LoginError } from "@/hooks/use-account";
import { useLanguage } from "@/lib/i18n/context";

interface AccountMenuProps {
  user: AccountUser | null;
  onSignIn: (name: string, password: string) => Promise<LoginError | null>;
  onSignOut: () => void;
}

const FIELD =
  "mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-emerald-500/50 dark:border-slate-700 dark:bg-slate-950 dark:text-white";

export function AccountMenu({ user, onSignIn, onSignOut }: AccountMenuProps) {
  const { t } = useLanguage();
  const [isOpen, setIsOpen] = useState(false);
  const [isBusy, setIsBusy] = useState(false);
  const [error, setError] = useState<LoginError | null>(null);

  const close = () => {
    setIsOpen(false);
    setError(null);
  };

  const handleSubmit = async (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    setIsBusy(true);
    const problem = await onSignIn(String(form.get("name")), String(form.get("password")));
    setIsBusy(false);
    if (problem) setError(problem);
    else close();
  };

  if (user) {
    return (
      <div className="flex items-center gap-2">
        <span className="max-w-32 truncate text-xs font-medium text-slate-700 dark:text-slate-200" title={t.roles[user.role]}>
          {user.name}
        </span>
        <Button variant="outline" size="sm" onClick={onSignOut} className="text-xs" title={t.signOut}>
          <LogOut className="h-3.5 w-3.5 rtl:-scale-x-100" />
          <span className="hidden md:inline">{t.signOut}</span>
        </Button>
      </div>
    );
  }

  return (
    <>
      <Button size="sm" onClick={() => setIsOpen(true)} className="text-xs">
        <LogIn className="h-3.5 w-3.5 rtl:-scale-x-100" />
        <span>{t.signIn}</span>
      </Button>
      <Modal isOpen={isOpen} onClose={close} title={t.signIn} description={t.signInHint} maxWidth="sm">
        <form onSubmit={handleSubmit} className="space-y-4 p-1">
          <label className="block text-xs font-medium text-slate-600 dark:text-slate-300">
            {t.accountName}
            <input name="name" autoComplete="username" required maxLength={64} autoFocus dir="ltr" className={FIELD} />
          </label>
          <label className="block text-xs font-medium text-slate-600 dark:text-slate-300">
            {t.password}
            <input name="password" type="password" autoComplete="current-password" required maxLength={128} dir="ltr" className={FIELD} />
          </label>
          {error && (
            <p role="alert" className="text-xs text-rose-600 dark:text-rose-400">
              {t.loginErrors[error]}
            </p>
          )}
          <Button type="submit" isLoading={isBusy} className="w-full">
            {t.signIn}
          </Button>
        </form>
      </Modal>
    </>
  );
}
