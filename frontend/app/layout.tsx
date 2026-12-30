import type { Metadata } from "next";
import type { ReactNode } from "react";
import { TextProvider } from "@/lib/text";
import "./globals.css";

export const metadata: Metadata = {
  title: "Delta Cart support",
  description: "Answers about the policies of an online shop, with their sources, and about your own orders.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" dir="ltr" suppressHydrationWarning>
      <body className="bg-slate-50 text-slate-900 antialiased dark:bg-slate-950 dark:text-slate-100">
        <TextProvider>{children}</TextProvider>
      </body>
    </html>
  );
}
