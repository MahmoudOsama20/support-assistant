# Web page of the assistant

Next.js 16, React 19, TypeScript and Tailwind CSS. No other packages at runtime. About 1,000 lines without the tests, so one person can
read all of it.

* **Chat** (`app/page.tsx`): English and Arabic, right to left where the text is Arabic, and a sign-in window. A page that is loaded again
  starts a new conversation: nothing is stored in the browser.
* **Sources**: a click on a source opens the passage beside the chat, with the words marked that the answer is based on.
* **Rows** of the database as a table, and "Details" with the router's decision, the times and the SQL.
* **Ops page** (`/ops`, for support agents): requests, errors and times, what the router decided, the newest requests with the time of each
  step, and the last drift check. It shows no message text and no names.

## Start it

```cmd
uv run python -m service.accounts demo
uv run python -m service.serve
```

and in a second window:

```cmd
cd frontend
npm ci
npm run dev
```

Then open http://localhost:3000. `python -m service.serve --demo` starts a service without models that gives fixed answers. The page marks
them as demo text.

The browser talks to Next.js only. The routes in `app/api/` pass the requests on to the service (`BACKEND_URL`, default
`http://127.0.0.1:8000`) and keep the login token in an httpOnly cookie, where scripts cannot read it.

## Files

| Path | What it does |
|---|---|
| `app/page.tsx`, `app/ops/page.tsx` | The two pages |
| `app/api/*/route.ts` | Pass requests on to the service, keep the login cookie |
| `app/*.demo.tsx`, `demo/answers.json` | The recorded demo for GitHub Pages, built with `RECORDED_DEMO=1` |
| `components/` | Sign-in, answer, table, source, recorded chat |
| `lib/text.tsx` | All words of the chat in both languages |
| `lib/use-chat.ts`, `lib/use-account.ts` | The conversation, the login |
| `lib/types.ts` | The answers of the service |
| `tests/` | Vitest: chat, login, ops page |

## Checks

```cmd
npm run type-check && npm run lint && npm run test && npm run build
```
