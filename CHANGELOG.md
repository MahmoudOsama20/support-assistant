# Changelog

Each phase of the upgrade plan ends with an entry here and a git tag.

## Phase 0: foundation and cleanup (unreleased)

No model, data or evaluation result changed in this phase. Test count: 347 passed, 23 skipped
(all 23 need the MASSIVE download), with no model download or API key.

**Packaging**
- `pyproject.toml` with uv and one lock file (`uv.lock`) replaces `requirements.txt` and `pytest.ini`.
  torch and transformers are pinned in one place for local runs, CI and Docker.
- PyTorch comes from the official index as an extra: `uv sync --extra cpu` or `--extra cu126`.
- The project installs in editable mode, so all 29 `sys.path.insert` calls are gone.
  Modules run as `python -m <package>.<module>`; `src/serve.py` moved to `service.serve`
  and `src/download_models.py` to `service.download_models`.

**Configuration**
- Service settings are read and validated by pydantic-settings (`src/service/settings.py`);
  `.env.example` documents every variable.
- The SQL prompt's "today" is injected (`build_schema_prompt(..., today=)`, `REFERENCE_DATE`)
  instead of a hardcoded string; it defaults to the seeded dataset's date.

**Fixes**
- CORS: explicit origin list from `CORS_ORIGINS`, no credentials, `*` rejected at startup
  (was `allow_origins=["*"]` with `allow_credentials=True`).
- The demo agent is labelled as a stub everywhere: `--demo` logs a warning, `/health` reports
  `mode: "demo-stub"`, responses carry `X-Backend-Mode`, and the UI shows a "Demo" badge.
- Next.js 16.4.2 to 16.5.3 (security advisories; the old version failed `next build`).
- The SQL CLI now closes its LLM client after the dev-case run.

**Quality gates**
- ruff (lint and import order) and mypy (strict flags on `agent`, `rag`, `sqltool`, `service`, `llm`; the
  rest is checked with `check_untyped_defs`), both clean.
- pre-commit hooks and a Makefile (`make help`).
- GitHub Actions: Python lint, types and tests; frontend lint, types, tests and build;
  Docker image build.

**Repository layout**
- One `docs/` tree: `docs/report/` holds the results reports (the newer versions that were at the
  repo root), plus the production note, walkthrough and cheat sheet.
- Generated PDFs and runtime traces are no longer committed; the PDFs are attached to the
  `v1.0-assessment` release.
