---
name: sn1per-repository-hygiene
description: Protect the Sn1per Git repository from secrets, sensitive MT5/account data, datasets, transient artifacts, obsolete files, and unnecessary versioned output.
---

# Repository hygiene

Apply before creating files and again before completion.

- Inspect existing `.gitignore`; extend it only for concrete artifact classes introduced by the task.
- Treat broker credentials, account/login identifiers, terminal/session state, tokens, keys, local paths containing personal information, and sensitive logs as non-versionable.
- Keep datasets, ticks, Parquet outputs, SQLite/DuckDB files, model binaries, replay outputs, logs, caches, coverage output, environments, and build artifacts untracked unless explicitly required as a small test fixture.
- If a fixture is necessary, minimize/sanitize it and document why it is versioned in code or test context.
- Do not create duplicate or backup source files.
- Remove transient files created during investigation.
- Inspect `git status --short` before completion.
- If suspicious content may have been staged/tracked, inspect it before reporting success.
- Never print secret values in the completion report.
