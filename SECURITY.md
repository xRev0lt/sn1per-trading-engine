# Security

Sn1per connects to a local MT5 terminal and can submit orders. Treat the
repository and its runtime directories as security-sensitive even though the
public source contains no credentials or model bundles.

## Never commit

Do not commit:

- MT5 login, password, server, account, or terminal-session details.
- Broker account identifiers or personally identifying information.
- API keys, access tokens, cookies, private keys, or connection strings.
- Raw or derived market data, experience JSONL, Parquet, databases, or logs
  that reveal private operations.
- Local model bundles, registry pointers, run reports, screenshots, or machine
  paths containing user information.

The tracked `sn1per.yaml` is intentionally limited to safe defaults and
relative paths. Credentials belong in the authenticated local MT5 terminal or a
future secure mechanism, not in project configuration.

## Local protection

`.gitignore` excludes `data/`, `models/`, `runs/`, virtual environments,
caches, local agent state, databases, Parquet, JSONL evidence, and runtime
logs. Check `git status --short` and the staged diff before every commit. An
ignored file is not a substitute for access control: protect the workstation,
terminal, and account separately.

## Reporting a vulnerability

Do not publish credentials or exploit details in a public issue. Report the
minimum reproducible security information through the repository's private
security-reporting mechanism when one is available, or contact the project
maintainers privately through the hosting platform. Include affected revision,
impact, reproduction steps, and a proposed mitigation without attaching secret
values.

## If a secret is exposed

1. Stop using the credential and revoke or rotate it at the issuing system.
2. Prevent further publication; do not push the affected commit.
3. Remove the value from the working tree and inspect all staged files.
4. Assume Git history contains the secret if it was committed. Removing it from
   the latest working tree is not enough; coordinate history rewriting and
   remote cleanup with repository administrators.
5. Record the incident and verify that logs, caches, artifacts, and local
   copies no longer expose the value.

Never paste a secret into an issue, chat, terminal transcript, or pull request.
