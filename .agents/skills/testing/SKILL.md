---
name: sn1per-quality-gates
description: Select and run proportional tests, lint/type checks, determinism checks, and repository validation for a Sn1per GOAL before declaring it complete.
---

# Quality gates

1. Identify behavior changed by the GOAL.
2. Add/update the smallest tests proving that behavior.
3. Run focused tests first for fast feedback.
4. Run applicable repository-wide gates for the affected layer before completion.
5. For replay/features, include deterministic repeat checks when relevant.
6. For ML/data changes, include leakage/temporal-contract checks when relevant.
7. For adapters, mock external boundaries where deterministic unit tests are appropriate; use real integration only when the GOAL requires it.
8. Do not delete or weaken valid tests to make a build green.
9. Treat unrelated pre-existing failures separately: verify they are pre-existing when possible and report them without broadening scope unnecessarily.
10. Record exact commands and pass/fail result in the completion report.
