---
name: sn1per-goal-execution
description: Execute a bounded Sn1per implementation GOAL autonomously from repository inspection through validation, without starting later phases.
---

# Goal execution

1. Read the current GOAL and identify the exact observable outcome.
2. Inspect the relevant repository state before editing.
3. Read only the source-of-truth sections needed for the task.
4. Determine the smallest coherent change that satisfies the GOAL.
5. Implement directly; do not stop for routine design confirmations.
6. Run relevant tests/checks, fix failures caused by the change, and repeat until stable.
7. Remove artifacts or code made obsolete by the same change when safe and in scope.
8. Inspect `git status` and verify every changed/untracked file is intentional.
9. Stop when the GOAL and gates are satisfied. Do not implement subsequent phases.
10. Report STATUS, changes, validations, files changed, and blockers.

Prefer evidence over narrative. Do not generate extra planning documents unless the GOAL requests them.
