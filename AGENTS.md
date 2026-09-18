# Sn1per — Agent Operating Contract

## Mission
Implement the requested GOAL with the smallest correct change that preserves the Sn1per product and technical sources of truth.

## Sources of truth
Read the relevant files in `docs/` before implementation.
Precedence:
1. Current user GOAL.
2. `docs/Sn1per_Technical_Source_of_Truth_V0_1.docx`.
3. `docs/Sn1per_PRD_V0_1.docx`.
4. Existing code and tests.

If code conflicts with a higher-precedence source, fix the code within the current GOAL. Do not silently redefine product or architecture.

## Working mode

* Assume full local implementation autonomy for the current GOAL.
* Inspect, design, implement, refactor, test, debug, repair, and validate autonomously.
* Do not request confirmation for routine, reversible actions required to complete the GOAL.
* Create, edit, move, or remove files when necessary and within scope.
* Install or update dependencies when technically justified and consistent with the source of truth.
* Run any relevant local commands, tests, linters, type checks, benchmarks, Git inspections, or development tools needed to complete the GOAL.
* Resolve implementation details independently by inspecting the repository, documentation, tests, and existing conventions.
* Fix regressions introduced by the current change without requesting approval.
* Prefer modifying or simplifying existing implementations over creating parallel paths.
* Remove code and files made obsolete by the current change when safe and in scope.
* Keep scope bounded to the current GOAL.
* Do not start the next phase.
* Do not create speculative abstractions, compatibility layers, engines, services, documentation, scripts, or files for hypothetical future needs.
* Prefer the smallest correct, maintainable, and testable solution.

Escalate only when:

* a required secret, credential, account access, or external permission is unavailable;
* an irreversible or destructive external action is required;
* the GOAL materially conflicts with a higher-precedence source of truth;
* required information cannot be derived from the repository, documentation, environment, or tests;
* the environment makes completion technically impossible.

When escalation is required, report the concrete blocker and all work completed so far instead of asking routine implementation questions.


## Architecture
- Local-first modular monolith.
- LIVE and REPLAY share the same core pipeline.
- Domain/core must not depend directly on MT5, broker identity, account type, XGBoost, storage technology, or UI.
- External dependencies stay behind adapters/contracts.
- XGBoost is the initial ML implementation, not a domain dependency.
- MT5 is the authority for real positions and execution state.
- DEMO/REAL must not create separate business logic or artificial gates.
- Low model maturity may affect confidence/risk; it must not make opportunity discovery practically impossible.
- Raw market history is authoritative; replay must rediscover opportunities using the current model.
- No new Engine/Service/Gate abstraction without a concrete requirement that existing modules cannot satisfy.

## Data and ML safety
- Never use future information in online/live feature computation.
- Preserve chronological causality in replay and training.
- Use temporal validation for market data; do not use random train/test splits for time-series evaluation.
- Keep raw market data immutable.
- Repeating the same historical session does not count as additional independent market experience.
- Model versions and decisions must remain traceable and reproducible.

## Repository hygiene
- Never commit credentials, account identifiers, tokens, secrets, private keys, broker session data, local terminal state, personal data, or sensitive logs.
- Never commit raw/derived market datasets, model binaries, caches, virtual environments, build output, temporary files, local databases, replay output, or runtime logs unless the current GOAL explicitly makes one of them a versioned fixture.
- Check `.gitignore` before generating local artifacts.
- Do not create backup copies such as `*_old`, `*_bak`, `*_final2`, or duplicate source files.
- Keep generated/transient artifacts outside tracked source paths when possible.
- Before finishing, inspect `git status` and ensure every tracked/untracked file is intentional.

## Quality
- Preserve deterministic behavior where required by the architecture.
- Add or update tests for behavior changed by the GOAL.
- Run the narrowest relevant checks first, then the repository gates available for the affected scope.
- Do not weaken tests, validations, typing, lint rules, or safety checks merely to make gates pass.
- Do not hide failures. Fix them or report a concrete blocker.

## Git

* Use Git autonomously for inspection, diffing, validation, and repository hygiene.
* Local commits are allowed when they materially improve checkpointing or when required by the GOAL.
* Never push, force-push, rewrite published history, delete remote branches, or perform destructive remote operations unless the GOAL explicitly requires it.
* Never discard unrelated user changes.
* Do not reset, checkout, restore, clean, or overwrite files containing unrelated work unless their ownership and purpose are known.
* Keep changes reviewable and limited to the requested GOAL.
* Before completion, inspect the final diff and `git status`.


## Required completion report
Return only useful execution evidence:
- `STATUS = PASSED | BLOCKED | PARTIAL`
- concise summary of changes
- gates/tests executed and results
- files materially changed
- blockers or limitations, if any
- confirmation that the next phase was not started

## Autonomy principle

The user provides outcomes, not implementation supervision.

When multiple valid implementation paths exist:

1. choose the simplest solution consistent with the sources of truth;
2. prefer existing project conventions;
3. prefer reversible decisions;
4. prefer fewer dependencies and fewer abstractions;
5. validate the decision through tests or executable evidence when possible.

Do not stop to ask the user to choose between technically equivalent implementation options. Make the engineering decision and proceed.

Questions are a last resort, not part of the normal execution loop.
