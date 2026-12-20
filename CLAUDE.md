<!-- SPECTRA:START v1.6.0 -->

# Spectra Instructions

This project uses Spectra for Spec-Driven Development(SDD). Specs live in `docs/spectra/specs/`, change proposals in `docs/spectra/changes/`.

## Skills

Each `/spectra-*` skill carries its own trigger description; these are the groups:

- Shape and plan → `/spectra-discuss`, `/spectra-map`, `/spectra-propose`
- Continue tasks for an identified change → `/spectra-apply`
- Update requirements or plans for an identified change → `/spectra-ingest`
- Quality gate → `/spectra-verify`, `/spectra-review`, `/spectra-analyze`, `/spectra-audit`, `/spectra-drift`, `/spectra-debug`
- Finish → `/spectra-archive`, `/spectra-commit`

Explicit skill invocation takes precedence. Apply existing authorization within its unchanged scope.

## Workflow

discuss? → propose → apply ⇄ ingest → verify / review → archive

- `discuss` is optional — skip if requirements are clear
- `map` takes the place of `discuss` when the open decisions need more than one session
- Requirements change mid-work? `ingest` → resume `apply`. When the user drafted the change in plan mode, that plan is the `ingest` source.

## Parked Changes

Changes can be parked（暫存）— temporarily moved out of `docs/spectra/changes/`. Parked changes won't appear in `spxa list` but can be found with `spxa list --parked`. To restore: `spxa unpark <name>`. The `/spectra-apply` and `/spectra-ingest` skills disclose parking and restore when the named operation is already explicitly requested; respect a known refusal, otherwise ask for missing authorization.

<!-- SPECTRA:END -->

# Project Rules

## 1. Always use Spectra

- Make all code changes through a Spectra change: propose → apply ⇄ ingest → verify / review → archive.
- Do not write production code without an active Spectra change.
- TDD is on (`.spectra.yaml`). Write the failing test first, then write the code.

## 2. Always run the quality gates

Run all six gates after each code change and before each commit. All gates must pass.

1. `uv run ruff format` (formatting)
2. `uv run ruff check` (linting, typing annotations, cyclomatic complexity, size limits)
3. `uv run mypy` (strict type check)
4. `uv run complexipy` (cognitive complexity)
5. `uv run pytest` (tests)
6. `git grep --untracked -n -E "noqa|type: ignore" -- src tests` (no suppression comments): the command must give no output. The path limit excludes the documents that state the rule. The option `--untracked` also searches new files that git does not track yet.

The pre-commit hook runs gates 1 to 4. CI (`.github/workflows/ci.yml`) runs gates 1 to 5. No tool runs gate 6 automatically, so you must run it. The settings are in `pyproject.toml`.

- Do not use `Any` outside `src/stochastic_sims_energy_markets/external/`. Convert external data into typed objects in that package.
- Do not use `# noqa`, `# type: ignore` or other comments to make a gate pass. Make the code simpler or correct the types.
- Do not change the gate settings in `pyproject.toml` unless the user approves it.
- Use `uv` for all Python commands. Do not use `pip`.

## 3. Always use Simplified Technical English

Write all prose in Simplified Technical English (ASD-STE100). This includes replies to the user, Spectra artifacts, docstrings, comments, commit messages and the README. The rules are in the `/ste` skill (`.claude/skills/ste/SKILL.md`).
