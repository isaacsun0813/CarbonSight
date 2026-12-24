# AGENTS.md — instructions for AI agents and contributors

Read this before making non-trivial changes. The goal is a **small, correct pipeline** that stays easy to change.

---

## 1. Read first (source of truth)

| Order | What | Why |
|--------|------|-----|
| 1 | [`ARCHITECTURE.md`](ARCHITECTURE.md) | What the product does, data flow, file map, known limitations. |
| 2 | [`CONTRIBUTING.md`](CONTRIBUTING.md) | Setup, tests, PR expectations. |
| 3 | [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) | How the estimates are worked out. |
| 4 | `carbonsight/packages/core/carbonsight_core/` | Domain logic must live here. |

If docs and code disagree, **fix the doc or the code in the same PR**—do not leave them diverged.

---

## 2. Architecture rules (maintainability)

**Single brain.** Carbon math, WattTime usage, registry resolution, and region ranking policy belong in **`carbonsight_core`**. The CLI and API should **call** that layer, not reimplement loops or formulas.

**One orchestration path for rankings.** Use **`AwsRegionRankingService`** (and `JobCarbonEstimator` inside it) so CLI and API stay aligned. Do not duplicate “for each region…” logic in multiple places.

**Boundaries.**

- **`carbonsight_core`**: no Typer/Rich/FastAPI imports in domain modules. Config/env loading via existing `config` patterns is OK.
- **CLI**: parsing, UX, subprocess (e.g. SkyPilot), optional host probes (e.g. `nvidia-smi`).
- **API**: HTTP shapes, request validation, wiring to core.

**Changes should be minimal.** Touch only what the task needs. No drive-by refactors, no “cleanup” in unrelated files, no new markdown files unless the user asked for documentation.

**Tests.** Prefer extending existing tests in `carbonsight/tests/`. New behavior should have a test when it’s easy to pin (pure math, parsing, ranking invariants). Follow the repo’s pytest layout.

**Honesty in outputs.** This tool estimates **operational electricity carbon** from marginal grid signals—it is not certified LCA, offsets, or compliance-grade without more work. Do not imply certification in copy or defaults.

---

## 3. Style and conventions

- Match **naming, typing, and structure** of the file you edit.
- Prefer **clear data** (`JobSpec`, `EstimateResult`) and **small functions** over deep inheritance.
- **Secrets**: environment variables or the 0600 config file written by `carbonsight setup`; never commit credentials or raw tokens in cassettes/tests.

---

## 4. What to avoid

- Large “clean OOP” rewrites that don’t change behavior.
- Second implementations of MOER integration or Monte Carlo outside `carbon_model` / `power_model`.
- Tight coupling from `carbonsight_core` to AWS/SkyPilot—keep those at app boundaries.

---

## 5. Checklist before you finish a change

- [ ] Core logic stays in `carbonsight_core` with boundaries respected.
- [ ] No duplicated ranking/carbon paths between CLI and API.
- [ ] Tests or a clear reason why not (e.g. docs-only).
- [ ] Docs updated if behavior or flags changed.
- [ ] No secrets; no unrelated files in the diff.
