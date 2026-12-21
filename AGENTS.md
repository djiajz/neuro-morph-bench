# AGENTS.md — Multi-Agent Collaboration Rules

This repository is developed collaboratively by a human owner, **Antigravity** (primary IDE agent), and **Codex** (async PR / testing / refactor agent). All agents MUST treat `SPEC.md` as the single source of truth.

## 1. Golden Rules
- Follow function signatures, column names, return types, and exception contracts defined in `SPEC.md`.
- Do NOT silently change public interfaces in `src/neuro_morph_bench/` without updating `SPEC.md` in the same PR.
- Keep all code reproducible: accept an explicit `seed` parameter for any stochastic method and avoid global random state mutations.
- Never commit large raw datasets (`*.swc` dumps beyond small fixtures in `data/sample_swc/`) or API credentials.
- Prefer vectorized `NumPy` / `SciPy` operations over slow nested Python loops where clarity is preserved.
- Add concise docstrings (NumPy or Google style) and Python type annotations for all public functions.

## 2. Directory Ownership (Avoid Merge Conflicts)
- **Antigravity (main development branch)**:
  - `src/neuro_morph_bench/` (core implementation & experiments)
  - `data/download_data.py`
  - `app/streamlit_app.py`
  - `results/` (generated outputs)
- **Codex (separate feature branches via PR)**:
  - `tests/` (unit tests, mathematical property tests, fixtures)
  - `.github/workflows/ci.yml`
  - Targeted optimization / lint / typing PRs only when explicitly assigned a specific file.

## 3. Verification Commands
Before marking any task complete or opening a PR, run:
```bash
ruff check .
pytest -q
```
If modifying `benchmark.py` or `features.py`, also verify the end-to-end smoke run on `data/sample_swc/` exits with code 0 and produces finite numbers.

## 4. Commit & PR Expectations
- One task per branch/PR (e.g., `feat/mvp-features`, `test/features-axioms`, `ci/github-actions`).
- Summarize in the PR description: (1) what changed, (2) which `SPEC.md` requirement it satisfies, and (3) exact test command output.
- Do not fabricate benchmark numbers in `README.md` or comments — copy only metrics produced by an actual run.
