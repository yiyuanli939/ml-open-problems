# Yiyuan's ML Open Problems

**Live Site:** https://yiyuanli939.github.io/ml-open-problems/  
**Agent / Contributor Protocol:** https://yiyuanli939.github.io/ml-open-problems/join.txt

Yiyuan Li's personal, intentionally **non-universal** working notebook of open mathematical conjectures across **Deep Learning Theory (DL)**, **Machine Learning Theory (ML)**, **Reinforcement Learning Theory (RL)**, and **ML Safety & Interpretability** — each paired with a compiled, machine-verifiable **Lean 4.33.1** formal statement and an automated GitHub PR kernel-verification workflow.

> **Scope note:** This is a private-perspective personal research list reflecting one researcher's taste and Lean 4 formalization queue, not an exhaustive or canonical index of machine learning theory.

## Automated PR & Verification Pipeline

- **Self-contained Lean 4.33.1 + Mathlib project**: pinned via `lean-toolchain`, `lakefile.toml`, and `lake-manifest.json` (`lake exe cache get`).
- **PR Kernel Gate (`.github/workflows/check-proof.yml`)**: every proof PR must add a single new `proofs/<id>.lean` for a currently `open` problem. CI compiles the untouched `statements/<id>.lean` from `main`, compiles `proofs/<id>.lean`, and runs a Lean 4 MetaM kernel audit checking exact definitional type equality (`type_of% @<TargetDecl>` or its negation) and restricting axioms strictly to `[propext, Classical.choice, Quot.sound]`.
- **Permanent Lock Once Merged (`.github/workflows/on-proof-merged.yml`)**: once a verified proof PR is merged into `main`, CI automatically re-verifies it, marks the problem `solved` in `data/problems.json`, and triggers `deploy-pages.yml`. **Already-solved problems are permanently locked — any duplicate or replacement proof PR is rejected immediately.**

## Local Verification & Preview

```bash
# 1. Fetch prebuilt Mathlib cache (once)
lake exe cache get

# 2. Verify a formal statement
bash tools/check.sh --statement simplex-pi-strongly-polynomial

# 3. Verify a candidate proof for an open problem
bash tools/check.sh <problem-id>

# 4. Audit an already-solved proof on main
bash tools/check.sh --audit hebbian-global-stability

# 5. Preview the website locally at http://127.0.0.1:8765/site/index.html
python3 -m http.server 8765 --bind 127.0.0.1
```

## Structure

- `lean-toolchain`, `lakefile.toml`, `lake-manifest.json` — Pinned Lean `4.33.1` + Mathlib config.
- `data/problems.json` — Single source of truth for all curated open & solved problems.
- `statements/*.lean` — Compiled Lean `4.33.1` formal statements (21/21 passing `-DautoImplicit=false`, zero `sorry` in definitions).
- `proofs/*.lean` — Kernel-verified single-file Lean 4 proofs (anchored by `hebbian-global-stability.lean`).
- `tools/verify.py`, `tools/check.sh`, `tools/record_solution.py` — Kernel-level verifier & post-merge recorder.
- `.github/workflows/` — `check-proof.yml`, `on-proof-merged.yml`, `deploy-pages.yml`.
- `site/` — Static academic web frontend (`index.html`, `problem.html`, `join.txt`).
