#!/usr/bin/env python3
"""
Post-merge helper run on `main` after a verified proof PR is merged.

Finds any problem in data/problems.json whose status is still "open" yet now has
a merged `proofs/<id>.lean` on `main`, re-verifies it with the Lean 4 kernel
verifier (`tools/verify.py`), and marks it `solved` + `verified` in
`data/problems.json`. Once marked `solved`, future PRs for that problem are
automatically rejected by `check-proof.yml`.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "problems.json"


def extract_credit(proof_path: pathlib.Path, fallback: str) -> str:
    head = "\n".join(proof_path.read_text(encoding="utf-8").splitlines()[:30])
    m = re.search(r"^--\s*Credit:\s*(.+)$", head, re.M)
    if m and m.group(1).strip():
        return m.group(1).strip()
    return fallback


def main() -> int:
    problems = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    today = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    fallback_solver = os.environ.get("SOLVER_HANDLE", "").strip() or "Contributor"
    pr_url = os.environ.get("PR_URL", "").strip() or None
    lean_version = (ROOT / "lean-toolchain").read_text(encoding="utf-8").strip().split(":v")[-1]

    updated = []
    for item in problems:
        pid = item["id"]
        proof_path = ROOT / "proofs" / f"{pid}.lean"
        if item.get("status") != "solved" and proof_path.exists():
            proc = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "verify.py"), "--proof", pid, "--audit-existing"],
                cwd=str(ROOT),
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            if proc.returncode != 0:
                print(f"Kernel verification failed for merged proof {pid}:\n{proc.stderr}", file=sys.stderr)
                return 1
            verdict = json.loads(proc.stdout)
            if verdict.get("status") != "ACCEPTED":
                print(f"Unexpected verdict for {pid}: {verdict}", file=sys.stderr)
                return 1

            solver = extract_credit(proof_path, fallback_solver)
            item["status"] = "solved"
            item["leanStatus"] = "verified"
            item["proofPath"] = f"proofs/{pid}.lean"
            sol = {
                "solver": solver,
                "date": today,
                "leanVersion": lean_version,
                "kind": verdict["kind"],
                "axioms": verdict["axioms"],
            }
            if pr_url:
                sol["prUrl"] = pr_url
            item["solution"] = sol
            updated.append(pid)

    if updated:
        DATA_PATH.write_text(json.dumps(problems, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Marked solved in data/problems.json: {updated}")
    else:
        print("No newly merged unsolved proofs found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
