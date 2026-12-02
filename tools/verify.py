#!/usr/bin/env python3
"""
Kernel-level Lean 4 verifier for Yiyuan's ML Open Problems (ml-open-problems).

Modes:
  python3 tools/verify.py --statement <id>
  python3 tools/verify.py --proof <id> [--base-ref <git-ref>] [--audit-existing]
  python3 tools/verify.py --pr --base <git-ref>
  python3 tools/verify.py --all-statements

Security guarantees:
  1. Already-solved problems (status == "solved" or proofs/<id>.lean already
     present on base branch) are HARD REJECTED for new proof PRs.
  2. Proof PRs may only add a single new proofs/<id>.lean; statements/<id>.lean
     is always loaded verbatim from base-ref in PR mode.
  3. Kernel audit harness verifies exact definitional equality against the
     pinned statement (`type_of% @<TargetDecl>` or `¬ (type_of% @<TargetDecl>)`)
     and checks `Lean.CollectAxioms.collect` allows ONLY
     `[propext, Classical.choice, Quot.sound]`.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parent.parent
LAKE_SRC = ROOT / ".lake_src"
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}

# Defense-in-depth syntactic guard (the Lean 4 kernel axiom check is authoritative).
FORBIDDEN_PROOF_PATTERNS = [
    (r"\bimplemented_by\b", "implemented_by attribute is forbidden"),
    (r"\bextern\b", "extern attribute is forbidden"),
    (r"\bunsafe\b", "unsafe declarations are forbidden"),
    (r"debug\.skipKernelTC", "debug.skipKernelTC option is forbidden"),
    (r"\baxiom\s+", "custom axioms are forbidden"),
]


def run(cmd: List[str], cwd: pathlib.Path = ROOT, capture: bool = True) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    home = os.path.expanduser("~")
    env["PATH"] = f"{home}/.elan/bin:/opt/homebrew/bin:{env.get('PATH', '')}"
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None,
    )


def git_show(ref: str, relpath: str) -> Optional[str]:
    res = run(["git", "show", f"{ref}:{relpath}"])
    if res.returncode != 0:
        return None
    return res.stdout


def git_exists(ref: str, relpath: str) -> bool:
    res = run(["git", "cat-file", "-e", f"{ref}:{relpath}"])
    return res.returncode == 0


def mod_suffix(problem_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", problem_id)


def stmt_module_name(problem_id: str) -> str:
    if problem_id == "hebbian-global-stability":
        return "OMAStatements.S_aist_hebbian_antihebbian_global_stability"
    return f"MLOpenStatements.S_{mod_suffix(problem_id)}"


def proof_module_name(problem_id: str) -> str:
    return f"MLOpenProofs.P_{mod_suffix(problem_id)}"


def parse_target_decl(stmt_source: str, problem_id: str) -> str:
    ns_matches = re.findall(r"^namespace\s+([A-Za-z0-9_.]+)", stmt_source, re.M)
    if not ns_matches:
        raise ValueError(f"Could not find `namespace ...` in statements/{problem_id}.lean")
    ns = ns_matches[0]
    if not re.search(r"^theorem\s+main\b", stmt_source, re.M):
        raise ValueError(f"Could not find `theorem main` in statements/{problem_id}.lean")
    return f"{ns}.main"


def stage_statement(problem_id: str, stmt_source: str) -> Tuple[str, pathlib.Path]:
    mod = stmt_module_name(problem_id)
    parts = mod.split(".")
    dest = LAKE_SRC.joinpath(*parts).with_suffix(".lean")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(stmt_source, encoding="utf-8")

    # Also stage MLOpenStatements alias for hebbian-global-stability so uniform imports work too.
    if problem_id == "hebbian-global-stability":
        alias = LAKE_SRC / "MLOpenStatements" / f"S_{mod_suffix(problem_id)}.lean"
        alias.parent.mkdir(parents=True, exist_ok=True)
        alias.write_text(stmt_source, encoding="utf-8")
    return mod, dest


def stage_proof(problem_id: str, proof_source: str) -> Tuple[str, pathlib.Path]:
    mod = proof_module_name(problem_id)
    parts = mod.split(".")
    dest = LAKE_SRC.joinpath(*parts).with_suffix(".lean")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(proof_source, encoding="utf-8")
    return mod, dest


def load_problems_json(base_ref: Optional[str] = None) -> List[Dict]:
    if base_ref:
        raw = git_show(base_ref, "data/problems.json")
        if raw is None:
            raise RuntimeError(f"Cannot read data/problems.json from {base_ref}")
        return json.loads(raw)
    return json.loads((ROOT / "data/problems.json").read_text(encoding="utf-8"))


def verify_statement(problem_id: str, stmt_source: Optional[str] = None) -> Dict:
    if stmt_source is None:
        stmt_path = ROOT / "statements" / f"{problem_id}.lean"
        if not stmt_path.exists():
            raise FileNotFoundError(f"Statement not found: {stmt_path}")
        stmt_source = stmt_path.read_text(encoding="utf-8")

    target_decl = parse_target_decl(stmt_source, problem_id)
    mod, staged_path = stage_statement(problem_id, stmt_source)

    # Compile statement module cleanly via lake build
    res = run(["lake", "build", mod])
    if res.returncode != 0:
        raise RuntimeError(f"Statement compilation failed for {problem_id}:\n{res.stdout}")

    # Verify via Lean 4 MetaM that `target_decl` exists and no non-theorem definition uses sorryAx
    audit_path = LAKE_SRC / f"AuditStmt_{mod_suffix(problem_id)}.lean"
    audit_src = f"""import {mod}
import Lean
import Lean.Util.CollectAxioms

#eval show Lean.Elab.Command.CommandElabM Unit from do
  let env ← Lean.getEnv
  let declName : Lean.Name := `{target_decl}
  match env.find? declName with
  | none => throwError s!"Target declaration not found: {{declName}}"
  | some (Lean.ConstantInfo.thmInfo _) => pure ()
  | some _ => throwError s!"Target declaration is not a theorem: {{declName}}"
  -- Verify no definition/structure/inductive in this module uses sorryAx
  let some modIdx := env.getModuleIdx? `{mod}
    | throwError "Statement module index not found"
  let constNames := env.header.moduleData[modIdx.toNat]!.constNames
  for n in constNames do
    if let some info := env.find? n then
      match info with
      | Lean.ConstantInfo.thmInfo _ => pure ()
      | _ =>
        let axioms ← Lean.Elab.Command.liftCoreM (Lean.collectAxioms n)
        if axioms.contains `sorryAx then
          throwError s!"FORBIDDEN sorryAx in non-theorem declaration: {{n}}"
  IO.println s!"STATEMENT_OK:{target_decl}"
"""
    audit_path.write_text(audit_src, encoding="utf-8")
    ares = run(["lake", "env", "lean", "-DautoImplicit=false", str(audit_path)])
    audit_path.unlink(missing_ok=True)
    if ares.returncode != 0 or f"STATEMENT_OK:{target_decl}" not in ares.stdout:
        raise RuntimeError(f"Statement kernel audit failed for {problem_id}:\n{ares.stdout}")

    return {
        "status": "OK",
        "id": problem_id,
        "module": mod,
        "targetDecl": target_decl,
        "stagedPath": str(staged_path),
    }


def detect_proof_entry(proof_source: str, problem_id: str) -> Tuple[str, str]:
    """Return (kind, proof_decl_name) where kind in {'proof', 'disproof'}."""
    if re.search(r"^theorem\s+MLOpen\.solution\b", proof_source, re.M):
        return ("proof", "MLOpen.solution")
    if re.search(r"^theorem\s+MLOpen\.disproof\b", proof_source, re.M):
        return ("disproof", "MLOpen.disproof")
    if problem_id == "hebbian-global-stability" and re.search(r"^theorem\s+OMA\.solution\b", proof_source, re.M):
        return ("proof", "OMA.solution")
    raise ValueError(
        "Proof file must declare top-level `theorem MLOpen.solution : type_of% @<NS>.main` "
        "or `theorem MLOpen.disproof : ¬ (type_of% @<NS>.main)`."
    )


def verify_proof(
    problem_id: str,
    base_ref: Optional[str] = None,
    audit_existing: bool = False,
) -> Dict:
    problems = load_problems_json(base_ref=base_ref)
    entry = next((x for x in problems if x["id"] == problem_id), None)
    if entry is None:
        raise ValueError(f"Problem '{problem_id}' is not registered in data/problems.json.")

    # STRICT ANTI-DUPLICATE LOCK: once merged & solved, no new proof PRs are accepted.
    if not audit_existing:
        if entry.get("status") == "solved" or entry.get("proofPath"):
            raise PermissionError(
                f"REJECTED: problem '{problem_id}' is ALREADY SOLVED and verified on main. "
                "Submissions to already-solved problems are permanently closed."
            )
        if base_ref and git_exists(base_ref, f"proofs/{problem_id}.lean"):
            raise PermissionError(
                f"REJECTED: proofs/{problem_id}.lean already exists on {base_ref}. "
                "Duplicate or replacement proof PRs are not accepted."
            )

    # Load untouched statement (from base_ref in PR mode so PRs cannot tamper with the statement!)
    if base_ref:
        stmt_source = git_show(base_ref, f"statements/{problem_id}.lean")
        if stmt_source is None:
            raise FileNotFoundError(f"statements/{problem_id}.lean not found on {base_ref}")
    else:
        stmt_path = ROOT / "statements" / f"{problem_id}.lean"
        if not stmt_path.exists():
            raise FileNotFoundError(f"Statement not found: {stmt_path}")
        stmt_source = stmt_path.read_text(encoding="utf-8")

    proof_path = ROOT / "proofs" / f"{problem_id}.lean"
    if not proof_path.exists():
        raise FileNotFoundError(f"Proof not found: {proof_path}")
    proof_source = proof_path.read_text(encoding="utf-8")

    for pat, msg in FORBIDDEN_PROOF_PATTERNS:
        if re.search(pat, proof_source):
            raise PermissionError(f"REJECTED: {msg} (in proofs/{problem_id}.lean)")

    kind, proof_decl = detect_proof_entry(proof_source, problem_id)
    target_decl = parse_target_decl(stmt_source, problem_id)

    # 1. Build untouched statement module
    stmt_mod, _ = stage_statement(problem_id, stmt_source)
    sres = run(["lake", "build", stmt_mod])
    if sres.returncode != 0:
        raise RuntimeError(f"Failed to build statement module {stmt_mod}:\n{sres.stdout}")

    # 2. Build proof module
    proof_mod, _ = stage_proof(problem_id, proof_source)
    pres = run(["lake", "build", proof_mod])
    if pres.returncode != 0:
        raise RuntimeError(f"Proof compilation failed for {problem_id}:\n{pres.stdout}")

    # 3. Run Lean 4 kernel type + axiom audit harness
    expected_ty = (
        f"type_of% @{target_decl}"
        if kind == "proof"
        else f"¬ (type_of% @{target_decl})"
    )
    audit_path = LAKE_SRC / f"AuditProof_{mod_suffix(problem_id)}.lean"
    audit_src = f"""import {stmt_mod}
import {proof_mod}
import Lean
import Lean.Util.CollectAxioms

theorem _mlopen_kernel_audit : {expected_ty} := @{proof_decl}

#eval show Lean.Elab.Command.CommandElabM Unit from do
  let env ← Lean.getEnv
  let allowed : List Lean.Name := [`propext, `Classical.choice, `Quot.sound]
  match env.find? `{proof_decl} with
  | some (Lean.ConstantInfo.thmInfo _) => pure ()
  | _ => throwError "REJECTED: proof entry is not a kernel theorem"
  let axioms ← Lean.Elab.Command.liftCoreM (Lean.collectAxioms `_mlopen_kernel_audit)
  for ax in axioms do
    if !allowed.contains ax then
      throwError s!"REJECTED: forbidden axiom '{{ax}}'"
  let axList := axioms.toList.map (fun n => n.toString)
  IO.println ("VERIFIED_AXIOMS:" ++ String.intercalate "," axList)
"""
    audit_path.write_text(audit_src, encoding="utf-8")
    ares = run(["lake", "env", "lean", "-DautoImplicit=false", str(audit_path)])
    audit_path.unlink(missing_ok=True)
    if ares.returncode != 0:
        raise RuntimeError(f"Kernel audit REJECTED proofs/{problem_id}.lean:\n{ares.stdout}")

    m = re.search(r"VERIFIED_AXIOMS:(.*)", ares.stdout)
    if not m:
        raise RuntimeError(f"Missing VERIFIED_AXIOMS marker in audit output:\n{ares.stdout}")
    axioms = [a for a in m.group(1).strip().split(",") if a]
    for ax in axioms:
        if ax not in ALLOWED_AXIOMS:
            raise PermissionError(f"REJECTED: forbidden axiom '{ax}'")

    return {
        "status": "ACCEPTED",
        "id": problem_id,
        "kind": kind,
        "targetDecl": target_decl,
        "proofDecl": proof_decl,
        "axioms": axioms,
    }


def verify_pr(base_ref: str) -> Dict:
    diff = run(["git", "diff", "--name-status", f"{base_ref}...HEAD"])
    if diff.returncode != 0:
        raise RuntimeError(f"git diff failed against {base_ref}:\n{diff.stdout}")

    changes: List[Tuple[str, str]] = []
    for line in diff.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split("\t")
        status = parts[0]
        path = parts[-1]
        changes.append((status, path))

    if not changes:
        raise ValueError("REJECTED: PR contains no file changes.")

    paths = [p for _, p in changes]

    # Case A: Proof submission PR — must be EXACTLY ONE newly added proofs/<id>.lean
    if all(p.startswith("proofs/") and p.endswith(".lean") for p in paths):
        if len(changes) != 1:
            raise PermissionError(
                f"REJECTED: A proof PR must submit exactly ONE proof file (got {len(changes)}: {paths})."
            )
        status, relpath = changes[0]
        problem_id = pathlib.Path(relpath).stem
        if status != "A":
            raise PermissionError(
                f"REJECTED: proofs/{problem_id}.lean must be a newly added file (got git status '{status}'). "
                "Modifying or overwriting an existing merged proof is forbidden."
            )
        return verify_proof(problem_id, base_ref=base_ref, audit_existing=False)

    # Case B: New open-problem statement PR — new statements/<new-id>.lean + data/problems.json only
    stmt_changes = [(st, p) for st, p in changes if p.startswith("statements/") and p.endswith(".lean")]
    other_changes = [(st, p) for st, p in changes if not (p.startswith("statements/") and p.endswith(".lean"))]
    if stmt_changes and all(p == "data/problems.json" and st == "M" for st, p in other_changes):
        for st, p in stmt_changes:
            if st != "A":
                raise PermissionError(
                    f"REJECTED: Cannot modify or delete existing statement '{p}' in a contributor PR."
                )
        base_problems = load_problems_json(base_ref=base_ref)
        head_problems = load_problems_json(base_ref=None)
        base_by_id = {x["id"]: x for x in base_problems}
        head_by_id = {x["id"]: x for x in head_problems}

        # Ensure no existing problem was altered or removed
        for pid, bentry in base_by_id.items():
            if pid not in head_by_id or head_by_id[pid] != bentry:
                raise PermissionError(
                    f"REJECTED: New statement PR must not alter existing entry '{pid}' in data/problems.json."
                )

        results = []
        for _, p in stmt_changes:
            pid = pathlib.Path(p).stem
            if pid not in head_by_id:
                raise ValueError(f"REJECTED: Missing data/problems.json entry for new statement '{pid}'.")
            entry = head_by_id[pid]
            if entry.get("status") != "open" or entry.get("proofPath") is not None:
                raise PermissionError(
                    f"REJECTED: New problem '{pid}' must start with status='open' and proofPath=null."
                )
            if entry.get("statementPath") != f"statements/{pid}.lean":
                raise ValueError(f"REJECTED: statementPath mismatch for '{pid}'.")
            results.append(verify_statement(pid))
        return {"status": "ACCEPTED_STATEMENT_PR", "statements": results}

    raise PermissionError(
        "REJECTED: Unsupported PR file set. Proof PRs may ONLY add a single `proofs/<id>.lean`; "
        f"new statement PRs may ONLY add `statements/<id>.lean` and append to `data/problems.json`. Got: {changes}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Kernel-level Lean 4 verifier for ml-open-problems")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--statement", metavar="ID", help="Verify a single statements/<ID>.lean")
    group.add_argument("--proof", metavar="ID", help="Verify proofs/<ID>.lean against statements/<ID>.lean")
    group.add_argument("--pr", action="store_true", help="Run full GitHub PR policy + kernel verification")
    group.add_argument("--all-statements", action="store_true", help="Verify all statements in data/problems.json")
    ap.add_argument("--base", "--base-ref", dest="base_ref", default=None, help="Git base ref (e.g. origin/main)")
    ap.add_argument("--audit-existing", action="store_true", help="Allow verifying an already-solved proof on main")
    args = ap.parse_args()

    try:
        if args.statement:
            res = verify_statement(args.statement)
        elif args.proof:
            res = verify_proof(args.proof, base_ref=args.base_ref, audit_existing=args.audit_existing)
        elif args.pr:
            if not args.base_ref:
                raise ValueError("--pr requires --base <git-ref> (e.g. origin/main)")
            res = verify_pr(args.base_ref)
        else:
            problems = load_problems_json()
            results = [verify_statement(x["id"]) for x in problems]
            res = {"status": "ALL_OK", "count": len(results), "statements": results}

        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "REJECTED", "error": str(exc)}, indent=2, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
