#!/usr/bin/env bash
set -euo pipefail

# Local & CI kernel verifier wrapper for Yiyuan's ML Open Problems.
# Usage:
#   bash tools/check.sh --statement <id>
#   bash tools/check.sh <id>
#   bash tools/check.sh --audit <id>
#   bash tools/check.sh --all-statements

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="$HOME/.elan/bin:/opt/homebrew/bin:$PATH"

if [[ "${1:-}" == "--statement" ]]; then
  shift
  exec python3 "$ROOT/tools/verify.py" --statement "${1:?missing problem id}"
elif [[ "${1:-}" == "--audit" ]]; then
  shift
  exec python3 "$ROOT/tools/verify.py" --proof "${1:?missing problem id}" --audit-existing
elif [[ "${1:-}" == "--all-statements" ]]; then
  exec python3 "$ROOT/tools/verify.py" --all-statements
elif [[ "${1:-}" == "--pr" ]]; then
  shift
  exec python3 "$ROOT/tools/verify.py" --pr "$@"
else
  exec python3 "$ROOT/tools/verify.py" --proof "${1:?Usage: bash tools/check.sh [--statement|--audit] <problem-id>}"
fi
