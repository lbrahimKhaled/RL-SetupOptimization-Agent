#!/bin/bash
# Mac: pack the least data the lab Windows PC needs to resume the stopped A3-confirm run
# (docs/handoff/A3_confirm_windows.md). Stop the run first. Prints size, zip sha256 and a manifest summary.
#   scripts/a3_confirm_bundle.sh [OUT.zip]        default ~/Downloads/a3_confirm_bundle_<date>.zip
# Needs: this worktree's .venv; the sf70h_f1 ocd_first_lap checkout for its results/Catalunya track files
# (A2_OCD_F1_WORKTREE, default ~/Desktop/RESEARCH/ocd_first_lap-f1; the zip is built without them if absent).
set -euo pipefail
WT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$HOME/Downloads/a3_confirm_bundle_$(date +%Y%m%d_%H%M).zip}"
"$WT/.venv/bin/python" "$WT/scripts/a3_confirm_bundle.py" pack --repo "$WT" --out "$OUT"
echo "check on the PC:  Get-FileHash -Algorithm SHA256 <zip>   (must equal the zip sha256 above; also in $OUT.sha256)"
ls -l "$OUT" "$OUT.sha256" "$OUT.manifest.txt"
