#!/usr/bin/env bash
# Copy the CGE and LTN modules into a Pointcept checkout and register them.
# Usage: bash scripts/install_into_pointcept.sh /path/to/Pointcept
set -euo pipefail
PC="${1:?usage: $0 /path/to/Pointcept}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
MODELS="$PC/pointcept/models"
[ -f "$MODELS/__init__.py" ] || { echo "not a Pointcept checkout: $PC" >&2; exit 1; }
cp "$HERE"/pointcept_ext/models/{cge_loss,cge_segmentor,ltn_loss,ltn_segmentor}.py "$MODELS/"
for line in "from .cge_segmentor import CGESegmentorV2" "from .ltn_segmentor import NSAISegmentorV2"; do
  grep -qxF "$line" "$MODELS/__init__.py" || echo "$line" >> "$MODELS/__init__.py"
done
mkdir -p "$PC/configs/helios"
cp "$HERE"/configs/helios/*.py "$PC/configs/helios/"
echo "Installed into $PC"
