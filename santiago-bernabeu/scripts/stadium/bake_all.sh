#!/usr/bin/env bash
# Bakes the stadium under every light of looks.py. Usage: SPP=384 scripts/stadium/bake_all.sh [light ...]
# The skies come first: sky_air.py, then sky/clouds.mjs (see README.md).
set -e
cd "$(dirname "$0")/../.."
BLENDER="${BLENDER:-/c/Program Files/Blender Foundation/Blender 5.2/blender.exe}"
OUT="${OUT:-scripts/stadium/out/bake}"
SETS="${*:-lamps overcast noon morning golden dusk}"
export PYTHONDONTWRITEBYTECODE=1 SPP="${SPP:-384}"
show() { grep --line-buffered -E "seat shadows|reflections|built|done|seat light|Error|error|line " || true; }
[ -n "$*" ] || "$BLENDER" --background --factory-startup --python scripts/stadium/extras.py -- "$OUT" 2>&1 | show
for light in $SETS; do
  "$BLENDER" --background --factory-startup --python scripts/stadium/bake.py -- "$OUT" "$light" pitch seats verts atlas 2>&1 | show
done
