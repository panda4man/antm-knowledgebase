#!/usr/bin/env bash
set -euo pipefail

# Mirror wellspringquestions.com to data/site/
# Re-run safely; wget will refresh modified files.

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/data/site"
mkdir -p "$OUT"

wget \
  --mirror \
  --convert-links \
  --adjust-extension \
  --page-requisites \
  --no-parent \
  --wait=1 \
  --random-wait \
  --tries=3 \
  --timeout=30 \
  --user-agent="Mozilla/5.0 (wellspring-kb-ingest)" \
  -P "$OUT" \
  https://www.wellspringquestions.com/

echo
echo "Mirror complete. Page count:"
find "$OUT" -name '*.html' | wc -l
