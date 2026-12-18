#!/usr/bin/env bash
# Builds the code zip for Moodle from a commit (default: the `submission` tag, else HEAD).
# Contents: src/, student/ (no .pt weights), tests/, materials/ (the starter's gallery and
# sample photos), eval/feature_b_queries.json, requirements.txt, run_all.sh, README.md.
# Never: data, the 20 photos, weights, .git, review/, reports/.
#   bash review/make_zip.sh [commit] [output.zip]
set -euo pipefail
cd "$(dirname "$0")/.."
ref=${1:-$(git rev-parse -q --verify submission >/dev/null && echo submission || echo HEAD)}
out=${2:-ai-art-studio-code.zip}
[[ "$out" = /* ]] || out="$PWD/$out"
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
git archive --format=tar "$ref" src student tests materials eval/feature_b_queries.json \
    requirements.txt run_all.sh README.md | tar -x -C "$tmp"
find "$tmp" -name '*.pt' -delete
if find "$tmp" \( -name '*.pt' -o -path '*content20/*' -o -name '.git' -o -path '*/review/*' \) | grep -q .; then
  echo "refusing: forbidden files in the zip"; exit 1
fi
rm -f "$out"; (cd "$tmp" && zip -q -r -X "$out" .)
echo "$out from $ref: $(unzip -l "$out" | tail -1 | awk '{print $2}') files, $(du -h "$out" | cut -f1)"
