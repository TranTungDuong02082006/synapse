#!/usr/bin/env bash
# Write build-info.json, which stamps a build with its Git revision, Relate version and dataset ID.
#   build-info.sh <fixture-or-dataset.json> <output.json>
set -euo pipefail

dataset_file="$1"
out="$2"
mkdir -p "$(dirname "$out")"

git_sha="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
git_dirty=false
if [[ -n "$(git status --porcelain 2>/dev/null)" ]]; then git_dirty=true; fi

relate_bin="${RELATE:-$(bash "$(dirname "$0")/find-relate.sh")}"
if [[ -n "$relate_bin" ]]; then
  relate_version="$("$relate_bin" --version 2>/dev/null | head -n 1)"
else
  relate_version="not-installed"
fi

GIT_SHA="$git_sha" GIT_DIRTY="$git_dirty" RELATE_VERSION="$relate_version" \
DATASET_FILE="$dataset_file" OUT="$out" python3 - <<'PY'
import datetime, json, os
dataset_id = None
try:
    with open(os.environ["DATASET_FILE"], encoding="utf-8") as f:
        dataset_id = json.load(f).get("dataset_id")
except (OSError, ValueError):
    pass
info = {
    "git_sha": os.environ["GIT_SHA"],
    "git_dirty": os.environ["GIT_DIRTY"] == "true",
    "relate_version": os.environ["RELATE_VERSION"],
    "dataset_id": dataset_id,
    "built_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
}
with open(os.environ["OUT"], "w", encoding="utf-8") as f:
    json.dump(info, f, indent=2)
    f.write("\n")
print(json.dumps(info))
PY
