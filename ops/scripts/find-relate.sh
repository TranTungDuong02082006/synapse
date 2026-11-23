#!/usr/bin/env bash
# Print the path of the Relate CLI, or nothing if it is not installed.
# Relate is not vendored in this repo: each machine installs it (see ops/RUNBOOK.md).
# Search order: $RELATE, then PATH, then the official installer's location ~/.local/bin/relate,
# so a fresh install works even before the shell profile adds ~/.local/bin to PATH.
set -u

if [[ -n "${RELATE:-}" ]]; then
  [[ -x "$RELATE" ]] && echo "$RELATE"
  exit 0
fi
if found="$(command -v relate 2>/dev/null)"; then
  echo "$found"
elif [[ -x "$HOME/.local/bin/relate" ]]; then
  echo "$HOME/.local/bin/relate"
fi
