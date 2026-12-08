#!/usr/bin/env bash
# Install the `agent-memory` CLI via uv.
set -euo pipefail

repo_dir="$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)"

if ! command -v uv >/dev/null 2>&1; then
  if [[ -x "$HOME/.local/bin/uv" ]]; then
    export PATH="$HOME/.local/bin:$PATH"
  else
    echo "install.sh: uv not found. Install it first: https://docs.astral.sh/uv/" >&2
    exit 1
  fi
fi

echo "==> Installing agent-memory CLI with uv"
uv tool install --force --reinstall "$repo_dir"

bin_dir="$(uv tool dir --bin)"
bin_path="$bin_dir/agent-memory"

echo
echo "Installed: $bin_path"
case ":$PATH:" in
  *":$bin_dir:"*) ;;
  *) echo "Note: add $bin_dir to your PATH (or run: uv tool update-shell)" ;;
esac

echo
echo "Next steps:"
echo "  1. Preview harness changes:  $bin_path install --dry-run"
echo "  2. Wire all harnesses:       $bin_path install"
echo "     (or pick a subset):       $bin_path install --harness claude,codex,opencode"
echo "  3. Verify status:            $bin_path status"
