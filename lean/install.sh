#!/usr/bin/env bash
# Install the pinned checker inside the existing Linux devcontainer.
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ELAN_HOME=/opt/elan
export PATH="$ELAN_HOME/bin:$PATH"
mathlib_dir=/opt/mathlib

if ! command -v zstd >/dev/null || ! command -v setpriv >/dev/null; then
    apt-get update
    apt-get install -y --no-install-recommends zstd util-linux
    rm -rf /var/lib/apt/lists/*
fi

if [[ ! -x "$ELAN_HOME/bin/elan" ]]; then
    curl -fsSL https://raw.githubusercontent.com/leanprover/elan/v4.1.2/elan-init.sh \
        | sh -s -- -y --default-toolchain none
fi
if [[ ! -d "$mathlib_dir/.git" ]]; then
    git clone --depth 1 --branch v4.19.0 https://github.com/leanprover-community/mathlib4.git "$mathlib_dir"
fi

cd "$mathlib_dir"
if [[ "$(git rev-parse HEAD)" != c44e0c8ee63ca166450922a373c7409c5d26b00b ]]; then
    echo "Expected Mathlib v4.19.0 in $mathlib_dir" >&2
    exit 1
fi
if [[ ! -f .rd-lean-path || ! -f .lake/build/lib/lean/Mathlib.olean ]]; then
    lake exe cache get
fi
if [[ ! -f .lake/build/lib/lean/RDCheck.olean ]] || ! cmp -s "$repo_dir/RDCheck.lean" RDCheck.lean; then
    cp "$repo_dir/RDCheck.lean" RDCheck.lean
    rm -f .lake/build/lib/lean/RDCheck.olean
    lake env lean -o .lake/build/lib/lean/RDCheck.olean RDCheck.lean
fi
lake env printenv LEAN_PATH > .rd-lean-path
elan which lean > .rd-lean-bin
echo "Lean checker installed in $mathlib_dir"
