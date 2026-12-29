#!/usr/bin/env bash
# Only the verified amd64 client goes into the two build contexts.
set -euo pipefail
cd "$(dirname "$0")/.."
version=0.65.0
archive=frp_${version}_linux_amd64.tar.gz
work=$(mktemp -d)
trap 'rm -f "$work/$archive" "$work/frpc"; rmdir "$work"' EXIT
if [[ $# == 1 ]]; then
    cp -- "$1" "$work/$archive"
elif [[ $# == 0 ]]; then
    curl --fail --location --proto '=https' --proto-redir '=https' --retry 3 \
        "https://github.com/fatedier/frp/releases/download/v$version/$archive" -o "$work/$archive"
else
    echo 'Usage: bash scripts/prepare-frpc.sh [path/to/frp_0.65.0_linux_amd64.tar.gz]' >&2
    exit 2
fi
(
    cd "$work"
    echo "52ced8c5fdf772f48a9909da4c10c7568c061861946ac9af7a86eeaf14b7e6d5  $archive" | sha256sum -c -
    tar -xOzf "$archive" "frp_${version}_linux_amd64/frpc" > frpc
    echo 'a89129b922f91f1327853a46da65136c52ad421c85315299d333ec06da3f3bbb  frpc' | sha256sum -c -
)
for dir in frontend backend; do install -m 0755 "$work/frpc" "$dir/frpc"; done
