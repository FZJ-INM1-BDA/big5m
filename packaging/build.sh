#!/usr/bin/env bash
# Build the BIG5M installer for the platform this runs on.
#
#   packaging/build.sh channel     # conda packages -> build/conda-channel
#   packaging/build.sh installer   # installer      -> build/installers
#   packaging/build.sh             # both
#
# Needs the tools from packaging/build-env.yml on PATH. Locally:
#   micromamba create -y -f packaging/build-env.yml
#   micromamba run -n big5m-build packaging/build.sh
# The conda packages are noarch, so CI builds them once and hands the
# channel to the installer jobs.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CHANNEL="$ROOT/build/conda-channel"
OUT="$ROOT/build/installers"

BIG5M_VERSION="$(sed -n 's/^version *= *//p' "$ROOT/setup.cfg")"
export BIG5M_VERSION

build_channel() {
    rattler-build build \
        --recipe-dir "$ROOT/packaging/recipes" \
        --output-dir "$CHANNEL" \
        --channel conda-forge
}

build_installer() {
    local channel_url
    if command -v cygpath >/dev/null; then
        channel_url="file:///$(cygpath -m "$CHANNEL")"
    else
        channel_url="file://$CHANNEL"
    fi
    # The channel holds only noarch packages; conda still wants an index
    # for the platform it installs for.
    for subdir in win-64 osx-arm64 osx-64 linux-64; do
        if [ ! -f "$CHANNEL/$subdir/repodata.json" ]; then
            mkdir -p "$CHANNEL/$subdir"
            printf '{"info": {"subdir": "%s"}, "packages": {}, "packages.conda": {}}\n' \
                "$subdir" > "$CHANNEL/$subdir/repodata.json"
        fi
    done
    export BIG5M_CHANNEL="$channel_url"
    mkdir -p "$OUT"
    constructor "$ROOT/packaging" --output-dir "$OUT"
}

case "${1:-all}" in
    channel) build_channel ;;
    installer) build_installer ;;
    all) build_channel && build_installer ;;
    *) echo "usage: $0 [channel|installer|all]" >&2; exit 2 ;;
esac
