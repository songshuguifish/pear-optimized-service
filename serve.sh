#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd)
case "${1:-}" in
    -h|--help|--check|--verify-models) exec python3 "$root/service.py" "$@" ;;
esac

read -r digest _ < <(sha256sum "$root/runtime.sha256")
cache=${PEAR_RUNTIME_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/pear-optimized}
mkdir -p -- "$cache"
cache=$(cd -- "$cache" && pwd)
runtime="$cache/$digest"
(
    flock -x 9
    if [[ ! -f "$runtime/.complete" ]]; then
        (cd "$root/runtime" && sha256sum --check ../runtime.sha256)
        stage=$(mktemp -d "$cache/.unpack.XXXXXXXX")
        trap 'rm -rf -- "$stage"' EXIT
        while read -r _ archive; do
            tar --no-same-owner -xf "$root/runtime/$archive" -C "$stage"
        done < "$root/runtime.sha256"
        touch "$stage/.complete"
        mv -T -- "$stage" "$runtime"
    fi
) 9>"$cache/$digest.lock"
export PYTHONNOUSERSITE=1
unset PYTHONHOME PYTHONPATH
exec "$runtime/python/bin/python3.12" "$root/service.py" "$@"
