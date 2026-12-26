#!/bin/bash
set -euo pipefail

ORIGINALDIR=/content/app
export DATADIR="${DATADIR:-/content/data}"

mkdir -p "$DATADIR/models" "$DATADIR/outputs" "$DATADIR/cache"

# Copy non-symlink regular files safely without preserving untrusted host permissions/symlinks
safe_copy_tree () {
	local src="$1"
	local dst="$2"
	test -d "$src" || return 0
	(
		cd "$src"
		find . -type d -exec mkdir -p "$dst/{}" \;
		find . -type l -exec echo "[Entrypoint] Skipping symlink in import dir: {}" \;
		find . -type f | while IFS= read -r relfile; do
			if [ ! -e "$dst/$relfile" ]; then
				cp --no-preserve=mode,ownership "$relfile" "$dst/$relfile"
			fi
		done
	)
}

cd "$ORIGINALDIR"

# Seed default directory structure into persistent volume
safe_copy_tree "$ORIGINALDIR/models.org" "$DATADIR/models"

# Optional one-time import mounts
safe_copy_tree "/import/models" "$DATADIR/models"
safe_copy_tree "/import/outputs" "$DATADIR/outputs"

if [ "$#" -eq 0 ] && [ -n "${CMDARGS:-}" ]; then
	# Disable pathname globbing when splitting CMDARGS
	set -f
	# shellcheck disable=SC2086
	set -- ${CMDARGS}
	set +f
fi

exec python launch.py "$@"
