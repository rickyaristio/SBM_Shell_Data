#!/bin/bash
# Rewrite the absolute paths stored in the scripts to this folder and to your Kratos virtual environment.
# Usage: ./setup_paths.sh /path/to/your/kratos/venv        (run again after moving the folder)
set -e
cd "$(dirname "$0")"
NEW_VENV=${1:?usage: ./setup_paths.sh /path/to/kratos/venv}
OLD_ROOT=$(sed -n 1p .paths); OLD_VENV=$(sed -n 2p .paths)
grep -rlI --exclude=.paths --exclude=setup_paths.sh -e "$OLD_ROOT" -e "$OLD_VENV" simulations env | while read -r f; do
    sed -i "s|$OLD_ROOT|$PWD|g; s|$OLD_VENV|$NEW_VENV|g" "$f"
done
printf '%s\n%s\n' "$PWD" "$NEW_VENV" > .paths
echo "paths set to $PWD and $NEW_VENV"
