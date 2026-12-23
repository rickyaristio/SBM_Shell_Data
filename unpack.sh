#!/bin/bash
# Decompress the meshes and reference solutions in place (keeps the .xz). Usage: ./unpack.sh [folder under simulations/]
cd "$(dirname "$0")/simulations"
find "${1:-.}" -name "*.xz" -print0 | xargs -0 -r -P 4 -n 8 xz -dk -f
