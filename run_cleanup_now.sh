#!/bin/bash
# Run cleanup manually

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
"$SCRIPT_DIR/cleanup_faces.sh" "$@"
