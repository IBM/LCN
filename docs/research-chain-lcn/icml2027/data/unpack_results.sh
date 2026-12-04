#!/usr/bin/env bash
# Unpack the frozen experiment records into results/ and results_forensics/
# at the repository root, so make_artifacts.py and make_class_artifacts.py
# can regenerate every table and figure of the paper.
#
#   docs/research-chain-lcn/icml2027/data/unpack_results.sh [--force]
#
# --force replaces existing results/ and results_forensics/ directories.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../../.." && pwd)"
ARCHIVE="$HERE/results_2026-12-04.tar.xz"
EXPECTED_SHA256="92c3c95e1801a27e7a8bf45d66948e8246f46390db6ae0e1bd26d34e23b16cb6"

if command -v sha256sum >/dev/null; then
    got=$(sha256sum "$ARCHIVE" | cut -d' ' -f1)
else
    got=$(shasum -a 256 "$ARCHIVE" | cut -d' ' -f1)   # macOS
fi
if [ "$got" != "$EXPECTED_SHA256" ]; then
    echo "checksum mismatch: $got (expected $EXPECTED_SHA256)" >&2
    exit 1
fi

cd "$REPO"
for d in results results_forensics; do
    if [ -e "$d" ]; then
        if [ "${1:-}" = "--force" ]; then
            rm -rf "$d"
        else
            echo "$d/ already exists; rerun with --force to replace it" >&2
            exit 1
        fi
    fi
done
tar -xJf "$ARCHIVE"
echo "unpacked $(find results results_forensics -name '*.jsonl' | wc -l | tr -d ' ') records into $REPO/results and $REPO/results_forensics"
