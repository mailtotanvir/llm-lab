#!/usr/bin/env bash

set -e

echo "Running Batch 02 Tests..."

pytest -q

echo
echo "All Batch 02 tests passed."
