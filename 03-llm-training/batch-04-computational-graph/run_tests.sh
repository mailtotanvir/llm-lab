#!/usr/bin/env bash

set -e

echo "Running Batch 04 tests..."

python -m pytest -q

echo
echo "Batch 04 completed successfully."
