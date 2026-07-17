#!/usr/bin/env bash

set -e

echo "Running Batch 05 tests..."

python -m pytest -q

echo
echo "Batch 05 completed successfully."
