.PHONY: test lint format examples clean

test:
	pytest

lint:
	ruff check .

format:
	ruff format .

examples:
	python examples/train_xor.py

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".ruff_cache" -exec rm -rf {} +
