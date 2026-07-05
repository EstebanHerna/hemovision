.PHONY: install test lint typecheck security clean

install:
	pip install -e ".[dev]"

test:
	pytest tests/ -v --cov=src/hemovision --cov-report=term-missing

lint:
	ruff check src/ tests/

typecheck:
	mypy src/hemovision/

security:
	bandit -r src/hemovision/ -c pyproject.toml

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	rm -rf .mypy_cache .ruff_cache .pytest_cache htmlcov .coverage

all: install lint typecheck security test
