.PHONY: install test lint typecheck security clean synthetic train demo api all

install:
	pip install -e ".[all,dev]"

test:
	pytest tests/ -v --cov=src/hemovision --cov-report=term-missing

lint:
	ruff check src/ tests/

typecheck:
	mypy src/hemovision/

security:
	bandit -r src/hemovision/ -c pyproject.toml

synthetic:
	python scripts/generate_synthetic_series.py

train:
	python -m hemovision.training.train_baseline

demo:
	streamlit run app/streamlit_app.py

api:
	uvicorn hemovision.api.main:app --reload

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	rm -rf .mypy_cache .ruff_cache .pytest_cache htmlcov .coverage

all: install lint typecheck security test
