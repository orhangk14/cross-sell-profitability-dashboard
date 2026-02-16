.PHONY: setup generate clean-data features model dashboard test all

setup:
	pip install -r requirements.txt

generate:
	python -m src.data_generation.synthetic_data

clean-data:
	python -c "from src.pipeline.orchestrator import Pipeline; Pipeline().run_cleaning()"

features:
	python -c "from src.pipeline.orchestrator import Pipeline; Pipeline().run_features()"

model:
	python -c "from src.pipeline.orchestrator import Pipeline; Pipeline().run_models()"

dashboard:
	streamlit run dashboard/app.py

test:
	pytest tests/ -v --cov=src --cov-report=term-missing

lint:
	flake8 src/ tests/ --max-line-length=120

format:
	black src/ tests/ dashboard/

all: setup generate clean-data features model
	@echo "✅ Full pipeline complete. Run 'make dashboard' to launch."