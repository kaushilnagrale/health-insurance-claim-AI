.PHONY: install data train vector-db api dashboard full-pipeline test clean

install:
	pip install -e ".[dev]"
data:
	python scripts/generate_data.py
train:
	python scripts/train_models.py
vector-db:
	python scripts/setup_vector_db.py
api:
	uvicorn src.api.main:app --reload --port 8000
dashboard:
	streamlit run src/dashboard/app.py --server.port 8501
full-pipeline: data train vector-db api
test:
	pytest tests/ -v --cov=src
docker:
	docker-compose up --build
clean:
	rm -rf data/raw/*.csv data/features/*.csv data/chroma_db/ models/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
