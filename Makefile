.PHONY: lint
.PHONY: test

lint:
	pylint src/secomml

test:
	pytest tests/

mlflow:
	mlflow ui --backend-store-uri sqlite:///notebooks/mlflow.db
