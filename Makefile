.PHONY: setup install download clean-data feature-eng eda train cluster report dashboard run-all docker-up docker-down

setup:
	python3.11 -m venv venv
	./venv/bin/pip install --upgrade pip
	./venv/bin/pip install -r requirements.txt

install: setup

download:
	./venv/bin/python src/part01_data_preparation/download_data.py

clean-data:
	./venv/bin/python src/part01_data_preparation/clean_data.py

feature-eng:
	./venv/bin/python src/part01_data_preparation/feature_engineering.py

eda:
	./venv/bin/python src/part02_eda/eda_analysis.py

train-classification:
	./venv/bin/python src/part03_classification/classification_models.py

train-clustering:
	./venv/bin/python src/part04_clustering/clustering_models.py

report:
	./venv/bin/python src/part06_dashboard/generate_pdf_report.py

dashboard:
	./venv/bin/python src/part06_dashboard/dashboard_app.py

docker-up:
	docker-compose up -d

docker-down:
	docker-compose down

run-all: download clean-data feature-eng eda train-classification train-clustering report
	@echo "All batch pipeline components completed! Report generated in outputs/reports/"
