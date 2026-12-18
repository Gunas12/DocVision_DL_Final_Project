.PHONY: demo setup test lint data data-docbank reproduce freeze docker report slides leftovers

demo:
	streamlit run src/docvision/serve/ui.py

setup:
	python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt pytest ruff

test:
	pytest -q

lint:
	ruff check src tests scripts

data:
	python scripts/download_data.py

data-docbank:
	python scripts/download_data.py --docbank-txt

# Run on the machine that trained the models, then commit requirements.txt.
freeze:
	pip freeze --exclude-editable > requirements.txt

docker:
	docker compose up --build

leftovers:
	python scripts/check_template_leftovers.py

report:
	cd report && latexmk -pdf report.tex

slides:
	python presentation/assemble.py && cd presentation && latexmk -pdf main.tex

# scripts/reproduce.sh is owned by user#4.
reproduce:
	bash scripts/reproduce.sh