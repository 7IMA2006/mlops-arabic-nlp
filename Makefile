PYTHONPATH := src
export PYTHONPATH

.PHONY: setup train serve test monitor

setup:
	pip install -r requirements.txt

train:
	python -m egyptian_nlp.train

serve:
	uvicorn egyptian_nlp.serve:app --host 0.0.0.0 --port 8000

monitor:
	python scripts/monitor.py --current $(CSV)

test:
	pytest tests/ -q
