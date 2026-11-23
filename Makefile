.PHONY: install test reference demo train
install:
	python -m pip install -r requirements-core.txt
test:
	python -m unittest discover -s tests -v
reference:
	python -m src.reference_benchmark
demo:
	python scripts/make_demo_data.py
	python -m src.train --data-dir data/demo --output-dir outputs/demo --dataset-label "Synthetic software fixture only"
train:
	python -m src.train --data-dir data/raw --model logistic
