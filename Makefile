.PHONY: install test download train clean

install:
	python -m pip install -r requirements.txt

test:
	pytest -q

download:
	python scripts/download_data.py

train:
	python -m src.train --data-dir data/raw --folds 3 --iterations 800

clean:
	python -c "from pathlib import Path; import shutil; [shutil.rmtree(p, ignore_errors=True) for p in [Path('models'), Path('outputs'), Path('submissions')]]"
