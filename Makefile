PYTHON ?= python3
NOTEBOOK ?= notebooks/analysis.ipynb

.PHONY: install data analysis notebook figures clean

install:
	$(PYTHON) -m pip install -r requirements.txt

data:
	$(PYTHON) scripts/download_data.py

notebook: data
	$(PYTHON) -m jupyter nbconvert --to notebook --execute --inplace $(NOTEBOOK) --ExecutePreprocessor.timeout=1200

analysis: notebook

figures: notebook

clean:
	rm -rf src/__pycache__ scripts/__pycache__ .ipynb_checkpoints notebooks/.ipynb_checkpoints
