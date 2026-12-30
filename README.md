# Urban Computing | Original fuzzy ranking engine

Assaf Cohen, Anouk Martinez and Tom Marti

This version contains the original Python engine and its scoring and ranking tests.
Tom extracted rule support and criterion weights from the first survey in a separate analysis.
Assaf incorporated the results into [fuzzy_model.py](fuzzy_model.py).
The engine was used in the initial evaluation and later served as the reference for checking the automatic extraction.

## Run the example and tests

From the project folder, using a Python environment of your choice, run

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python urban_fuzzy_ranker.py
```

[The example CSV](data/example_ratings.csv) contains fictional ratings for Alice and Ben.
The ranking code scores each improvement with the arithmetic mean and Mamdani inference, each with and without criterion weights.
The participant's own rank is kept separate from the scoring inputs.

## About the history

This commit was reconstructed from a saved copy of the project. Its date records the import.
The public version omits survey data files and saved notebook outputs.
