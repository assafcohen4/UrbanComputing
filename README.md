# Urban Computing | Original fuzzy ranking engine

Assaf Cohen, Anouk Martinez and Tom Marti

## Which data did we use in the paper?

We used participants’ ratings from the evaluation survey. The private evaluation package includes these ratings in `data/prepared_ratings.csv`. We keep this file off GitHub to protect participants’ privacy.

**The only CSV on GitHub, [example_ratings.csv](data/example_ratings.csv), contains fictional ratings for Alice and Ben.** You can use it to try the engine, but it cannot reproduce the rankings reported in the paper.

## About the engine

This version contains the original Python engine and its scoring and ranking tests.
Tom extracted rule support and criterion weights from the first survey in a separate analysis.
Assaf incorporated the results into [fuzzy_model.py](fuzzy_model.py).
The engine was used in the initial evaluation and later served as the reference for checking the automatic extraction.

## Run the notebook

Open [urban_computing.ipynb](urban_computing.ipynb) in Jupyter or VS Code. Select a Python kernel with the dependencies in [requirements.txt](requirements.txt) installed and run the cell.

The notebook uses `data/prepared_ratings.csv` when available. Otherwise it uses `data/example_ratings.csv`. The first line of output tells you which file it used.

Keep the survey file private. Clear notebook outputs before sharing because the results include individual rankings.

## Run the example and tests from a terminal

From the project folder, using a Python environment of your choice, run

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python urban_fuzzy_ranker.py
```

The last command always runs the example. To run the survey from the private package, use `python urban_fuzzy_ranker.py data/prepared_ratings.csv`.

The ranking code scores each improvement with the arithmetic mean and Mamdani inference, each with and without criterion weights.
The participant's own rank is kept separate from the scoring inputs.

## About the history

The original commit was reconstructed from a saved copy of the project. Its date records the import.
