# Urban Computing | Prioritizing public service improvements

Assaf Cohen, Anouk Martinez and Tom Marti

Can fuzzy rules reproduce residents’ priorities more closely than simply averaging their ratings? We compared four methods using the same ratings for each proposed improvement.

## How the code evolved

| Version | What it does |
| --- | --- |
| [Original engine and tests](https://github.com/assafcohen4/UrbanComputing/tree/v1-assaf) | Tom extracted rules and criterion weights separately. Assaf embedded the results in the original Python engine used for testing and the initial evaluation. |
| [Combined notebook](UC_Prioritization.ipynb) | Tom automated extraction from the first survey, read Anouk’s evaluation survey and compared the four rankings with participants’ own choices. |

[Compare the two versions](https://github.com/assafcohen4/UrbanComputing/compare/v1-assaf...v2-tom)

Both commits were reconstructed from saved project files. The dates record the imports. We checked the refactor against the original engine using the study data. All 174 rules, 12 criterion weights, 192 scores at ranking precision and 32 ranked lists matched.

## Try the original engine without survey data

The [original scoring tests](https://github.com/assafcohen4/UrbanComputing/blob/v1-assaf/test_fuzzy_model.py) and [ranking tests](https://github.com/assafcohen4/UrbanComputing/blob/v1-assaf/test_ranker.py) use fictional examples. To run them in a separate folder from a clone of this repository, use

```sh
git worktree add --detach ../UrbanComputing-example v1-assaf
cd ../UrbanComputing-example
python -m pip install -r requirements.txt
python -m unittest -v
python urban_fuzzy_ranker.py
```

## Run the combined notebook with authorized data

The public repository omits individual survey responses and saved notebook outputs. Running the full analysis requires the two original survey exports or equivalent files with matching question headings and column order.

From the main project folder, place the exports at `data/rule_survey_answers.csv` and `data/test_survey_answers.csv`.
With Python 3.13 and [uv](https://docs.astral.sh/uv/) installed, run

```sh
uv sync
uv run --with jupyterlab jupyter lab UC_Prioritization.ipynb
```

Choose **Run All Cells**. The notebook first computes the rules and weights, then ranks improvements separately for each participant. It uses participants’ direct rankings only for evaluation. Clear notebook outputs before sharing any changes.
