"""Read the survey ratings and make four priority lists for each participant."""

import csv
import sys
from collections import defaultdict
from pathlib import Path

from fuzzy_model import CRITERION_WEIGHTS, score_improvement


DATA_DIR = Path(__file__).resolve().parent / "data"


def read_csv(path):
    """Read a participant ratings CSV as a list of rows."""
    with Path(path).open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def read_survey_row(row, line):
    """Get the participant, improvement, and 12 numeric ratings from one CSV row."""
    if None in row:
        raise ValueError(f"Row {line} has more values than column headings.")
    participant = (row.get("participant") or "").strip()
    improvement = (row.get("improvement") or "").strip()
    if not participant or not improvement:
        raise ValueError(f"Row {line} needs both a participant and an improvement.")

    ratings = {}
    for criterion in CRITERION_WEIGHTS:
        value = (row.get(criterion) or "").strip()
        if value not in ("1", "2", "3", "4", "5"):
            raise ValueError(f"Row {line}, {criterion}: expected a whole number from 1 to 5.")
        ratings[criterion] = int(value)
    return participant, improvement, ratings


def rank_improvements(survey_rows):
    """Score each improvement, then sort each participant's four lists."""
    if not survey_rows:
        raise ValueError("The ratings file is empty. Use data/example_ratings.csv as a template.")

    # 1. Score each row. For example, scores_by_group["Alice", "Fuzzy"] might hold
    # {"Save unfinished forms": 3.779, "Track submitted requests": 3.608}.
    scores_by_group = defaultdict(dict)
    for line, row in enumerate(survey_rows, start=2):  # Line 1 holds the column headings.
        participant, improvement, ratings = read_survey_row(row, line)
        for method, score in score_improvement(ratings).items():
            scores = scores_by_group[participant, method]
            if improvement in scores:
                raise ValueError(f"Row {line} repeats {improvement!r} for {participant!r}.")
            scores[improvement] = round(score, 12)

    # 2. Put the highest score first in each group.
    rankings = []
    for (participant, method), scores in scores_by_group.items():
        highest_first = sorted(scores, key=scores.get, reverse=True)
        previous_score = None
        for position, name in enumerate(highest_first, start=1):
            score = scores[name]
            if score != previous_score:
                rank = position  # Two equal scores share a rank, e.g. 1, 1, 3.
            rankings.append({
                "participant": participant,
                "method": method,
                "rank": rank,
                "improvement": name,
                "score": score,
            })
            previous_score = score
    return rankings


def print_rankings(rankings):
    previous_group = None
    for row in rankings:
        group = (row["participant"], row["method"])
        if group != previous_group:
            print(f"\n{row['participant']} | {row['method']}")
            previous_group = group
        print(f"  {row['rank']}. {row['improvement']} ({row['score']:.3f} / 5)")


def save_rankings(rankings, output):
    output.parent.mkdir(exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rankings[0].keys())
        writer.writeheader()
        writer.writerows(rankings)


def main():
    if len(sys.argv) > 2:
        sys.exit('Usage: python urban_fuzzy_ranker.py "path to ratings.csv"')
    source = Path(sys.argv[1]) if len(sys.argv) == 2 else DATA_DIR / "example_ratings.csv"

    survey_rows = read_csv(source)
    rankings = rank_improvements(survey_rows)
    print_rankings(rankings)

    output_dir = DATA_DIR.parent / "outputs"
    ranking_file = output_dir / f"{source.stem}_rankings.csv"
    save_rankings(rankings, ranking_file)
    print(f"\nSaved {ranking_file}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(str(error))
