"""Black-box checks of the four scores and ranks shown by the notebook."""

import unittest
from csv import DictReader
from io import StringIO

from urban_fuzzy_ranker import rank_improvements


# A and C give Usefulness a 5. B gives Guidance a 5. All three give
# Urgency a 4 and every other criterion a 3.
TEST_CSV = """participant,improvement,Urgency,Frequency of use,Usefulness,Problem severity,Time saved,Ease of use,Findability,Process clarity,Cost reduction,Trust,Guidance,Fully online
P01,A,4,3,5,3,3,3,3,3,3,3,3,3
P01,B,4,3,3,3,3,3,3,3,3,3,5,3
P01,C,4,3,5,3,3,3,3,3,3,3,3,3
"""


class RankingTests(unittest.TestCase):
    def setUp(self):
        survey_rows = list(DictReader(StringIO(TEST_CSV)))
        self.rankings = rank_improvements(survey_rows)

    def results_for(self, method):
        # The notebook displays each result as improvement, rank and score.
        return [
            (row["improvement"], row["rank"], round(row["score"], 3))
            for row in self.rankings
            if row["method"] == method
        ]

    def test_average(self):
        # Each row has a total of 39 points across 12 criteria.
        self.assertEqual(
            self.results_for("Average"),
            [("A", 1, 3.250), ("B", 1, 3.250), ("C", 1, 3.250)],
        )

    def test_weighted_average(self):
        # Tom's criterion points sum to 110. Start with a rating of 3
        # everywhere. Urgency adds 7 weighted points. The rating of 5
        # adds 2 * 14 for Usefulness or 2 * 3 for Guidance.
        self.assertEqual(
            self.results_for("Weighted average"),
            [("A", 1, 3.318), ("C", 1, 3.318), ("B", 3, 3.118)],
        )

    def test_fuzzy(self):
        # Calculated separately from Tom's vote counts and the five clipped
        # triangles. A's highest clip is 9/11 at priority 5.
        self.assertEqual(
            self.results_for("Fuzzy"),
            [("A", 1, 3.619), ("C", 1, 3.619), ("B", 3, 3.520)],
        )

    def test_weighted_fuzzy(self):
        # Repeat the centroid calculation with criterion weights applied to
        # the rule strengths. B's clip at priority 5 becomes 18/77.
        self.assertEqual(
            self.results_for("Weighted fuzzy"),
            [("A", 1, 3.658), ("C", 1, 3.658), ("B", 3, 3.308)],
        )
