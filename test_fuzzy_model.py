"""Check each fuzzy model function directly with known inputs and outputs."""

import unittest

import numpy as np

from fuzzy_model import (
    RULES,
    apply_rules,
    combine_rule_shapes,
    defuzzify,
    fuzzy_score,
    memberships_for,
    score_improvement,
    weighted_average,
)


# Improvement A from the ranking tests. Usefulness is 5, Urgency is 4,
# and the other ten ratings are 3.
RATINGS = {
    "Usefulness": 5,
    "Frequency of use": 3,
    "Ease of use": 3,
    "Problem severity": 3,
    "Fully online": 3,
    "Findability": 3,
    "Trust": 3,
    "Cost reduction": 3,
    "Urgency": 4,
    "Process clarity": 3,
    "Time saved": 3,
    "Guidance": 3,
}


class FuzzyModelTests(unittest.TestCase):
    def test_memberships_for(self):
        # The inputs 1, 3 and 5 are peaks. Inputs 2 and 4 are halfway between them.
        expected_heights = [
            (1.0, 0.0, 0.0),
            (0.5, 0.5, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.5, 0.5),
            (0.0, 0.0, 1.0),
        ]
        for rating, (low, medium, high) in enumerate(expected_heights, start=1):
            with self.subTest(rating=rating):
                self.assertEqual(
                    memberships_for(rating),
                    {"Low": low, "Medium": medium, "High": high},
                )

    def test_apply_rules(self):
        # Give Frequency of use a 4 so its High condition matches by 0.5.
        ratings = RATINGS.copy()
        ratings["Frequency of use"] = 4
        urgency = (("Urgency", "High"),)
        interaction = (("Usefulness", "High"), ("Frequency of use", "High"))
        # Urgency uses 0.5 * (7/11). The AND rule uses min(1, 0.5) * (6/11).
        # Weighting multiplies these by 0.5 and 27/28, respectively.
        cases = [(False, 7 / 22, 3 / 11), (True, 7 / 44, 81 / 308)]
        for use_weights, urgency_strength, interaction_strength in cases:
            with self.subTest(use_criterion_weights=use_weights):
                results = apply_rules(ratings, use_criterion_weights=use_weights)
                self.assertEqual(len(results), 174)
                results_by_rule = {
                    (rule.conditions, rule.priority_level): result
                    for rule, result in zip(RULES, results)
                }
                checks = [(urgency, urgency_strength), (interaction, interaction_strength)]
                for conditions, expected in checks:
                    strength, priority = results_by_rule[conditions, 5]
                    self.assertEqual(priority, 5)
                    self.assertAlmostEqual(strength, expected)

    def test_combine_rule_shapes(self):
        # Two rules clip priority 4. The higher clip wins. Priority 5
        # contributes its own heights where its triangle is taller.
        axis, heights = combine_rule_shapes([(0.25, 4), (0.75, 4), (0.5, 5)])
        self.assertEqual(len(axis), 601)
        self.assertEqual(len(heights), 601)
        checkpoints = [(3, 0), (4, 0.75), (4.25, 0.75), (4.75, 0.5), (5, 0.5), (6, 0)]
        for position, expected_height in checkpoints:
            index = int(position * 100)
            with self.subTest(priority=position):
                self.assertAlmostEqual(axis[index], position)
                self.assertAlmostEqual(heights[index], expected_height)

    def test_defuzzify(self):
        # This triangle has corners at (0, 0), (1, 1) and (3, 0).
        # Its center has x-coordinate (0 + 1 + 3) / 3.
        axis = np.array([0.0, 1.0, 3.0])
        heights = np.array([0.0, 1.0, 0.0])
        self.assertAlmostEqual(defuzzify(axis, heights), 4 / 3)

    def test_weighted_average(self):
        # Start from 3 for all 110 criterion points. Urgency adds 7 points,
        # and Usefulness adds 28 because its rating is 2 above 3.
        expected = (3 * 110 + 7 + 28) / 110
        self.assertAlmostEqual(weighted_average(RATINGS), expected)

    def test_fuzzy_score(self):
        # Expected center from Tom's vote counts and the clipped triangles.
        self.assertAlmostEqual(fuzzy_score(RATINGS), 3.619200, delta=0.0001)

    def test_fuzzy_score_with_criterion_weights(self):
        # Expected center after applying Tom's criterion weights.
        score = fuzzy_score(RATINGS, use_criterion_weights=True)
        self.assertAlmostEqual(score, 3.658010, delta=0.0001)

    def test_score_improvement(self):
        scores = score_improvement(RATINGS)
        rounded_scores = {method: round(score, 3) for method, score in scores.items()}
        self.assertEqual(
            rounded_scores,
            {"Average": 3.250, "Weighted average": 3.318,
             "Fuzzy": 3.619, "Weighted fuzzy": 3.658},
        )
