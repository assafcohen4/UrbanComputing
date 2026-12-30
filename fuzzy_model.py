"""Score one proposed website improvement using one person's 12 ratings.

Start with fuzzy_score() to follow the same three steps as Fuzzy Love.
score_improvement() runs all four methods on those same ratings.
Tom's rules and criterion weights are written directly in this file.
"""

from dataclasses import dataclass
from statistics import mean

import numpy as np
import skfuzzy as fuzz


# Each Rule describes one "if ... then ..." statement from Tom's survey.
# For example, Rule((("Urgency", "High"),), 5, 7 / 11) says that High urgency
# suggests Very high priority (level 5). Seven of the 11 voters chose it.
@dataclass
class Rule:
    """The conditions, priority level, and survey support for one rule."""

    conditions: tuple    # One or two (criterion, level) pairs
    priority_level: int  # The peak of the output triangle, from 1 to 5
    support: float       # The fraction of voters who chose this priority


# Points from Tom's top-four question divided by the highest total (14).
CRITERION_WEIGHTS = {
    "Usefulness": 14 / 14,
    "Frequency of use": 13 / 14,
    "Ease of use": 13 / 14,
    "Problem severity": 12 / 14,
    "Fully online": 10 / 14,
    "Findability": 10 / 14,
    "Trust": 9 / 14,
    "Cost reduction": 8 / 14,
    "Urgency": 7 / 14,
    "Process clarity": 6 / 14,
    "Time saved": 5 / 14,
    "Guidance": 3 / 14,
}


# Each triangle is [left edge, peak, right edge].
RATING_SCALE = np.array([1, 2, 3, 4, 5])
INPUT_SHAPES = {
    "Low":    fuzz.trimf(RATING_SCALE, [1, 1, 3]),
    "Medium": fuzz.trimf(RATING_SCALE, [1, 3, 5]),
    "High":   fuzz.trimf(RATING_SCALE, [3, 5, 5]),
}

# The five priority triangles peak at 1, 2, 3, 4 and 5.
# The extra unit at each end leaves room for the whole first and last triangle.
PRIORITY_SCALE = np.linspace(0, 6, 601)
OUTPUT_SHAPES = {
    peak: fuzz.trimf(PRIORITY_SCALE, [peak - 1, peak, peak + 1])
    for peak in range(1, 6)
}


# Every function below uses the same example. Alice rated "Save unfinished
# forms" in the example survey. The ranker passes her ratings as numbers.
#
# ratings = {
#     "Usefulness": 5, "Frequency of use": 4, "Ease of use": 4,
#     "Problem severity": 4, "Fully online": 4, "Findability": 2,
#     "Trust": 3, "Cost reduction": 3, "Urgency": 4, "Process clarity": 2,
#     "Time saved": 5, "Guidance": 2,
# }


# This function takes all 12 ratings and returns one fuzzy priority score.
# First, apply_rules() uses the input triangles to calculate the strengths of
# Tom's rules. Then combine_rule_shapes() uses those strengths to clip and
# combine the priority triangles. Finally, defuzzify() finds the combined
# shape's center of gravity.
#
# fuzzy_score(ratings) returns about 3.779 for Alice.
# fuzzy_score(ratings, use_criterion_weights=True) returns about 3.929.
def fuzzy_score(ratings, use_criterion_weights=False):
    """Turn one improvement's ratings into one Mamdani priority score."""
    rule_results = apply_rules(ratings, use_criterion_weights)
    priority_axis, combined_heights = combine_rule_shapes(rule_results)
    return defuzzify(priority_axis, combined_heights)


# This function takes one number from the ratings dictionary.
# At Alice's Urgency rating of 4, the Low triangle has height 0, the Medium
# triangle is halfway down, and the High triangle is halfway up.
# fuzz.interp_membership() reads the height of each triangle at that rating.
#
# memberships_for(ratings["Urgency"]) returns
# {"Low": 0.0, "Medium": 0.5, "High": 0.5}.
def memberships_for(rating):
    """Turn a rating such as 4 into {"Low": 0, "Medium": 0.5, "High": 0.5}."""
    degrees = {}
    for level, triangle in INPUT_SHAPES.items():
        degrees[level] = float(fuzz.interp_membership(RATING_SCALE, triangle, rating))
    return degrees


# This function takes Alice's 12 ratings and uses memberships_for() on each.
# For a rule with one condition, use that condition's membership as the match.
# For a rule with two conditions joined by AND, take the smaller membership.
# Multiply the match by the rule's survey support to get its strength.
#
# In Alice's example, "High urgency suggests Very high priority" has a match
# of 0.5 and support of 7/11. Its strength is 0.5 * (7/11), about 0.318.
# apply_rules(ratings) returns 174 pairs, one per rule. At index 8 the pair
# is about (0.318, 5). That means clip the level 5 triangle at height 0.318.
#
# For "High usefulness AND High frequency of use", Alice's matches are 1.0
# and 0.5. This rule takes 0.5 and applies its support of 6/11, giving
# about (0.273, 5). Several rules can suggest the same priority level.
#
# With use_criterion_weights=True, multiply again by the criterion's weight,
# or the average weight of the two criteria in an AND rule. Urgency's weight
# is 0.5, so the same rule's pair is about (0.159, 5).
def apply_rules(ratings, use_criterion_weights=False):
    """Return a (strength, priority_level) pair for each of Tom's rules."""
    degrees = {name: memberships_for(rating) for name, rating in ratings.items()}

    rule_results = []
    for rule in RULES:
        matches = [degrees[name][level] for name, level in rule.conditions]
        strength = min(matches) * rule.support

        if use_criterion_weights:
            strength *= mean(CRITERION_WEIGHTS[name] for name, level in rule.conditions)

        rule_results.append((strength, rule.priority_level))
    return rule_results


# This function takes the list of (strength, priority_level) pairs.
# For each pair, np.minimum() caps the triangle's height at the rule strength.
# Then np.maximum() keeps the highest height from all the clipped triangles
# at each position. Together those heights describe one combined shape.
#
# Alice's unweighted pairs include (0.318..., 5) from High urgency and
# (0.818..., 5) from High usefulness. Both use the level 5 triangle. At its
# peak, the combined shape reaches about 0.818 because that clip is taller.
#
# combine_rule_shapes(apply_rules(ratings)) returns two arrays with 601 entries
# each. priority_axis contains the x-positions [0.00, 0.01, ..., 6.00].
# combined_heights contains the height at each of those positions. For example,
# priority_axis[500] is 5.0 and combined_heights[500] is about 0.818.
def combine_rule_shapes(rule_results):
    """Clip each priority triangle, then keep the greatest height at each point."""
    combined_heights = np.zeros_like(PRIORITY_SCALE)
    for strength, priority_level in rule_results:
        triangle = OUTPUT_SHAPES[priority_level]
        rule_heights = np.minimum(triangle, strength)
        combined_heights = np.maximum(combined_heights, rule_heights)
    return PRIORITY_SCALE.copy(), combined_heights


# This function takes both arrays from combine_rule_shapes(). Together they
# describe the area under the combined curve. fuzz.centroid() finds the
# x-position where that filled-in shape would balance.
#
# For Alice, defuzzify(priority_axis, combined_heights) returns one number,
# about 3.779, when the arrays come from the unweighted rules.
def defuzzify(priority_axis, combined_heights):
    """The center of gravity of the combined shape is the final priority score."""
    return float(fuzz.centroid(priority_axis, combined_heights))


# This function takes Alice's 12 ratings and returns one weighted average.
# Multiply each rating by its criterion weight, add those products, and
# divide by the sum of the weights. Usefulness contributes 5 * 1.0 = 5.0,
# and Urgency contributes 4 * 0.5 = 2.0.
#
# For all 12 ratings, the weighted total is about 28.857 and the weights sum
# to about 7.857, so weighted_average(ratings) returns about 3.673.
def weighted_average(ratings):
    weighted_total = sum(rating * CRITERION_WEIGHTS[name] for name, rating in ratings.items())
    return weighted_total / sum(CRITERION_WEIGHTS.values())


# The ranker calls this function once for each person's ratings of one
# improvement. It gives the same 12 ratings to all four scoring methods.
# The plain average is 42 / 12 = 3.5. The other scores come from the functions
# above. The ranker later uses each score to sort that method's list.
#
# score_improvement(ratings) returns a dictionary like this, rounded for reading.
# {"Average": 3.500, "Weighted average": 3.673,
#  "Fuzzy": 3.779, "Weighted fuzzy": 3.929}
def score_improvement(ratings):
    """Return four scores for one improvement using the same ratings."""
    return {
        "Average": mean(ratings.values()),
        "Weighted average": weighted_average(ratings),
        "Fuzzy": fuzzy_score(ratings),
        "Weighted fuzzy": fuzzy_score(ratings, use_criterion_weights=True),
    }


# Tom's survey rules. Each Rule holds its conditions, priority level,
# and support (votes for that outcome divided by all 11 votes for the question).
# Priority levels are 1 Very low, 2 Low, 3 Medium, 4 High, and 5 Very high.
RULES = [
    # Urgency
    Rule((("Urgency", "Low"),), 1, 4 / 11),
    Rule((("Urgency", "Low"),), 2, 3 / 11),
    Rule((("Urgency", "Low"),), 3, 4 / 11),
    Rule((("Urgency", "Medium"),), 2, 3 / 11),
    Rule((("Urgency", "Medium"),), 3, 3 / 11),
    Rule((("Urgency", "Medium"),), 4, 5 / 11),
    Rule((("Urgency", "High"),), 2, 1 / 11),
    Rule((("Urgency", "High"),), 4, 3 / 11),
    Rule((("Urgency", "High"),), 5, 7 / 11),

    # Frequency of use
    Rule((("Frequency of use", "Low"),), 1, 4 / 11),
    Rule((("Frequency of use", "Low"),), 2, 5 / 11),
    Rule((("Frequency of use", "Low"),), 3, 1 / 11),
    Rule((("Frequency of use", "Low"),), 4, 1 / 11),
    Rule((("Frequency of use", "Medium"),), 2, 4 / 11),
    Rule((("Frequency of use", "Medium"),), 3, 6 / 11),
    Rule((("Frequency of use", "Medium"),), 4, 1 / 11),
    Rule((("Frequency of use", "High"),), 2, 1 / 11),
    Rule((("Frequency of use", "High"),), 3, 2 / 11),
    Rule((("Frequency of use", "High"),), 4, 6 / 11),
    Rule((("Frequency of use", "High"),), 5, 2 / 11),

    # Usefulness
    Rule((("Usefulness", "Low"),), 1, 2 / 11),
    Rule((("Usefulness", "Low"),), 2, 2 / 11),
    Rule((("Usefulness", "Low"),), 3, 5 / 11),
    Rule((("Usefulness", "Low"),), 4, 1 / 11),
    Rule((("Usefulness", "Low"),), 5, 1 / 11),
    Rule((("Usefulness", "Medium"),), 1, 1 / 11),
    Rule((("Usefulness", "Medium"),), 3, 2 / 11),
    Rule((("Usefulness", "Medium"),), 4, 7 / 11),
    Rule((("Usefulness", "Medium"),), 5, 1 / 11),
    Rule((("Usefulness", "High"),), 4, 2 / 11),
    Rule((("Usefulness", "High"),), 5, 9 / 11),

    # Problem severity
    Rule((("Problem severity", "Low"),), 1, 2 / 11),
    Rule((("Problem severity", "Low"),), 2, 2 / 11),
    Rule((("Problem severity", "Low"),), 3, 5 / 11),
    Rule((("Problem severity", "Low"),), 4, 2 / 11),
    Rule((("Problem severity", "Medium"),), 2, 1 / 11),
    Rule((("Problem severity", "Medium"),), 3, 3 / 11),
    Rule((("Problem severity", "Medium"),), 4, 6 / 11),
    Rule((("Problem severity", "Medium"),), 5, 1 / 11),
    Rule((("Problem severity", "High"),), 3, 1 / 11),
    Rule((("Problem severity", "High"),), 5, 10 / 11),

    # Time saved
    Rule((("Time saved", "Low"),), 1, 3 / 11),
    Rule((("Time saved", "Low"),), 2, 3 / 11),
    Rule((("Time saved", "Low"),), 3, 1 / 11),
    Rule((("Time saved", "Low"),), 4, 3 / 11),
    Rule((("Time saved", "Low"),), 5, 1 / 11),
    Rule((("Time saved", "Medium"),), 1, 1 / 11),
    Rule((("Time saved", "Medium"),), 3, 4 / 11),
    Rule((("Time saved", "Medium"),), 4, 4 / 11),
    Rule((("Time saved", "Medium"),), 5, 2 / 11),
    Rule((("Time saved", "High"),), 3, 1 / 11),
    Rule((("Time saved", "High"),), 4, 3 / 11),
    Rule((("Time saved", "High"),), 5, 7 / 11),

    # Ease of use
    Rule((("Ease of use", "Low"),), 1, 3 / 11),
    Rule((("Ease of use", "Low"),), 2, 2 / 11),
    Rule((("Ease of use", "Low"),), 3, 3 / 11),
    Rule((("Ease of use", "Low"),), 4, 3 / 11),
    Rule((("Ease of use", "Medium"),), 2, 1 / 11),
    Rule((("Ease of use", "Medium"),), 3, 4 / 11),
    Rule((("Ease of use", "Medium"),), 4, 4 / 11),
    Rule((("Ease of use", "Medium"),), 5, 2 / 11),
    Rule((("Ease of use", "High"),), 3, 1 / 11),
    Rule((("Ease of use", "High"),), 4, 3 / 11),
    Rule((("Ease of use", "High"),), 5, 7 / 11),

    # Findability
    Rule((("Findability", "Low"),), 1, 2 / 11),
    Rule((("Findability", "Low"),), 2, 1 / 11),
    Rule((("Findability", "Low"),), 3, 4 / 11),
    Rule((("Findability", "Low"),), 4, 2 / 11),
    Rule((("Findability", "Low"),), 5, 2 / 11),
    Rule((("Findability", "Medium"),), 2, 1 / 11),
    Rule((("Findability", "Medium"),), 3, 2 / 11),
    Rule((("Findability", "Medium"),), 4, 5 / 11),
    Rule((("Findability", "Medium"),), 5, 3 / 11),
    Rule((("Findability", "High"),), 3, 2 / 11),
    Rule((("Findability", "High"),), 4, 1 / 11),
    Rule((("Findability", "High"),), 5, 8 / 11),

    # Process clarity
    Rule((("Process clarity", "Low"),), 1, 2 / 11),
    Rule((("Process clarity", "Low"),), 2, 1 / 11),
    Rule((("Process clarity", "Low"),), 3, 7 / 11),
    Rule((("Process clarity", "Low"),), 4, 1 / 11),
    Rule((("Process clarity", "Medium"),), 1, 1 / 11),
    Rule((("Process clarity", "Medium"),), 2, 1 / 11),
    Rule((("Process clarity", "Medium"),), 3, 4 / 11),
    Rule((("Process clarity", "Medium"),), 4, 4 / 11),
    Rule((("Process clarity", "Medium"),), 5, 1 / 11),
    Rule((("Process clarity", "High"),), 2, 1 / 11),
    Rule((("Process clarity", "High"),), 3, 3 / 11),
    Rule((("Process clarity", "High"),), 4, 3 / 11),
    Rule((("Process clarity", "High"),), 5, 4 / 11),

    # Cost reduction
    Rule((("Cost reduction", "Low"),), 1, 1 / 11),
    Rule((("Cost reduction", "Low"),), 2, 1 / 11),
    Rule((("Cost reduction", "Low"),), 3, 5 / 11),
    Rule((("Cost reduction", "Low"),), 4, 2 / 11),
    Rule((("Cost reduction", "Low"),), 5, 2 / 11),
    Rule((("Cost reduction", "Medium"),), 3, 2 / 11),
    Rule((("Cost reduction", "Medium"),), 4, 7 / 11),
    Rule((("Cost reduction", "Medium"),), 5, 2 / 11),
    Rule((("Cost reduction", "High"),), 4, 3 / 11),
    Rule((("Cost reduction", "High"),), 5, 8 / 11),

    # Trust
    Rule((("Trust", "Low"),), 2, 3 / 11),
    Rule((("Trust", "Low"),), 3, 3 / 11),
    Rule((("Trust", "Low"),), 4, 3 / 11),
    Rule((("Trust", "Low"),), 5, 2 / 11),
    Rule((("Trust", "Medium"),), 3, 2 / 11),
    Rule((("Trust", "Medium"),), 4, 5 / 11),
    Rule((("Trust", "Medium"),), 5, 4 / 11),
    Rule((("Trust", "High"),), 4, 3 / 11),
    Rule((("Trust", "High"),), 5, 8 / 11),

    # Guidance
    Rule((("Guidance", "Low"),), 1, 3 / 11),
    Rule((("Guidance", "Low"),), 2, 3 / 11),
    Rule((("Guidance", "Low"),), 3, 3 / 11),
    Rule((("Guidance", "Low"),), 4, 2 / 11),
    Rule((("Guidance", "Medium"),), 2, 3 / 11),
    Rule((("Guidance", "Medium"),), 3, 3 / 11),
    Rule((("Guidance", "Medium"),), 4, 4 / 11),
    Rule((("Guidance", "Medium"),), 5, 1 / 11),
    Rule((("Guidance", "High"),), 3, 3 / 11),
    Rule((("Guidance", "High"),), 4, 2 / 11),
    Rule((("Guidance", "High"),), 5, 6 / 11),

    # Fully online
    Rule((("Fully online", "Low"),), 1, 2 / 11),
    Rule((("Fully online", "Low"),), 2, 2 / 11),
    Rule((("Fully online", "Low"),), 3, 4 / 11),
    Rule((("Fully online", "Low"),), 4, 3 / 11),
    Rule((("Fully online", "Medium"),), 1, 1 / 11),
    Rule((("Fully online", "Medium"),), 2, 1 / 11),
    Rule((("Fully online", "Medium"),), 3, 4 / 11),
    Rule((("Fully online", "Medium"),), 4, 2 / 11),
    Rule((("Fully online", "Medium"),), 5, 3 / 11),
    Rule((("Fully online", "High"),), 3, 2 / 11),
    Rule((("Fully online", "High"),), 4, 2 / 11),
    Rule((("Fully online", "High"),), 5, 7 / 11),

    # Problem severity AND Frequency of use
    Rule((("Problem severity", "High"), ("Frequency of use", "Low")), 2, 3 / 11),
    Rule((("Problem severity", "High"), ("Frequency of use", "Low")), 3, 3 / 11),
    Rule((("Problem severity", "High"), ("Frequency of use", "Low")), 4, 2 / 11),
    Rule((("Problem severity", "High"), ("Frequency of use", "Low")), 5, 3 / 11),
    Rule((("Problem severity", "High"), ("Frequency of use", "Medium")), 3, 3 / 11),
    Rule((("Problem severity", "High"), ("Frequency of use", "Medium")), 4, 4 / 11),
    Rule((("Problem severity", "High"), ("Frequency of use", "Medium")), 5, 4 / 11),
    Rule((("Problem severity", "High"), ("Frequency of use", "High")), 4, 2 / 11),
    Rule((("Problem severity", "High"), ("Frequency of use", "High")), 5, 9 / 11),

    # Urgency AND Frequency of use
    Rule((("Urgency", "High"), ("Frequency of use", "Low")), 1, 1 / 11),
    Rule((("Urgency", "High"), ("Frequency of use", "Low")), 2, 2 / 11),
    Rule((("Urgency", "High"), ("Frequency of use", "Low")), 3, 5 / 11),
    Rule((("Urgency", "High"), ("Frequency of use", "Low")), 4, 1 / 11),
    Rule((("Urgency", "High"), ("Frequency of use", "Low")), 5, 2 / 11),
    Rule((("Urgency", "High"), ("Frequency of use", "Medium")), 2, 1 / 11),
    Rule((("Urgency", "High"), ("Frequency of use", "Medium")), 3, 4 / 11),
    Rule((("Urgency", "High"), ("Frequency of use", "Medium")), 4, 4 / 11),
    Rule((("Urgency", "High"), ("Frequency of use", "Medium")), 5, 2 / 11),
    Rule((("Urgency", "High"), ("Frequency of use", "High")), 3, 1 / 11),
    Rule((("Urgency", "High"), ("Frequency of use", "High")), 4, 4 / 11),
    Rule((("Urgency", "High"), ("Frequency of use", "High")), 5, 6 / 11),

    # Usefulness AND Frequency of use
    Rule((("Usefulness", "High"), ("Frequency of use", "Low")), 1, 1 / 11),
    Rule((("Usefulness", "High"), ("Frequency of use", "Low")), 2, 3 / 11),
    Rule((("Usefulness", "High"), ("Frequency of use", "Low")), 3, 3 / 11),
    Rule((("Usefulness", "High"), ("Frequency of use", "Low")), 4, 3 / 11),
    Rule((("Usefulness", "High"), ("Frequency of use", "Low")), 5, 1 / 11),
    Rule((("Usefulness", "High"), ("Frequency of use", "Medium")), 2, 1 / 11),
    Rule((("Usefulness", "High"), ("Frequency of use", "Medium")), 3, 3 / 11),
    Rule((("Usefulness", "High"), ("Frequency of use", "Medium")), 4, 5 / 11),
    Rule((("Usefulness", "High"), ("Frequency of use", "Medium")), 5, 2 / 11),
    Rule((("Usefulness", "High"), ("Frequency of use", "High")), 3, 2 / 11),
    Rule((("Usefulness", "High"), ("Frequency of use", "High")), 4, 3 / 11),
    Rule((("Usefulness", "High"), ("Frequency of use", "High")), 5, 6 / 11),

    # Frequency of use AND Ease of use
    Rule((("Frequency of use", "High"), ("Ease of use", "Low")), 1, 1 / 11),
    Rule((("Frequency of use", "High"), ("Ease of use", "Low")), 2, 2 / 11),
    Rule((("Frequency of use", "High"), ("Ease of use", "Low")), 3, 5 / 11),
    Rule((("Frequency of use", "High"), ("Ease of use", "Low")), 4, 2 / 11),
    Rule((("Frequency of use", "High"), ("Ease of use", "Low")), 5, 1 / 11),
    Rule((("Frequency of use", "High"), ("Ease of use", "Medium")), 3, 1 / 11),
    Rule((("Frequency of use", "High"), ("Ease of use", "Medium")), 4, 8 / 11),
    Rule((("Frequency of use", "High"), ("Ease of use", "Medium")), 5, 2 / 11),
    Rule((("Frequency of use", "High"), ("Ease of use", "High")), 4, 3 / 11),
    Rule((("Frequency of use", "High"), ("Ease of use", "High")), 5, 8 / 11),
]
