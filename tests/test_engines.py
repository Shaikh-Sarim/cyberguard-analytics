import math
import unittest

from modules.probability_engine import basic_probability, poisson_probability, normal_probability, conditional_probability
from modules.evaluation import evaluate
from modules.statistics_engine import descriptive_stats


class ProbabilityEngineTests(unittest.TestCase):
    def test_basic_probability(self):
        self.assertAlmostEqual(basic_probability(25, 100), 0.25)

    def test_poisson_probability(self):
        self.assertAlmostEqual(poisson_probability(2.0, 2), 0.2706705664732254, places=6)

    def test_normal_probability(self):
        result = normal_probability(0.0, 1.0, 0.0)
        self.assertAlmostEqual(result["left"], 0.5)

    def test_conditional_probability(self):
        self.assertAlmostEqual(conditional_probability(100, 20, 5), 0.25)


class StatisticsAndEvaluationTests(unittest.TestCase):
    def test_descriptive_stats(self):
        stats = descriptive_stats([1, 2, 3, 4, 5])
        self.assertEqual(stats["mean"], 3.0)
        self.assertEqual(stats["median"], 3.0)
        self.assertAlmostEqual(stats["variance"], 2.5)

    def test_confusion_matrix(self):
        result = evaluate([0, 0, 1, 1], [0, 1, 0, 1])
        self.assertEqual(result["matrix"], [[1, 1], [1, 1]])
        self.assertEqual(result["accuracy"], 0.5)


if __name__ == "__main__":
    unittest.main()
