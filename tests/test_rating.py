import unittest
from src.passenger_rating import passenger_rating


class RatingTests(unittest.TestCase):
    def test_bounds(self):
        self.assertEqual(passenger_rating(0, 0, 0, 0), 10)
        self.assertEqual(passenger_rating(.03, 1, .05, 2), 10)
        self.assertEqual(passenger_rating(.25, 10, .30, 30), 0)
        self.assertEqual(passenger_rating(.4, 20, .5, 93), 0)

    def test_individual_weights(self):
        for i, weight in enumerate([4, 2.5, 2, 1.5]):
            values = [.25, 10, .30, 30]
            values[i] = 0
            self.assertAlmostEqual(passenger_rating(*values), weight)
            values[i] = [.14, 5.5, .175, 16][i]
            self.assertAlmostEqual(passenger_rating(*values), weight / 2)
