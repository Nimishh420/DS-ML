import math
import unittest

import app


class DeliveryTimeModelTests(unittest.TestCase):
    def test_analysis_uses_lowest_leave_one_out_error(self):
        analysis = app.build_analysis(app.ROWS)
        best_score = min(model["cv_rmse"] for model in analysis["models"])

        self.assertEqual(analysis["model"]["key"], analysis["models"][0]["key"])
        self.assertAlmostEqual(analysis["model"]["cv_rmse"], best_score)
        self.assertEqual(analysis["dataset"]["rows"], 21)

    def test_selected_model_returns_finite_positive_estimate(self):
        estimate = app.predict_value(6, app.ANALYSIS["model"]["key"], app.COEFFICIENTS)

        self.assertTrue(math.isfinite(estimate))
        self.assertGreater(estimate, 0)

    def test_prediction_rejects_nonpositive_sorting_time(self):
        with self.assertRaisesRegex(ValueError, "positive finite"):
            app.predict_value(0, app.ANALYSIS["model"]["key"], app.COEFFICIENTS)


if __name__ == "__main__":
    unittest.main()
