import unittest
import pandas as pd
from model import synthetic_data, Forecast, features, validate

class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=synthetic_data()
        cls.model=Forecast(cls.data)
    def test_reproducible(self):
        pd.testing.assert_frame_equal(self.data,synthetic_data())
    def test_no_future_features(self):
        frame=features(self.data)
        first=frame.iloc[0]
        hist=self.data[(self.data.district==first.district)&(self.data.date<=first.date)].tail(4)
        self.assertAlmostEqual(first.cases_roll4,hist.cases.mean())
    def test_temporal_split(self):
        m=self.model.metrics
        self.assertLess(m["train_end"],m["test_start"])
        self.assertGreater(m["test_rows"],0)
    def test_forecast(self):
        result=self.model.forecast("Dhaka")
        self.assertGreaterEqual(result["estimate"],0)
        self.assertLessEqual(result["lower"],result["upper"])
        self.assertEqual(pd.Timestamp(result["week_of"])-pd.Timestamp(result["as_of"]),pd.Timedelta(days=7))
    def test_duplicate_rejected(self):
        with self.assertRaises(ValueError):
            validate(pd.concat([self.data,self.data.iloc[:1]]))
    def test_unknown_district(self):
        with self.assertRaises(ValueError):
            self.model.forecast("Unknown")

if __name__=="__main__":
    unittest.main()
