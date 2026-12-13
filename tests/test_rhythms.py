"""Tests for rhythms module."""

import datetime

import numpy as np
import pandas as pd

from twitter_geo.rhythms import hourly_per_day_avg, daily_volume_ratio


def _make_tweets(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Synthetic tweet-like DataFrame for rhythm tests."""
    rng = np.random.RandomState(seed)
    dates = [datetime.date(2013, 1, d) for d in range(12, 19)]
    df = pd.DataFrame({
        "tz_code": rng.choice([1, 2, 3, 4], size=n),
        "local_hour": rng.randint(0, 24, size=n),
        "is_weekend_local": rng.choice([True, False], size=n),
        "in_week": True,
    })
    return df


class TestHourlyPerDayAvg:
    def test_returns_24_hours(self):
        df = _make_tweets()
        avg = hourly_per_day_avg(df)
        # Should have entries for both weekend and weekday across 24 hours
        for is_we in [True, False]:
            sub = avg[avg["is_weekend_local"] == is_we]
            assert set(sub["local_hour"]) == set(range(24))

    def test_avg_positive(self):
        df = _make_tweets()
        avg = hourly_per_day_avg(df)
        assert (avg["avg"] > 0).all()


class TestDailyVolumeRatio:
    def test_ratio_positive(self):
        df = _make_tweets()
        dvr = daily_volume_ratio(df)
        assert (dvr["ratio"] > 0).all()
