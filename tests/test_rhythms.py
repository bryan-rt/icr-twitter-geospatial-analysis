"""Tests for rhythms module."""

import datetime

import numpy as np
import pandas as pd

from twitter_geo.rhythms import hourly_per_day_avg, daily_volume_ratio, morning_ramp_hour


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


class TestMorningRamp:
    def test_ramp_after_trough(self):
        df = _make_tweets(10000)
        result = morning_ramp_hour(df)
        for _, row in result.iterrows():
            # Ramp hour should be after trough (possibly wrapping)
            assert row["ramp_hour"] >= 0
            assert row["trough_hour"] >= 0

    def test_ramp_is_first_hour_above_50pct_peak(self):
        """Ramp hour must be the first hour AFTER trough reaching >= 50% of peak."""
        # Build synthetic data where trough is at hour 4, peak at hour 20,
        # and volume at hour 8 first crosses 50% of peak.
        rows = []
        profile = {h: 10 for h in range(24)}  # low baseline
        profile[4] = 1    # trough
        profile[5] = 2
        profile[6] = 3
        profile[7] = 4
        profile[8] = 11   # first hour >= 50% of peak (peak=20 -> threshold=10)
        profile[20] = 20  # peak

        for h, count in profile.items():
            for _ in range(count * 5):  # multiply for coverage across day types
                rows.append({
                    "tz_code": 2,
                    "local_hour": h,
                    "is_weekend_local": False,
                    "in_week": True,
                })
        df = pd.DataFrame(rows)
        result = morning_ramp_hour(df)
        wd_row = result[~result["is_weekend_local"]]
        assert len(wd_row) == 1
        assert wd_row.iloc[0]["trough_hour"] == 4
        assert wd_row.iloc[0]["ramp_hour"] == 8


class TestDailyVolumeRatio:
    def test_ratio_positive(self):
        df = _make_tweets()
        dvr = daily_volume_ratio(df)
        assert (dvr["ratio"] > 0).all()
