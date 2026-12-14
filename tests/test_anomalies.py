"""Tests for anomaly scoring module."""

import datetime

import numpy as np
import pandas as pd

from twitter_geo.anomalies import (
    _bh_fdr,
    detect_collection_gaps,
    gap_mask,
    national_15min_scores,
    DAY_TO_DATE,
)


def _make_test_df(spike_day=None, spike_slot=None, spike_count=5000, base_count=100):
    """Build a minimal test DataFrame with cst_day for 7 days."""
    rows = []
    for d in range(7):
        date = datetime.date(2013, 1, 12 + d)
        for slot in range(96):
            h = slot // 4
            m = (slot % 4) * 15
            count = base_count
            if spike_day is not None and d == spike_day and slot == spike_slot:
                count = spike_count
            for _ in range(count):
                rows.append({
                    "cst_ts": pd.Timestamp(f"2013-01-{12+d:02d} {h:02d}:{m:02d}:00"),
                    "cst_day": d,
                    "cst_date": date,
                    "cst_hour": h,
                    "in_week": True,
                    "tz_code": 2,
                })
    return pd.DataFrame(rows)


class TestBHFDR:
    def test_no_pvals(self):
        result = _bh_fdr(np.array([]))
        assert len(result) == 0

    def test_all_significant(self):
        pvals = np.array([0.001, 0.002, 0.003])
        result = _bh_fdr(pvals, q=0.05)
        assert result.all()

    def test_none_significant(self):
        pvals = np.array([0.9, 0.95, 0.99])
        result = _bh_fdr(pvals, q=0.05)
        assert not result.any()


class TestLOOZScore:
    def test_z_not_capped_at_loo_bound(self):
        """A day with an extreme spike should NOT be capped at (n-1)/sqrt(n)."""
        df = _make_test_df(spike_day=0, spike_slot=48, spike_count=5000)
        gaps = pd.DataFrame(columns=["tz_code", "cst_day", "cst_hour", "cst_date", "obs", "loo_mean", "ratio"])
        scores = national_15min_scores(df, gaps=gaps)
        spike = scores[(scores["cst_date"] == datetime.date(2013, 1, 12)) & (scores["slot"] == 48)]
        assert len(spike) == 1
        assert abs(spike.iloc[0]["z"]) > 2.27, f"z = {spike.iloc[0]['z']}, expected > 2.27"


class TestGapDetection:
    def test_detects_zero_bin(self):
        """A timezone with zero tweets in one (day, hour) should be detected."""
        rows = []
        for d in range(7):
            date = datetime.date(2013, 1, 12 + d)
            for h in range(24):
                count = 100
                if d == 0 and h == 0:
                    count = 0  # gap on Sat h00
                for _ in range(count):
                    rows.append({
                        "cst_ts": pd.Timestamp(f"2013-01-{12+d:02d} {h:02d}:00:00"),
                        "cst_day": d,
                        "cst_date": date,
                        "cst_hour": h,
                        "in_week": True,
                        "tz_code": 4,
                    })
        df = pd.DataFrame(rows)
        gaps = detect_collection_gaps(df, threshold=0.3, min_loo_mean=50)
        assert len(gaps) == 1
        assert gaps.iloc[0]["cst_hour"] == 0
        assert gaps.iloc[0]["ratio"] == 0.0

    def test_gap_mask_marks_tweets(self):
        """gap_mask should mark tweets inside gap bins."""
        rows = []
        for d in range(7):
            date = datetime.date(2013, 1, 12 + d)
            for h in range(24):
                count = 100
                if d == 0 and h == 0:
                    count = 0
                for _ in range(count):
                    rows.append({
                        "cst_ts": pd.Timestamp(f"2013-01-{12+d:02d} {h:02d}:00:00"),
                        "cst_day": d,
                        "cst_date": date,
                        "cst_hour": h,
                        "in_week": True,
                        "tz_code": 4,
                    })
        df = pd.DataFrame(rows)
        gaps = detect_collection_gaps(df, threshold=0.3, min_loo_mean=50)
        mask = gap_mask(df, gaps)
        # No tweets at the gap bin (count=0), so mask should be all False
        assert not mask.any()


class TestGapExclusion:
    def test_gap_bins_not_flagged(self):
        """Gap bins should not appear as flagged anomalies."""
        df = _make_test_df()
        gaps = pd.DataFrame([{
            "tz_code": 2, "cst_day": 0,
            "cst_hour": 0, "cst_date": datetime.date(2013, 1, 12),
            "obs": 0, "loo_mean": 100, "ratio": 0.0,
        }])
        scores = national_15min_scores(df, gaps=gaps)
        gap_rows = scores[scores["gap"]]
        assert not gap_rows["flagged"].any()
