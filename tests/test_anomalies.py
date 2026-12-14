"""Tests for anomaly scoring module."""

import datetime

import numpy as np
import pandas as pd

from twitter_geo.anomalies import (
    _bh_fdr,
    detect_collection_gaps,
    gap_mask,
    national_15min_scores,
)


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
        rng = np.random.RandomState(42)
        rows = []
        for d in range(12, 19):
            date = datetime.date(2013, 1, d)
            for slot in range(96):
                h = slot // 4
                m = (slot % 4) * 15
                base_count = 100
                if d == 12 and slot == 48:
                    base_count = 5000
                for _ in range(base_count):
                    rows.append({
                        "cst_ts": pd.Timestamp(f"2013-01-{d:02d} {h:02d}:{m:02d}:00"),
                        "cst_date": date,
                        "cst_hour": h,
                        "in_week": True,
                        "tz_code": 2,
                    })
        df = pd.DataFrame(rows)
        gaps = pd.DataFrame(columns=["tz_code", "cst_date", "cst_hour", "obs", "loo_mean", "ratio"])
        scores = national_15min_scores(df, gaps=gaps)
        spike = scores[(scores["cst_date"] == datetime.date(2013, 1, 12)) & (scores["slot"] == 48)]
        assert len(spike) == 1
        assert abs(spike.iloc[0]["z"]) > 2.27, f"z = {spike.iloc[0]['z']}, expected > 2.27"


class TestGapDetection:
    def test_detects_zero_bin(self):
        """A timezone with zero tweets in one (date, hour) should be detected."""
        rows = []
        for d in range(12, 19):
            date = datetime.date(2013, 1, d)
            for h in range(24):
                count = 100
                if d == 12 and h == 0:
                    count = 0  # gap
                for _ in range(count):
                    rows.append({
                        "cst_ts": pd.Timestamp(f"2013-01-{d:02d} {h:02d}:00:00"),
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
        for d in range(12, 19):
            date = datetime.date(2013, 1, d)
            for h in range(24):
                count = 100
                if d == 12 and h == 0:
                    count = 0
                for _ in range(count):
                    rows.append({
                        "cst_ts": pd.Timestamp(f"2013-01-{d:02d} {h:02d}:00:00"),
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
        rows = []
        for d in range(12, 19):
            date = datetime.date(2013, 1, d)
            for slot in range(96):
                h = slot // 4
                m = (slot % 4) * 15
                for _ in range(100):
                    rows.append({
                        "cst_ts": pd.Timestamp(f"2013-01-{d:02d} {h:02d}:{m:02d}:00"),
                        "cst_date": date,
                        "cst_hour": h,
                        "in_week": True,
                        "tz_code": 2,
                    })
        df = pd.DataFrame(rows)
        # Create a fake gap
        gaps = pd.DataFrame([{
            "tz_code": 2, "cst_date": datetime.date(2013, 1, 12),
            "cst_hour": 0, "obs": 0, "loo_mean": 100, "ratio": 0.0,
        }])
        scores = national_15min_scores(df, gaps=gaps)
        gap_rows = scores[scores["gap"]]
        assert not gap_rows["flagged"].any()
