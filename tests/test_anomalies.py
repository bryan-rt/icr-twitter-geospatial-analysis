"""Tests for anomaly scoring module."""

import datetime

import numpy as np
import pandas as pd

from twitter_geo.anomalies import _bh_fdr, national_15min_scores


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
        # Build 7 days × 96 slots, with day 0 having 10x the count at slot 48
        rng = np.random.RandomState(42)
        rows = []
        for d in range(12, 19):
            date = datetime.date(2013, 1, d)
            for slot in range(96):
                h = slot // 4
                m = (slot % 4) * 15
                base_count = 100
                if d == 12 and slot == 48:
                    base_count = 5000  # extreme spike
                for _ in range(base_count):
                    rows.append({
                        "cst_ts": pd.Timestamp(f"2013-01-{d:02d} {h:02d}:{m:02d}:00"),
                        "cst_date": date,
                        "cst_hour": h,
                        "in_week": True,
                    })
        df = pd.DataFrame(rows)
        scores = national_15min_scores(df)
        # The spike bin on Jan 12 slot 48 should have z > (n-1)/sqrt(n) ≈ 2.27
        spike = scores[(scores["cst_date"] == datetime.date(2013, 1, 12)) & (scores["slot"] == 48)]
        assert len(spike) == 1
        assert abs(spike.iloc[0]["z"]) > 2.27, f"z = {spike.iloc[0]['z']}, expected > 2.27"
