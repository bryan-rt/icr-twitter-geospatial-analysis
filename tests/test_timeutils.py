"""Tests for timezone conversion, coverage mask, and covered_day_counts."""

import datetime

import pandas as pd
import pytest

from twitter_geo.timeutils import (
    TZ_OFFSET_HOURS,
    coverage_mask,
    covered_day_counts,
    in_analysis_week,
    to_local,
)


def _make_row(tz_code: int, local_date: str, local_hour: int) -> dict:
    """Helper: build a single-row dict with the fields coverage_mask needs."""
    offset = TZ_OFFSET_HOURS[tz_code]
    local_ts = pd.Timestamp(local_date) + pd.Timedelta(hours=local_hour)
    cst_ts = local_ts - pd.Timedelta(hours=offset)
    return {
        "tz_code": tz_code,
        "cst_ts": cst_ts,
        "local_ts": local_ts,
        "local_date": local_ts.date(),
        "local_hour": local_hour,
    }


class TestToLocal:
    def test_eastern(self):
        cst = pd.Series([pd.Timestamp("2013-01-15 10:00:00")])
        tz = pd.Series([1])
        result = to_local(cst, tz)
        assert result.iloc[0] == pd.Timestamp("2013-01-15 11:00:00")

    def test_central(self):
        cst = pd.Series([pd.Timestamp("2013-01-15 10:00:00")])
        tz = pd.Series([2])
        result = to_local(cst, tz)
        assert result.iloc[0] == pd.Timestamp("2013-01-15 10:00:00")

    def test_mountain(self):
        cst = pd.Series([pd.Timestamp("2013-01-15 10:00:00")])
        tz = pd.Series([3])
        result = to_local(cst, tz)
        assert result.iloc[0] == pd.Timestamp("2013-01-15 09:00:00")

    def test_pacific(self):
        cst = pd.Series([pd.Timestamp("2013-01-15 10:00:00")])
        tz = pd.Series([4])
        result = to_local(cst, tz)
        assert result.iloc[0] == pd.Timestamp("2013-01-15 08:00:00")


class TestCoverageMask:
    def test_eastern_sat_0000_excluded(self):
        """Eastern local Sat 00:00 maps to CST Fri 23:00, before the window."""
        df = pd.DataFrame([_make_row(1, "2013-01-12", 0)])
        assert not coverage_mask(df).iloc[0]

    def test_pacific_fri_2200_excluded(self):
        """Pacific local Fri 22:00 maps to CST Sat 00:00 Jan 19."""
        df = pd.DataFrame([_make_row(4, "2013-01-18", 22)])
        assert not coverage_mask(df).iloc[0]

    def test_pacific_fri_2300_excluded(self):
        """Pacific local Fri 23:00 maps to CST Sat 01:00 Jan 19."""
        df = pd.DataFrame([_make_row(4, "2013-01-18", 23)])
        assert not coverage_mask(df).iloc[0]

    def test_midweek_all_zones_covered(self):
        """A mid-week hour (Wed 12:00 local) is covered for every zone."""
        rows = [_make_row(tz, "2013-01-16", 12) for tz in [1, 2, 3, 4]]
        df = pd.DataFrame(rows)
        assert coverage_mask(df).all()

    def test_central_boundaries_included(self):
        """Central zone: first and last hours of the CST window are included."""
        rows = [
            _make_row(2, "2013-01-12", 0),
            _make_row(2, "2013-01-18", 23),
        ]
        df = pd.DataFrame(rows)
        assert coverage_mask(df).all()


class TestInAnalysisWeek:
    def test_eastern_jan19_covered_but_not_in_week(self):
        """Eastern local 2013-01-19 00:00 is covered but not in_week."""
        row = _make_row(1, "2013-01-19", 0)
        df = pd.DataFrame([row])
        assert coverage_mask(df).iloc[0], "Should be covered (CST Jan 18 23:00)"
        assert not in_analysis_week(df).iloc[0], "Jan 19 is outside analysis week"

    def test_midweek_in_week(self):
        df = pd.DataFrame([_make_row(2, "2013-01-15", 12)])
        assert in_analysis_week(df).iloc[0]

    def test_jan11_not_in_week(self):
        df = pd.DataFrame([_make_row(4, "2013-01-11", 22)])
        assert not in_analysis_week(df).iloc[0]


_CDC = covered_day_counts()


class TestCoveredDayCounts:
    def _lookup(self, tz_code, is_weekend, hour):
        mask = (
            (_CDC["tz_code"] == tz_code)
            & (_CDC["is_weekend_local"] == is_weekend)
            & (_CDC["local_hour"] == hour)
        )
        rows = _CDC.loc[mask, "n_days"]
        return rows.iloc[0] if len(rows) else 0

    def test_eastern_weekend_hour0(self):
        """Eastern weekend hour 0: only Jan 13 (Sun); Jan 12 hour 0 not covered."""
        assert self._lookup(1, True, 0) == 1

    def test_pacific_weekday_hour22(self):
        """Pacific weekday hours 22: Jan 14-17 only (not Jan 18)."""
        assert self._lookup(4, False, 22) == 4

    def test_pacific_weekday_hour23(self):
        assert self._lookup(4, False, 23) == 4

    def test_mountain_weekday_hour23(self):
        """Mountain weekday hour 23: Jan 14-17 only (not Jan 18)."""
        assert self._lookup(3, False, 23) == 4

    def test_central_weekend_all_hours(self):
        """Central: all hours have 2 weekend days."""
        for h in range(24):
            assert self._lookup(2, True, h) == 2, f"hour {h}"

    def test_central_weekday_all_hours(self):
        """Central: all hours have 5 weekday days."""
        for h in range(24):
            assert self._lookup(2, False, h) == 5, f"hour {h}"
