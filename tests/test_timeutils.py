"""Tests for timezone conversion and coverage mask."""

import datetime

import pandas as pd
import pytest

from twitter_geo.timeutils import (
    TZ_OFFSET_HOURS,
    coverage_mask,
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
        mask = coverage_mask(df)
        assert not mask.iloc[0]

    def test_pacific_fri_2200_excluded(self):
        """Pacific local Fri 22:00 maps to CST Sat 00:00 Jan 19, after the window."""
        df = pd.DataFrame([_make_row(4, "2013-01-18", 22)])
        mask = coverage_mask(df)
        assert not mask.iloc[0]

    def test_pacific_fri_2300_excluded(self):
        """Pacific local Fri 23:00 maps to CST Sat 01:00 Jan 19, after the window."""
        df = pd.DataFrame([_make_row(4, "2013-01-18", 23)])
        mask = coverage_mask(df)
        assert not mask.iloc[0]

    def test_midweek_all_zones_covered(self):
        """A mid-week hour (Wed 12:00 local) should be covered for every zone."""
        rows = [_make_row(tz, "2013-01-16", 12) for tz in [1, 2, 3, 4]]
        df = pd.DataFrame(rows)
        mask = coverage_mask(df)
        assert mask.all()

    def test_central_boundaries_included(self):
        """Central zone: first and last hours of the CST window should be included."""
        rows = [
            _make_row(2, "2013-01-12", 0),   # CST Sat 00:00
            _make_row(2, "2013-01-18", 23),   # CST Fri 23:00
        ]
        df = pd.DataFrame(rows)
        mask = coverage_mask(df)
        assert mask.all()
