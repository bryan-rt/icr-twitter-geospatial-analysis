"""Tests for the fixed grid module."""

import numpy as np

from twitter_geo.grid import LAT_EDGES, LON_EDGES


class TestGridEdges:
    def test_edges_identical_across_calls(self):
        """Grid edges must be the same object on every import."""
        from twitter_geo.grid import LAT_EDGES as lat2, LON_EDGES as lon2
        assert lat2 is LAT_EDGES
        assert lon2 is LON_EDGES

    def test_lon_range(self):
        assert LON_EDGES[0] == -125.0
        assert LON_EDGES[-1] >= -66.0

    def test_lat_range(self):
        assert LAT_EDGES[0] == 24.0
        assert LAT_EDGES[-1] >= 50.0

    def test_cell_size(self):
        diffs = np.diff(LON_EDGES)
        assert np.allclose(diffs, 0.25)
        diffs = np.diff(LAT_EDGES)
        assert np.allclose(diffs, 0.25)
