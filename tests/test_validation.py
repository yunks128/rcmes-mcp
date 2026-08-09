"""Tests for the shared validation module."""

import numpy as np
import pytest
import xarray as xr

import pandas as pd

from rcmes_mcp.utils.validation import (
    check_download_size,
    validate_baseline_coverage,
    validate_date,
    validate_date_range,
    validate_lat_lon_bounds,
)


# --- validate_date ---


class TestValidateDate:
    def test_valid_date(self):
        assert validate_date("2050-01-01") == "2050-01-01"

    def test_valid_date_normalizes(self):
        assert validate_date("2050-1-1") == "2050-01-01"

    def test_invalid_format_slash(self):
        with pytest.raises(ValueError, match="Invalid date"):
            validate_date("2050/01/01")

    def test_invalid_format_reversed(self):
        with pytest.raises(ValueError, match="Invalid date"):
            validate_date("01-01-2050")

    def test_invalid_not_a_date(self):
        with pytest.raises(ValueError, match="Invalid date"):
            validate_date("not-a-date")

    def test_invalid_none(self):
        with pytest.raises(ValueError, match="Invalid date"):
            validate_date(None)

    def test_invalid_empty(self):
        with pytest.raises(ValueError, match="Invalid date"):
            validate_date("")


# --- validate_date_range ---


class TestValidateDateRange:
    def test_valid_range(self):
        start, end = validate_date_range("2020-01-01", "2050-12-31")
        assert start == "2020-01-01"
        assert end == "2050-12-31"

    def test_start_after_end(self):
        with pytest.raises(ValueError, match="must be before"):
            validate_date_range("2050-01-01", "2020-01-01")

    def test_same_date(self):
        with pytest.raises(ValueError, match="must be before"):
            validate_date_range("2050-01-01", "2050-01-01")

    def test_span_too_long(self):
        with pytest.raises(ValueError, match="exceeding the maximum"):
            validate_date_range("1800-01-01", "2100-12-31")

    def test_custom_max_span(self):
        with pytest.raises(ValueError, match="exceeding the maximum"):
            validate_date_range("2020-01-01", "2025-01-01", max_span_days=365)

    def test_invalid_start_date(self):
        with pytest.raises(ValueError, match="Invalid date"):
            validate_date_range("bad-date", "2050-01-01")

    def test_invalid_end_date(self):
        with pytest.raises(ValueError, match="Invalid date"):
            validate_date_range("2020-01-01", "bad-date")


# --- validate_lat_lon_bounds ---


class TestValidateLatLonBounds:
    def test_valid_california(self):
        validate_lat_lon_bounds(32.0, 42.0, -124.0, -114.0)

    def test_valid_global(self):
        validate_lat_lon_bounds(-60.0, 90.0, -180.0, 179.9)

    def test_lat_below_range(self):
        with pytest.raises(ValueError, match="lat_min.*out of range"):
            validate_lat_lon_bounds(-70.0, 42.0, -124.0, -114.0)

    def test_lat_above_range(self):
        with pytest.raises(ValueError, match="lat_max.*out of range"):
            validate_lat_lon_bounds(32.0, 95.0, -124.0, -114.0)

    def test_lat_min_gte_max(self):
        with pytest.raises(ValueError, match="lat_min.*must be less than"):
            validate_lat_lon_bounds(42.0, 32.0, -124.0, -114.0)

    def test_lon_below_range(self):
        with pytest.raises(ValueError, match="lon_min.*out of range"):
            validate_lat_lon_bounds(32.0, 42.0, -200.0, -114.0)

    def test_lon_above_range(self):
        with pytest.raises(ValueError, match="lon_max.*out of range"):
            validate_lat_lon_bounds(32.0, 42.0, -124.0, 200.0)

    def test_lon_min_gte_max(self):
        with pytest.raises(ValueError, match="lon_min.*must be less than"):
            validate_lat_lon_bounds(32.0, 42.0, -114.0, -124.0)


# --- check_download_size ---


class TestCheckDownloadSize:
    def test_small_dataset_passes(self):
        ds = xr.Dataset({"temp": (["time", "lat", "lon"], np.zeros((10, 5, 5)))})
        check_download_size(ds)  # should not raise

    def test_small_dataarray_passes(self):
        da = xr.DataArray(np.zeros((10, 5, 5)), dims=["time", "lat", "lon"])
        check_download_size(da)  # should not raise

    def test_large_dataset_rejected(self):
        # Create a dataset with many elements using dask (doesn't allocate memory)
        import dask.array as dask_array
        data = dask_array.zeros((1000, 1000, 1000), chunks=(100, 100, 100))
        ds = xr.Dataset({"temp": (["time", "lat", "lon"], data)})
        with pytest.raises(ValueError, match="too large to download"):
            check_download_size(ds, max_elements=100_000_000)

    def test_custom_limit(self):
        ds = xr.Dataset({"temp": (["time", "lat", "lon"], np.zeros((10, 10, 10)))})
        with pytest.raises(ValueError, match="too large to download"):
            check_download_size(ds, max_elements=100)


# --- validate_baseline_coverage ---


def _daily(start, end):
    """Daily dataset over [start, end], as loaded by load_climate_data."""
    time = pd.date_range(start, end, freq="D")
    return xr.Dataset(
        {"tasmax": ("time", np.linspace(280.0, 310.0, len(time)))},
        coords={"time": time},
    )


class TestValidateBaselineCoverage:
    """Regression tests for the silent all-NaN climatology bug.

    Before this check, a baseline that missed the loaded window produced a
    valid dataset id holding an all-NaN field, so downstream event detection
    reported "no events found" instead of failing.
    """

    def test_baseline_inside_loaded_period_passes(self):
        ds = _daily("2050-01-01", "2055-12-31")
        validate_baseline_coverage(ds, "2050-01-01", "2055-12-31")

    def test_baseline_fully_outside_loaded_period_rejected(self):
        # docs/example-prompts.md asks for exactly this: load 2050-2055,
        # then standardize against a 1980-2010 baseline.
        ds = _daily("2050-01-01", "2055-12-31")
        with pytest.raises(ValueError, match="does not overlap"):
            validate_baseline_coverage(ds, "1980-01-01", "2010-12-31")

    def test_partial_year_baseline_rejected(self):
        # Winter-only baseline: most day-of-year groups have no climatology
        # and would come back NaN.
        ds = _daily("2050-01-01", "2055-12-31")
        with pytest.raises(ValueError, match="no climatology"):
            validate_baseline_coverage(ds, "2050-01-01", "2050-03-31")

    def test_single_year_baseline_rejected_for_std(self):
        # One sample per day-of-year gives std == 0, which gets masked to NaN.
        ds = _daily("2050-01-01", "2055-12-31")
        with pytest.raises(ValueError, match="standard deviation"):
            validate_baseline_coverage(
                ds, "2050-01-01", "2050-12-31", min_samples=2
            )

    def test_single_year_baseline_allowed_for_mean(self):
        ds = _daily("2050-01-01", "2055-12-31")
        validate_baseline_coverage(ds, "2050-01-01", "2050-12-31", min_samples=1)

    def test_monthly_grouping(self):
        ds = _daily("2050-01-01", "2055-12-31")
        validate_baseline_coverage(ds, "2050-01-01", "2052-12-31", period="month")
        with pytest.raises(ValueError, match="no climatology"):
            validate_baseline_coverage(
                ds, "2050-01-01", "2050-03-31", period="month"
            )

    def test_error_names_the_actual_coverage(self):
        ds = _daily("2050-01-01", "2055-12-31")
        with pytest.raises(ValueError) as exc:
            validate_baseline_coverage(ds, "1980-01-01", "2010-12-31")
        assert "2050-01-01" in str(exc.value)
        assert "2055-12-31" in str(exc.value)

    def test_dataarray_accepted(self):
        ds = _daily("2050-01-01", "2055-12-31")
        validate_baseline_coverage(ds["tasmax"], "2050-01-01", "2055-12-31")

    def test_dataset_without_time_is_ignored(self):
        ds = xr.Dataset({"elev": (["lat", "lon"], np.zeros((3, 3)))})
        validate_baseline_coverage(ds, "2050-01-01", "2055-12-31")

    def test_invalid_period_rejected(self):
        ds = _daily("2050-01-01", "2055-12-31")
        with pytest.raises(ValueError, match="Invalid period"):
            validate_baseline_coverage(
                ds, "2050-01-01", "2055-12-31", period="decade"
            )
