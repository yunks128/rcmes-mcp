"""
Shared input validation for RCMES-MCP tools and API endpoints.

All validators raise ValueError with human-readable messages.
Callers convert to their own error format ({"error": ...} for MCP tools,
HTTPException for API).
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import xarray as xr

# --- Constants ---

DATE_FORMAT = "%Y-%m-%d"

# NEX-GDDP-CMIP6 spatial coverage
LAT_MIN, LAT_MAX = -60.0, 90.0
LON_MIN, LON_MAX = -180.0, 180.0

# Guard rails
MAX_TIME_SPAN_DAYS = 36525  # ~100 years
MAX_DOWNLOAD_ELEMENTS = 500_000_000  # 500M elements ≈ 2 GB float32


def validate_date(date_str: str) -> str:
    """Validate and normalize a date string to YYYY-MM-DD format.

    Returns the canonical date string.
    Raises ValueError if the format is invalid.
    """
    try:
        dt = datetime.strptime(date_str, DATE_FORMAT)
    except (ValueError, TypeError):
        raise ValueError(
            f"Invalid date '{date_str}'. Expected format: YYYY-MM-DD (e.g. 2050-01-01)."
        )
    return dt.strftime(DATE_FORMAT)


def validate_date_range(
    start_date: str,
    end_date: str,
    max_span_days: int = MAX_TIME_SPAN_DAYS,
) -> tuple[str, str]:
    """Validate a date range: format, ordering, and maximum span.

    Returns (start_date, end_date) as canonical strings.
    Raises ValueError on any issue.
    """
    start_date = validate_date(start_date)
    end_date = validate_date(end_date)

    start_dt = datetime.strptime(start_date, DATE_FORMAT)
    end_dt = datetime.strptime(end_date, DATE_FORMAT)

    if start_dt >= end_dt:
        raise ValueError(
            f"start_date ({start_date}) must be before end_date ({end_date})."
        )

    span = (end_dt - start_dt).days
    if span > max_span_days:
        raise ValueError(
            f"Date range spans {span} days, exceeding the maximum of {max_span_days} days "
            f"(~{max_span_days // 365} years). Use a shorter range."
        )

    return start_date, end_date


def validate_lat_lon_bounds(
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
) -> None:
    """Validate geographic bounding box coordinates.

    Raises ValueError if coordinates are out of range or inverted.
    """
    if not (LAT_MIN <= lat_min <= LAT_MAX):
        raise ValueError(
            f"lat_min ({lat_min}) out of range [{LAT_MIN}, {LAT_MAX}]."
        )
    if not (LAT_MIN <= lat_max <= LAT_MAX):
        raise ValueError(
            f"lat_max ({lat_max}) out of range [{LAT_MIN}, {LAT_MAX}]."
        )
    if lat_min >= lat_max:
        raise ValueError(
            f"lat_min ({lat_min}) must be less than lat_max ({lat_max})."
        )
    if not (LON_MIN <= lon_min <= LON_MAX):
        raise ValueError(
            f"lon_min ({lon_min}) out of range [{LON_MIN}, {LON_MAX}]."
        )
    if not (LON_MIN <= lon_max <= LON_MAX):
        raise ValueError(
            f"lon_max ({lon_max}) out of range [{LON_MIN}, {LON_MAX}]."
        )
    if lon_min >= lon_max:
        raise ValueError(
            f"lon_min ({lon_min}) must be less than lon_max ({lon_max})."
        )


def validate_baseline_coverage(
    ds: xr.Dataset | xr.DataArray,
    baseline_start: str,
    baseline_end: str,
    period: str = "dayofyear",
    min_samples: int = 1,
) -> None:
    """Check that a baseline window can actually produce a climatology.

    A baseline is validated for *format* elsewhere; this checks it against the
    data that is loaded. Three ways it silently fails without this:

      * No overlap at all — the climatology groupby raises deep inside xarray
        with "dayofyear must not be empty", which reads as a library bug.
      * Partial overlap — groups outside the baseline have no climatology, so
        those timesteps come back NaN while the call reports success.
      * Too few samples per group — a standard deviation over a single sample
        is zero, gets masked away, and turns the whole field to NaN.

    All three return a valid dataset id holding an unusable field, so a
    downstream event detector reports "no events found" rather than an error.

    min_samples=1 suits a plain mean climatology; pass 2 when a standard
    deviation is taken over the groups.

    Raises ValueError with the actual coverage and a concrete fix.
    """
    if "time" not in getattr(ds, "dims", ()) and "time" not in getattr(ds, "coords", ()):
        return

    times = ds["time"]
    if times.size == 0:
        raise ValueError("Dataset has no time steps; cannot compute a baseline.")

    def _stamp(value) -> str:
        return str(value)[:10]

    cov_start, cov_end = _stamp(times.values[0]), _stamp(times.values[-1])
    coverage = f"data covers {cov_start} to {cov_end}"

    baseline = ds.sel(time=slice(baseline_start, baseline_end))
    n_baseline = baseline.sizes.get("time", 0)
    if n_baseline == 0:
        # Deliberately does NOT suggest moving the baseline inside the loaded
        # period. That silences the error and changes the science: departures
        # from a future climate, not from the historical one.
        raise ValueError(
            f"Baseline {baseline_start} to {baseline_end} does not overlap the "
            f"loaded data ({coverage}). Load data spanning the baseline — note "
            f"1950-2014 is scenario 'historical' and 2015-2100 is an SSP "
            f"scenario, so a historical baseline for future data is a separate "
            f"load. Moving the baseline inside the loaded period is not "
            f"equivalent: it measures departures from the future climate "
            f"rather than from the historical one."
        )

    if period not in ("dayofyear", "month", "season"):
        raise ValueError(
            f"Invalid period '{period}'. Use: dayofyear, month, season."
        )

    have = getattr(baseline["time"].dt, period).values
    need = getattr(times.dt, period).values
    unique_have, counts = np.unique(have, return_counts=True)

    # Day-of-year 366 exists only in leap years, so a perfectly good baseline
    # of whole non-leap years would otherwise be rejected over Feb 29 alone.
    # Exclude it from both checks; those few timesteps fall back to NaN, which
    # is the conventional treatment and not worth blocking an analysis over.
    if period == "dayofyear":
        keep = unique_have != 366
        unique_have, counts = unique_have[keep], counts[keep]
        need = need[need != 366]

    missing = sorted(set(np.unique(need).tolist()) - set(unique_have.tolist()))

    if missing:
        raise ValueError(
            f"Baseline {baseline_start} to {baseline_end} covers only "
            f"{len(unique_have)} of the {len(np.unique(need))} {period} groups "
            f"present in the data, so {len(missing)} would have no climatology "
            f"and return NaN (first missing: {missing[:5]}). "
            f"Use a baseline spanning at least a full year within {coverage}."
        )

    thin = unique_have[counts < min_samples]
    if thin.size:
        raise ValueError(
            f"Baseline {baseline_start} to {baseline_end} leaves {thin.size} "
            f"{period} group(s) with fewer than {min_samples} samples "
            f"(first: {thin[:5].tolist()}), which yields an undefined standard "
            f"deviation and an all-NaN result. Use a longer baseline — at least "
            f"{min_samples} years for a {period} climatology."
        )


def check_download_size(
    ds: xr.Dataset | xr.DataArray,
    max_elements: int = MAX_DOWNLOAD_ELEMENTS,
) -> None:
    """Check that a dataset is small enough to materialize for download.

    Raises ValueError if the total number of elements exceeds the limit.
    """
    if isinstance(ds, xr.DataArray):
        total = ds.size
    else:
        total = sum(ds[v].size for v in ds.data_vars)

    if total > max_elements:
        est_gb = total * 4 / (1024**3)  # float32 estimate
        max_gb = max_elements * 4 / (1024**3)
        raise ValueError(
            f"Dataset too large to download: ~{est_gb:.1f} GB estimated "
            f"({total:,} elements). Maximum is ~{max_gb:.1f} GB "
            f"({max_elements:,} elements). Apply spatial/temporal subsetting first."
        )
