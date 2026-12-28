"""Identify conservative household-only corrections for late battery charge counters."""

from datetime import UTC, datetime
from math import isfinite

from open_energy_planner.core.units import SECONDS_PER_HOUR
from open_energy_planner.forecast_quality.policy import HOUR
from open_energy_planner.history.model import MAX_CUMULATIVE_ENERGY_KWH

BUCKET_HOURS = 5 / 60
HOUR_SUM_TOLERANCE_KWH = 0.001
MIN_SHIFT_KWH = 0.1
MAX_POWER_DISAGREEMENT_FRACTION = 0.15


def boundary_shifts(rows, hourly_sums, direction):
    """Return supported shifts tied to both original hourly cumulative endpoints.

    Each wire row carries the boundary timestamp, the short-term sums and
    physical states at the end of the last and first buckets, and the three
    consecutive five-minute power means in W. Positive direction means charging.
    """
    if not isinstance(rows, list) or len(rows) > len(hourly_sums):
        return {}
    shifts, seen = {}, set()
    for row in rows:
        if (
            not isinstance(row, list)
            or len(row) != 8
            or not all(_bounded(item) for item in row[1:])
        ):
            continue
        stamp = row[0]
        if type(stamp) not in (int, float) or stamp < 0 or stamp % SECONDS_PER_HOUR:
            continue
        try:
            start = datetime.fromtimestamp(stamp, UTC)
        except (OverflowError, OSError, ValueError):
            continue
        if start in seen:
            shifts.pop(start, None)
            continue
        seen.add(start)
        previous = hourly_sums.get(start - HOUR)
        current = hourly_sums.get(start)
        if previous is not None and current is not None:
            amount = _supported_shift(row[1:], previous, current, direction)
            if amount:
                shifts[start] = [previous, current, amount]
    return shifts


def _bounded(value):
    """Exclude invalid JSON numbers, booleans and implausibly large wire values."""
    return (
        type(value) in (int, float) and abs(value) <= MAX_CUMULATIVE_ENERGY_KWH and isfinite(value)
    )


def _supported_shift(values, previous, current, direction):
    """Require a real first-bucket step and independently corroborated preceding charge."""
    before_sum, after_sum, before_meter, after_meter, early_w, late_w, next_w = values
    step = after_sum - before_sum
    if (
        abs(previous - before_sum) > HOUR_SUM_TOLERANCE_KWH
        or abs(step - (after_meter - before_meter)) > HOUR_SUM_TOLERANCE_KWH
        or step > current - previous + HOUR_SUM_TOLERANCE_KWH
    ):
        return None
    early, late, following = (
        power * direction * BUCKET_HOURS / 1000 for power in (early_w, late_w, next_w)
    )
    if min(early, late) <= 0:
        return None
    # Leave all following-bucket charge assigned to its recorded hour.
    shift = min(step, current - previous) - max(0, following)
    if (
        shift >= MIN_SHIFT_KWH
        and abs(early + late - shift) <= shift * MAX_POWER_DISAGREEMENT_FRACTION
    ):
        return shift
    return None
