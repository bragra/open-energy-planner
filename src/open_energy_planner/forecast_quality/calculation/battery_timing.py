"""Estimate the portion of a battery charge step accrued before the hour boundary."""

BUCKET_HOURS = 5 / 60
HOUR_SUM_TOLERANCE_KWH = 0.001
MIN_SHIFT_KWH = 0.1
MAX_POWER_DISAGREEMENT_FRACTION = 0.15


def supported_shift(values, previous, current, direction):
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
