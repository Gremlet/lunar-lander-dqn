"""Passenger comfort ratings for successful Lunar Lander flights."""


def calculate_score(
    value: float,
    tolerance: float,
    maximum: float,
    weight: float,
) -> float:
    if value <= tolerance:
        return weight
    if value >= maximum:
        return 0.0
    return weight * ((maximum - value) / (maximum - tolerance))


def passenger_rating(
    speed: float,
    tilt_deg: float,
    offset: float,
    gap_steps: int,
) -> float:
    return (
        calculate_score(speed, 0.03, 0.25, 4.0)
        + calculate_score(tilt_deg, 1, 10, 2.5)
        + calculate_score(offset, 0.05, 0.30, 2.0)
        + calculate_score(gap_steps, 2, 30, 1.5)
    )
