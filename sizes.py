"""How large a picture becomes."""
MOST_TIMES = 4


def target(w, h, longest):
    """The new size, even on both sides, or None when it is large enough already to not be worth it."""
    times = min(MOST_TIMES, longest / max(w, h))
    if times < 1.25:
        return None
    return max(2, round(w * times / 2) * 2), max(2, round(h * times / 2) * 2)
