"""How large a picture becomes."""
MOST_TIMES = 4
MOST = 2560         # the longest side it can take. A larger picture is sharp enough, and wouldn't fit on a card of 8 GB


def target(w, h, longest):
    """The new size, even on both sides. A large picture keeps its own and only becomes sharper. None: too large."""
    if max(w, h) > MOST:
        return None
    times = max(1, min(MOST_TIMES, longest / max(w, h)))
    return tuple(max(s, round(s * times / 2) * 2) + (max(s, round(s * times / 2) * 2) % 2) for s in (w, h))
