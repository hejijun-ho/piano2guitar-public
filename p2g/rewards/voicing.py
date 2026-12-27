"""Voicing metrics for guitar arrangements."""

from ..score import GRID, Tab


def doubling_density(tab: Tab) -> float:
    """Extra notes sharing an onset and pitch class, per quarter note.

    A C3/E3/G3/C4 voicing has one doubled note. A later C onset is a new
    attack. Group attacks on the same 1/12-quarter grid as listener_terms.
    """
    length = sum(bar.length for bar in tab.bars)
    if not length:
        return 0.0
    attacks = {(round(note.onset * GRID), note.pitch % 12) for note in tab.notes}
    return (len(tab.notes) - len(attacks)) / length
