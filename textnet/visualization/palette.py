"""Color palette for network visualization."""

from typing import List

_BASE = [
    "#64FFDA",
    "#7C4DFF",
    "#FF6B6B",
    "#FFCA28",
    "#29B6F6",
    "#66BB6A",
    "#F06292",
    "#26A69A",
    "#AB47BC",
    "#FFA726",
]


def palette(n: int) -> List[str]:
    """Generate n colors from the base palette, cycling if needed."""
    return [_BASE[i % len(_BASE)] for i in range(n)]
