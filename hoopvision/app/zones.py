r"""Court zones for shot charts and FG% splits (world frame of ``hoopvision.constants``).

The floor position (x, y) is measured from the point below the rim centre, with
+y toward the free-throw line.  As ``constants`` notes, +x is the shooter's
LEFT when they face the basket (x = y cross z).

Distance bands use the horizontal distance r to the rim centre:
    "paint"  r < 2.5 m       (close shots, layups/floaters)
    "mid"    2.5 <= r < 6.75 (mid-range)
    "three"  r >= 6.75 m, or |x| >= 6.6 m in the corners (FIBA line).  Pass
             ``three_r`` for other courts (NBA 7.24 m, US high school 6.02 m).
Direction uses the angle a = atan2(x, y) from the rim's centre line:
    |a| < 22.5 deg -> "center";  22.5-60 -> "left/right wing";  > 60 -> "left/right baseline".
"""
from __future__ import annotations

import numpy as np

PAINT_R = 2.5
THREE_R = 6.75
CORNER_X = 6.6
ZONES = ["paint", "mid left baseline", "mid left wing", "mid center", "mid right wing", "mid right baseline",
         "three left corner", "three left wing", "three center", "three right wing", "three right corner"]


def direction(x: float, y: float) -> str:
    a = np.degrees(np.arctan2(x, y))
    side = "left" if a > 0 else "right"
    if abs(a) < 22.5:
        return "center"
    return f"{side} wing" if abs(a) < 60 else f"{side} baseline"


def court_zone(x: float, y: float, three_r: float = THREE_R, corner_x: float = CORNER_X) -> str:
    """Zone name of a floor point (see module docstring); "" for NaN input."""
    if not (np.isfinite(x) and np.isfinite(y)):
        return ""
    r = float(np.hypot(x, y))
    if r < PAINT_R:
        return "paint"
    d = direction(x, y)
    if r < three_r and abs(x) < corner_x:
        return f"mid {d}"
    return f"three {d.replace('baseline', 'corner')}"
