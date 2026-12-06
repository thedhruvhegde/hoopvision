"""Physical constants and regulation court geometry (SI units throughout).

World frame W (right-handed, metres):
    origin  : on the floor, directly below the rim centre
    +z      : up (against gravity)
    +y      : from the backboard out toward the court (toward the free-throw line)
    +x      : along the baseline, completing the right-handed frame  (x = y cross z)

In this frame the rim centre is (0, 0, RIM_HEIGHT) and the backboard face is the
plane y = -RIM_CENTER_TO_BACKBOARD.
"""
from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------- gravity
G = 9.80665                       # standard gravity  [m/s^2]
GRAVITY = np.array([0.0, 0.0, -G])

# ------------------------------------------------------------------ the ball
BALL_CIRCUMFERENCE = 0.749        # size-7 (men's) ball, 29.5 in       [m]
BALL_DIAMETER = BALL_CIRCUMFERENCE / np.pi   # ~0.2384 m
BALL_RADIUS = BALL_DIAMETER / 2.0
BALL_MASS = 0.624                 # [kg]
AIR_DENSITY = 1.204               # sea level, 20 C                    [kg/m^3]
DRAG_COEFF = 0.47                 # smooth sphere, subcritical Re ~ 1e5
BALL_AREA = np.pi * BALL_RADIUS ** 2
# Quadratic-drag constant k in  a_drag = -k |v| v :  k = rho Cd A / (2 m)  [1/m]
DRAG_K = AIR_DENSITY * DRAG_COEFF * BALL_AREA / (2.0 * BALL_MASS)

# ------------------------------------------------------------------- the rim
RIM_HEIGHT = 3.048                # 10 ft                              [m]
RIM_INNER_DIAMETER = 0.4572       # 18 in
RIM_RADIUS = RIM_INNER_DIAMETER / 2.0
RIM_TUBE_RADIUS = 0.008           # radius of the rim's steel rod (~5/8 in dia)
RIM_CENTER_TO_BACKBOARD = 0.381   # 15 in from backboard face to rim centre
RIM_CENTER = np.array([0.0, 0.0, RIM_HEIGHT])
# Edge pixels of the rim sit on both sides of the steel tube; their mean lies on
# the tube's centre-line circle, which is what the calibration fits.
RIM_EDGE_RADIUS = RIM_RADIUS + RIM_TUBE_RADIUS

# ------------------------------------------------------------- the backboard
BACKBOARD_WIDTH = 1.829           # 6 ft
BACKBOARD_HEIGHT = 1.067          # 3.5 ft
BACKBOARD_BOTTOM = 2.900          # bottom edge height above floor
BACKBOARD_Y = -RIM_CENTER_TO_BACKBOARD
INNER_BOX_WIDTH = 0.610           # 24 in shooter's square
INNER_BOX_HEIGHT = 0.457          # 18 in
INNER_BOX_BOTTOM = RIM_HEIGHT     # bottom of the square is level with the rim
BORDER_WIDTH = 0.051              # 2 in painted border (outer frame and shooter's square)


def backboard_points_plane() -> np.ndarray:
    """The 8 backboard keypoints in backboard-plane coordinates (x, z) [m].

    Order: outer TL, TR, BR, BL, inner TL, TR, BR, BL (as seen from the court).
    Seen from the court (looking in -y), +x points to the viewer's LEFT because
    x = y cross z; we nevertheless name corners in world-x terms: "L" = -x.
    """
    hw, top, bot = BACKBOARD_WIDTH / 2, BACKBOARD_BOTTOM + BACKBOARD_HEIGHT, BACKBOARD_BOTTOM
    iw, itop, ibot = INNER_BOX_WIDTH / 2, INNER_BOX_BOTTOM + INNER_BOX_HEIGHT, INNER_BOX_BOTTOM
    return np.array([
        [-hw, top], [hw, top], [hw, bot], [-hw, bot],
        [-iw, itop], [iw, itop], [iw, ibot], [-iw, ibot],
    ], dtype=float)


def backboard_white_corners_plane() -> np.ndarray:
    """Corners of the white field inside the painted OUTER frame, (x, z) [m].

    The outer frame is painted fully inside the board edge, so the strong
    white-to-black transition sits BORDER_WIDTH inside the physical edge.
    Order matches backboard_points_plane()[:4].
    """
    w = BORDER_WIDTH
    hw, top, bot = BACKBOARD_WIDTH / 2 - w, BACKBOARD_BOTTOM + BACKBOARD_HEIGHT - w, BACKBOARD_BOTTOM + w
    return np.array([[-hw, top], [hw, top], [hw, bot], [-hw, bot]], dtype=float)


def backboard_keypoints_plane() -> np.ndarray:
    """The 8 DETECTABLE keypoints (x, z): white-field corners (4, strong
    white/black corners) + centre-line corners of the shooter's square (4)."""
    return np.vstack([backboard_white_corners_plane(), backboard_points_plane()[4:]])


def backboard_keypoints_world() -> np.ndarray:
    p = backboard_keypoints_plane()
    return np.column_stack([p[:, 0], np.full(len(p), BACKBOARD_Y), p[:, 1]])


def backboard_points_world() -> np.ndarray:
    """The 8 backboard keypoints as 3-D world points, shape (8, 3)."""
    p = backboard_points_plane()
    return np.column_stack([p[:, 0], np.full(len(p), BACKBOARD_Y), p[:, 1]])


def rim_points_world(n: int = 64) -> np.ndarray:
    """n points uniformly spaced on the rim's inner circle, shape (n, 3)."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([RIM_RADIUS * np.cos(a), RIM_RADIUS * np.sin(a),
                            np.full(n, RIM_HEIGHT)])


# Largest horizontal offset of the ball centre at the rim plane for which the
# ball cannot touch the rim (vertical-entry approximation).
SWISH_RADIUS = RIM_RADIUS - BALL_RADIUS - RIM_TUBE_RADIUS

# Minimum entry angle for the ball to fit through the hoop at all: the hoop's
# opening seen along the direction of travel is D_rim * sin(theta) (foreshortening)
# so we need D_rim sin(theta) > D_ball.
MIN_ENTRY_ANGLE = np.degrees(np.arcsin(BALL_DIAMETER / RIM_INNER_DIAMETER))
