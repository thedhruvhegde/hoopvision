r"""A small painter's-algorithm renderer for synthetic shot videos (OpenCV).

Primitives (polygons, thick segments, discs) are projected with the exact
pinhole model and drawn far-to-near by camera depth, which reproduces the
occlusions that matter: the ball passing in front of / behind the rim and the
shooter's hands covering the ball at the set point.

Sensor effects:
  * motion blur: the ball is rendered at n_sub positions spread over the
    exposure time and alpha-averaged (box-filter temporal integration),
  * defocus/optics: Gaussian blur sigma ~ 0.6 px,
  * noise: additive Gaussian read noise + Poisson-like shot noise
    (variance proportional to intensity).

The projected ball outline is drawn as a circle of radius f r / Z.  (The exact
image of a sphere is an ellipse elongated radially by ~ 1/cos(alpha), alpha the
off-axis angle -- a < 3 % effect inside a 70 deg FOV, which the size noise model
covers.)
"""
from __future__ import annotations

import cv2
import numpy as np

from .. import constants as C
from ..geometry.camera import Camera

LIMBS = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (11, 12), (5, 11), (6, 12),
         (11, 13), (13, 15), (12, 14), (14, 16)]


class Renderer:
    def __init__(self, cam: Camera, rng=None, noise_sigma=3.0, n_sub=5, exposure=1 / 240,
                 floor_bgr=(95, 140, 190), wall_bgr=(70, 60, 55)):
        self.cam = cam
        self.rng = np.random.default_rng(0) if rng is None else rng
        self.noise = noise_sigma
        self.n_sub = n_sub
        self.exposure = exposure
        self.ss = 2  # supersampling factor for anti-aliasing
        self.background = self._static_background(floor_bgr, wall_bgr)

    # ------------------------------------------------------------- helpers
    def _px(self, X):
        uv, Z = self.cam.project(np.atleast_2d(X), return_depth=True)
        return uv * self.ss, Z

    def _poly(self, img, X, color):
        uv, Z = self._px(X)
        if np.any(Z <= 0.05):
            return
        cv2.fillPoly(img, [np.round(uv * 16).astype(np.int32)], color, lineType=cv2.LINE_AA, shift=4)

    def _seg(self, img, A, B, color, width_m):
        uv, Z = self._px(np.vstack([A, B]))
        if np.any(Z <= 0.05):
            return
        th = max(1, int(round(self.cam.f * self.ss * width_m / Z.mean())))
        p = np.round(uv * 16).astype(np.int32)
        cv2.line(img, tuple(p[0]), tuple(p[1]), color, th, cv2.LINE_AA, shift=4)

    def _static_background(self, floor_bgr, wall_bgr):
        W, H = self.cam.width * self.ss, self.cam.height * self.ss
        img = np.zeros((H, W, 3), np.uint8)
        img[:] = wall_bgr
        big = 40.0
        floor = np.array([[-big, -1.2, 0], [big, -1.2, 0], [big, big, 0], [-big, big, 0]])
        self._clip_poly(img, floor, floor_bgr)
        wall = np.array([[-big, -1.2, 0], [big, -1.2, 0], [big, -1.2, 12], [-big, -1.2, 12]])
        self._clip_poly(img, wall, wall_bgr)
        # court lines (baseline, lane, free-throw line, 3-pt arc)
        white = (235, 235, 235)
        lines = [([-7.5, -1.2, 0], [7.5, -1.2, 0]), ([-2.44, -1.2, 0], [-2.44, 4.6, 0]),
                 ([2.44, -1.2, 0], [2.44, 4.6, 0]), ([-2.44, 4.6, 0], [2.44, 4.6, 0])]
        for A, B in lines:
            self._clip_seg(img, np.array(A, float), np.array(B, float), white, 0.05)
        a = np.linspace(-1.2, 1.2, 60)
        arc = np.column_stack([7.24 * np.sin(a), 7.24 * np.cos(a), np.zeros_like(a)])
        for A, B in zip(arc[:-1], arc[1:]):
            self._clip_seg(img, A, B, white, 0.05)
        # stanchion / support arm behind the board
        self._clip_seg(img, np.array([0, -1.15, 0.0]), np.array([0, -1.15, 3.3]), (40, 40, 45), 0.15)
        self._clip_seg(img, np.array([0, -1.15, 3.3]), np.array([0, C.BACKBOARD_Y - 0.05, 3.3]), (40, 40, 45), 0.08)
        return img

    def _clip_poly(self, img, X, color, n=40):
        """Polygon clipped against the near plane by subdivision (large floor quads)."""
        pts = []
        for i in range(len(X)):
            A, B = X[i], X[(i + 1) % len(X)]
            for s in np.linspace(0, 1, n, endpoint=False):
                P = A + s * (B - A)
                if self.cam.to_camera(P)[0, 2] > 0.2:
                    pts.append(P)
        if len(pts) >= 3:
            uv, _ = self._px(np.array(pts))
            uv = np.clip(uv, -1e5, 1e5)
            hull = cv2.convexHull(np.round(uv * 16).astype(np.int32))
            cv2.fillPoly(img, [hull], color, lineType=cv2.LINE_AA, shift=4)

    def _clip_seg(self, img, A, B, color, w):
        Za, Zb = self.cam.to_camera(np.vstack([A, B]))[:, 2]
        if Za <= 0.2 and Zb <= 0.2:
            return
        if Za <= 0.2 or Zb <= 0.2:
            s = (0.2 - Za) / (Zb - Za)
            M = A + s * (B - A)
            A, B = (M, B) if Za <= 0.2 else (A, M)
        self._seg(img, A, B, color, w)

    # ------------------------------------------------------------- frame
    def frame(self, ball_positions_exposure: np.ndarray | None, skeleton: np.ndarray | None,
              ball_visible: bool = True) -> np.ndarray:
        img = self.background.copy()
        prims = []  # (depth, kind, payload)
        cam = self.cam
        # backboard: white board, black outline, inner box
        bb = C.backboard_points_world()
        zb = cam.to_camera(bb)[:, 2].mean()
        prims.append((zb + 0.02, "board", bb))
        # rim segments (for correct ball-rim occlusion)
        rim = C.rim_points_world(48)
        rim_outer = rim * [1 + C.RIM_TUBE_RADIUS / C.RIM_RADIUS, 1 + C.RIM_TUBE_RADIUS / C.RIM_RADIUS, 1]
        for i in range(len(rim)):
            A, B = rim_outer[i], rim_outer[(i + 1) % len(rim)]
            prims.append((cam.to_camera((A + B)[None] / 2)[0, 2], "seg", (A, B, (20, 90, 235), 2 * C.RIM_TUBE_RADIUS)))
        # rim bracket
        prims.append((cam.to_camera(np.array([[0, -0.3, C.RIM_HEIGHT]]))[0, 2], "seg",
                      (np.array([0, -C.RIM_RADIUS - 0.01, C.RIM_HEIGHT]), np.array([0, C.BACKBOARD_Y, C.RIM_HEIGHT - 0.05]),
                       (20, 90, 235), 0.03)))
        # net: 12 strings from rim to a smaller ring 0.4 m below
        a = np.linspace(0, 2 * np.pi, 12, endpoint=False)
        for ai in a:
            A = np.array([C.RIM_RADIUS * np.cos(ai), C.RIM_RADIUS * np.sin(ai), C.RIM_HEIGHT])
            B = np.array([0.13 * np.cos(ai + 0.3), 0.13 * np.sin(ai + 0.3), C.RIM_HEIGHT - 0.42])
            prims.append((cam.to_camera((A + B)[None] / 2)[0, 2], "seg", (A, B, (230, 230, 230), 0.006)))
        # shooter
        if skeleton is not None:
            for i, j in LIMBS:
                A, B = skeleton[i], skeleton[j]
                w = 0.13 if (i, j) in [(5, 11), (6, 12), (5, 6), (11, 12)] else 0.085
                col = (150, 60, 30) if (i, j) in [(5, 11), (6, 12), (5, 6), (11, 12)] else (95, 110, 140)
                prims.append((cam.to_camera((A + B)[None] / 2)[0, 2] - 0.05, "seg", (A, B, col, w)))
            # torso fill + head
            torso = skeleton[[5, 6, 12, 11]]
            prims.append((cam.to_camera(torso).mean(0)[2], "poly", (torso, (150, 60, 30))))
            prims.append((cam.to_camera(skeleton[[0]])[0, 2], "disc", (skeleton[0] + [0, 0, 0.05], 0.11, (95, 110, 140))))
        # ball (exposure-averaged)
        if ball_positions_exposure is not None and ball_visible:
            prims.append((cam.to_camera(ball_positions_exposure.mean(0, keepdims=True))[0, 2], "ball", ball_positions_exposure))

        prims.sort(key=lambda p: -p[0])
        for _, kind, pay in prims:
            if kind == "board":
                # outer frame painted fully inside the edge: black board, white field inset
                self._poly(img, pay[:4], (25, 25, 25))
                wc = C.backboard_white_corners_plane()
                white = np.column_stack([wc[:, 0], np.full(4, C.BACKBOARD_Y), wc[:, 1]])
                self._poly(img, white, (245, 245, 245))
                q = pay[4:]  # shooter's square: stripe centred on the model rectangle
                for i in range(4):
                    self._seg(img, q[i], q[(i + 1) % 4], (25, 25, 25), C.BORDER_WIDTH)
            elif kind == "seg":
                self._seg(img, *pay)
            elif kind == "poly":
                self._poly(img, *pay)
            elif kind == "disc":
                uv, Z = self._px(pay[0])
                r = cam.f * self.ss * pay[1] / Z[0]
                cv2.circle(img, tuple(np.round(uv[0] * 16).astype(int)), int(r * 16), pay[2], -1, cv2.LINE_AA, 4)
            elif kind == "ball":
                img = self._draw_ball(img, pay)
        out = cv2.resize(img, (cam.width, cam.height), interpolation=cv2.INTER_AREA).astype(float)
        out = cv2.GaussianBlur(out, (0, 0), 0.6)
        out += self.rng.normal(0, 1, out.shape) * np.sqrt(self.noise ** 2 + 0.02 * out)
        return np.clip(out, 0, 255).astype(np.uint8)

    def _draw_ball(self, img, positions):
        """Temporal box-filter motion blur, computed only inside the ball's bounding crop."""
        uv, Z = self._px(positions)
        if np.any(Z <= 0.1):
            return img
        r = self.cam.f * self.ss * C.BALL_RADIUS / Z
        pad = int(np.ceil(r.max())) + 3
        x0 = max(int(np.floor(uv[:, 0].min())) - pad, 0)
        y0 = max(int(np.floor(uv[:, 1].min())) - pad, 0)
        x1 = min(int(np.ceil(uv[:, 0].max())) + pad, img.shape[1])
        y1 = min(int(np.ceil(uv[:, 1].max())) + pad, img.shape[0])
        if x1 <= x0 or y1 <= y0:
            return img
        crop = img[y0:y1, x0:x1]
        acc = np.zeros(crop.shape, float)
        alpha = np.zeros(crop.shape[:2], float)
        for (u, v), rr in zip(uv, r):
            layer = np.zeros(crop.shape, np.uint8)
            mask = np.zeros(crop.shape[:2], np.uint8)
            c = (int(round((u - x0) * 16)), int(round((v - y0) * 16)))
            R16 = int(rr * 16)
            th = max(1, int(rr / 10))
            cv2.circle(layer, c, R16, (25, 95, 215), -1, cv2.LINE_AA, 4)
            cv2.circle(mask, c, R16, 255, -1, cv2.LINE_AA, 4)
            cv2.ellipse(layer, c, (R16, R16 // 4), 30, 0, 360, (20, 40, 70), th, cv2.LINE_AA, 4)
            d = int(R16 * 0.7)
            cv2.line(layer, (c[0] - d, c[1] - d), (c[0] + d, c[1] + d), (20, 40, 70), th, cv2.LINE_AA, 4)
            m = mask / 255.0
            acc += layer * m[..., None]
            alpha += m
        a = np.clip(alpha / len(positions), 0, 1)[..., None]
        col = acc / np.maximum(alpha[..., None], 1e-9)
        img[y0:y1, x0:x1] = (crop * (1 - a) + col * a).astype(np.uint8)
        return img


def render_shot(cam: Camera, gt, rng=None, fps: float = 60.0, **kw):
    """Render all frames of a ShotGT; returns frames and per-frame 2-D ground truth."""
    r = Renderer(cam, rng=rng, **kw)
    frames = []
    T = len(gt.times)
    uv, Z = cam.project(gt.ball, return_depth=True)
    for k in range(T):
        # positions during the exposure window centred on the timestamp
        tk = gt.times[k]
        ts = tk + np.linspace(-r.exposure / 2, r.exposure / 2, r.n_sub)  # centred exposure
        P = np.column_stack([np.interp(ts, gt.times, gt.ball[:, j]) for j in range(3)])
        frames.append(r.frame(P, gt.skeleton[k]))
    diam = cam.f * C.BALL_DIAMETER / Z
    kp2d = cam.project(gt.skeleton.reshape(-1, 3)).reshape(T, 17, 2)
    return frames, {"ball_uv": uv, "ball_diam": diam, "keypoints": kp2d, "ball_depth": Z}
