"""hoopvision.learned: pure-numpy parts always; model parts skip without torch/ultralytics or weights."""
import os

import numpy as np
import pytest

from hoopvision.learned import available, find_weights
from hoopvision.learned.detector import best_ball, boxes_to_detections
from hoopvision.learned.pose import Person, select_shooter


def test_registry_and_lazy_import():
    av = available()
    assert {"coco", "basketball", "finetuned", "pose"} <= set(av)
    assert find_weights("no-such-model") is None


def test_boxes_to_detections():
    d = boxes_to_detections(np.array([[10, 20, 30, 60], [0, 0, 8, 8]]), [0.4, 0.9], ["ball", "rim"])
    assert d[0].score == 0.9 and d[0].label == "rim"          # sorted by score
    b = d[1]
    assert np.allclose(b.center, [20, 40]) and b.diameter == 20 and b.blur_len == 20
    assert abs(b.blur_dir - np.pi / 2) < 1e-9                  # tall box -> vertical blur
    assert np.allclose(best_ball(d), [20, 40])
    assert np.all(np.isnan(best_ball(d[:1])))


def _person(x0, y0, x1, y1, wrist=None):
    k = np.full((17, 2), np.nan)
    if wrist is not None:
        k[10] = wrist
    return Person(np.array([x0, y0, x1, y1], float), k, np.ones(17), 0.9)


def test_select_shooter_nearest_ball_and_tracking():
    a, b = _person(0, 0, 50, 150), _person(300, 0, 350, 150, wrist=(320, 20))
    assert select_shooter([a, b], np.array([330.0, 10.0]), None) is b
    assert select_shooter([a, b], np.array([1000.0, 10.0]), None) is None   # ball far from everyone
    # ball unknown -> keep the previous shooter by IoU
    assert select_shooter([a, b], np.array([np.nan, np.nan]), np.array([305, 2, 352, 150.0])) is b


def _synthetic_frame():
    from hoopvision.data.render import Renderer
    from hoopvision.data.synthetic import ShooterProfile, sample_camera, sample_shot
    rng = np.random.default_rng(7000)
    gt = sample_shot(rng, ShooterProfile(), fps=60.0)
    cam = sample_camera(rng, shooter_pos=gt.shooter_pos)
    k = int(np.searchsorted(gt.times, 0.25))  # in flight
    img = Renderer(cam, rng=rng).frame(np.repeat(gt.ball[k][None], 5, 0), gt.skeleton[k])
    return img, cam.project(gt.ball[k][None])[0]


@pytest.mark.parametrize("name", ["basketball", "finetuned"])
def test_learned_detector_finds_synthetic_ball(name):
    pytest.importorskip("ultralytics")
    if find_weights(name) is None:
        pytest.skip(f"no weights for {name}")
    from hoopvision.learned import LearnedDetector
    img, uv = _synthetic_frame()
    det = LearnedDetector(name, conf=0.2)
    balls = det(img)
    assert balls and np.linalg.norm(balls[0].center - uv) < 6


def test_pose_on_real_arena_image():
    pytest.importorskip("ultralytics")
    if find_weights("pose") is None:
        pytest.skip("no pose weights")
    path = os.path.join(os.environ.get("HOOPVISION_LEARNED_SRC", "data/learned_src"),
                        "gitlab_deepsport_utilities/tests/input_imgs/game_94132_frame_idx_0.png")
    if not os.path.exists(path):
        pytest.skip("DeepSportradar sample image not present")
    import cv2
    from hoopvision.learned import PoseEstimator
    people = PoseEstimator()(cv2.imread(path))
    assert len(people) >= 5
    assert all(p.keypoints.shape == (17, 2) for p in people)
