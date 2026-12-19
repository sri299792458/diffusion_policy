"""CPU checks for thunder_state_policy/fast_detect.py (SharedTagSearch) with synthetic ArUco tags (cv2 only, no aprilcube)."""
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from diffusion_policy.real_world.thunder_state_policy import fast_detect as FD
from diffusion_policy.real_world.thunder_state_policy import r214 as R

DICT = cv2.aruco.DICT_4X4_100
K = np.array([[895.5, 0, 651.4], [0, 895.6, 360.5], [0, 0, 1.0]])
DIST = np.zeros(5)
BOX = np.array([[x, y, z] for z in (-30, 30) for y in (-30, 30) for x in (-30, 30)], dtype=float)   # 60 mm cube, mm


def scene():
    """1280x720 gray image with tag 11 near (300, 300) and tag 21 near (900, 400), 60 px each, on a mid-gray background."""
    img = np.full((720, 1280), 128, np.uint8)
    d = cv2.aruco.getPredefinedDictionary(DICT)
    for tag, (x, y) in ((11, (270, 270)), (21, (870, 370))):
        m = cv2.aruco.generateImageMarker(d, tag, 60)
        pad = np.full((84, 84), 255, np.uint8); pad[12:72, 12:72] = m
        img[y - 12:y + 72, x - 12:x + 72] = pad
    return img


def pose_at(u, v, z_mm=800.0):
    """Camera-frame pose (rvec, tvec mm) of a cube centred on pixel (u, v) at depth z."""
    return np.zeros(3), np.array([(u - K[0, 2]) * z_mm / K[0, 0], (v - K[1, 2]) * z_mm / K[1, 1], z_mm])


class CountingDetector:
    def __init__(self, params):
        self.det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICT), params)
        self.shapes = []

    def detectMarkers(self, image):
        self.shapes.append(image.shape)
        return self.det.detectMarkers(image)

    def getDetectorParameters(self):
        return self.det.getDetectorParameters()

    def getDictionary(self):
        return self.det.getDictionary()

    def setDetectorParameters(self, p):
        self.det.setDetectorParameters(p)


def estimators():
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.minMarkerPerimeterRate = 0.03
    est = {}
    for name in ('receptive', 'insertive'):
        est[name] = SimpleNamespace(config=SimpleNamespace(dict_id=DICT), detector=CountingDetector(params),
                                    fallback_detector=CountingDetector(params), box_corners_3d=BOX, camera_matrix=K,
                                    dist_coeffs=DIST, prev_rvec=None, prev_tvec=None)
    return est


def ids_corners(result):
    corners, ids, _ = result
    return {int(i): np.asarray(c, float).reshape(4, 2) for i, c in zip(np.asarray(ids).ravel(), corners)} if ids is not None else {}


def measured(rvec, tvec):
    return dict(success=True, predicted=False, n_tags=1, rvec=rvec, tvec=tvec)


class FastDetectTest(unittest.TestCase):
    def test_one_search_per_frame_whole_frame_first_then_windows_with_identical_corners(self):
        est = estimators(); real = est['receptive'].detector
        s = FD.SharedTagSearch(est)
        img = scene()
        whole = ids_corners(real.det.detectMarkers(img))
        self.assertEqual(set(whole), {11, 21})
        s.begin_frame(['receptive', 'insertive'], 0.0)
        a = est['receptive'].detector.detectMarkers(img.copy())          # each cube's process_frame passes its own copy
        b = est['insertive'].detector.detectMarkers(img.copy())
        self.assertIs(a, b)
        self.assertEqual(real.shapes, [(720, 1280)])                      # one whole-frame search (no poses yet)
        self.assertIsNone(s.last['windows'])
        s.end_frame({'receptive': measured(*pose_at(300, 300)), 'insertive': measured(*pose_at(900, 400))})
        s.begin_frame(['receptive', 'insertive'], 0.1)
        found = ids_corners(est['receptive'].detector.detectMarkers(img.copy()))
        self.assertEqual(len(s.last['windows']), 2)
        self.assertLess(s.last['pixels'], 0.25 * 720 * 1280)
        self.assertEqual(set(found), {11, 21})
        for t in found:
            np.testing.assert_array_equal(found[t], whole[t])            # bit-identical corners
        p = real.getDetectorParameters()                                  # window rescaling restored afterwards
        self.assertAlmostEqual(p.minMarkerPerimeterRate, 0.03)

    def test_held_cube_skipped_and_stale_poses_search_the_whole_frame(self):
        est = estimators(); real = est['receptive'].detector
        s = FD.SharedTagSearch(est)
        img = scene()
        s.begin_frame(['receptive', 'insertive'], 0.0)
        est['receptive'].detector.detectMarkers(img)
        s.end_frame({'receptive': measured(*pose_at(300, 300)), 'insertive': measured(*pose_at(900, 400))})
        s.begin_frame(['receptive'], 0.1)                                 # insertive held: not searched, forgets its pose
        est['receptive'].detector.detectMarkers(img)
        self.assertEqual(len(s.last['windows']), 1)
        s.end_frame({'receptive': measured(*pose_at(300, 300))})
        self.assertIsNone(s.memory['insertive'])
        s.begin_frame(['receptive', 'insertive'], 0.2)                    # released: whole frame
        est['receptive'].detector.detectMarkers(img)
        self.assertIsNone(s.last['windows'])
        s.end_frame({'receptive': dict(success=False, predicted=False, n_tags=0), 'insertive': measured(*pose_at(900, 400))})
        s.begin_frame(['receptive', 'insertive'], 0.3)                    # receptive missed once: wider window
        est['receptive'].detector.detectMarkers(img)
        w = s.last['windows']
        self.assertTrue(w is not None and len(w) == 2)
        s.end_frame({'receptive': dict(success=False, predicted=False, n_tags=0), 'insertive': measured(*pose_at(900, 400))})
        s.begin_frame(['receptive', 'insertive'], 0.2 + FD.SharedTagSearch.STALE_S + 0.05)   # receptive stale: whole frame
        est['receptive'].detector.detectMarkers(img)
        self.assertIsNone(s.last['windows'])
        self.assertEqual(real.shapes.count((720, 1280)), 3)

    def test_fallback_search_is_limited_to_the_cube_window(self):
        est = estimators()
        s = FD.SharedTagSearch(est)
        img = scene()
        s.begin_frame(['receptive', 'insertive'], 0.0)
        est['receptive'].detector.detectMarkers(img)
        s.end_frame({'receptive': measured(*pose_at(300, 300)), 'insertive': measured(*pose_at(900, 400))})
        s.begin_frame(['receptive', 'insertive'], 0.1)
        found = ids_corners(est['receptive'].fallback_detector.detectMarkers(img))
        self.assertEqual(set(found), {11})                                # only the receptive cube's surroundings
        (name, window), = s.last['fallback']
        self.assertEqual(name, 'receptive')
        self.assertLess((window[2] - window[0]) * (window[3] - window[1]), 0.5 * 720 * 1280)

    def test_flow_tracked_cube_keeps_its_window_until_no_tags_for_stale_s(self):
        est = estimators()
        s = FD.SharedTagSearch(est)
        img = scene()
        both = {'receptive': measured(*pose_at(300, 300)), 'insertive': measured(*pose_at(900, 400))}
        s.begin_frame(['receptive', 'insertive'], 0.0)
        est['receptive'].detector.detectMarkers(img)
        s.end_frame(both)
        flow = dict(both, insertive=dict(measured(*pose_at(905, 400)), n_tags=0))   # optical-flow pose, no tags
        for t in (0.1, 0.5, 0.9):
            s.begin_frame(['receptive', 'insertive'], t)
            est['receptive'].detector.detectMarkers(img)
            self.assertIsNotNone(s.last['windows'], t)
            s.end_frame(flow)
        s.begin_frame(['receptive', 'insertive'], 1.05)                   # no insertive tag for > STALE_S: whole frame
        est['receptive'].detector.detectMarkers(img)
        self.assertIsNone(s.last['windows'])

    def test_fallback_without_memory_uses_aprilcubes_own_last_pose(self):
        est = estimators()
        s = FD.SharedTagSearch(est)
        img = scene()
        s.begin_frame(['receptive', 'insertive'], 0.0)
        est['receptive'].prev_rvec, est['receptive'].prev_tvec = pose_at(300, 300)
        found = ids_corners(est['receptive'].fallback_detector.detectMarkers(img))
        self.assertEqual(set(found), {11})
        (name, window), = s.last['fallback']
        self.assertIsNotNone(window)

    def test_cube_estimator_drives_the_shared_search_and_logs_it(self):
        class FakeDetector:
            prev_rvec = prev_tvec = _prev_gray = _prev_corners_2d = _prev_corners_3d = None
            pose_filter = SimpleNamespace(reset=lambda: None)

            def process_frame(self, image, timestamp):
                return dict(success=True, T=np.eye(4), n_tags=2, reproj_error=0.3, predicted=False, rvec=np.zeros(3),
                            tvec=np.array([0.0, 0.0, 800.0]))

        class FakeSearch:
            def __init__(self):
                self.calls, self.last = [], dict(windows=[(0, 0, 10, 10)], pixels=100, fallback=[])

            def begin_frame(self, active, timestamp):
                self.calls.append(('begin', tuple(active), timestamp))

            def end_frame(self, results):
                self.calls.append(('end', tuple(sorted(results))))

        search = FakeSearch()
        est = R.CubeEstimator(np.eye(4), {'receptive': FakeDetector(), 'insertive': FakeDetector()}, [0, 1, 0], -0.6,
                              search=search)
        image, raws = np.zeros((4, 4, 3), np.uint8), []
        est.detect(image, 0.0); raws.append(est.last_raw)
        est.detect(image, 0.1, skip=('insertive',)); raws.append(est.last_raw)
        self.assertEqual(search.calls, [('begin', ('receptive', 'insertive'), 0.0), ('end', ('insertive', 'receptive')),
                                        ('begin', ('receptive',), 0.1), ('end', ('receptive',))])
        logged = R.frame_log_arrays([dict(frame_time=t, robot_time=t, q=np.zeros(6), detect_s=0.01, raw=raw)
                                     for t, raw in zip((0.0, 0.1), raws)])
        self.assertEqual(logged['frame_search_pixels'].tolist(), [100, 100])
        self.assertEqual(logged['frame_search_whole'].tolist(), [False, False])


if __name__ == '__main__':
    unittest.main()
