"""One AprilCube tag search per camera frame for both cubes, limited to windows around their last poses (R260).

On October 9 each cube's aprilcube detector searched the whole 1280x720 L515 frame for tags (cv2.aruco detectMarkers: 13
adaptive-threshold passes, sub-pixel corners), ~72 ms per search, once per cube, so a result was 0.15-0.17 s old when it
arrived; when a cube showed no tag, aprilcube's sharpened retry searched the whole frame again (~0.3 s). Both cubes use the
same tag dictionary and detector settings, so SharedTagSearch:
  * runs the tag search ONCE per frame; each cube's estimator keeps the tags with its own ids (aprilcube filters by id);
  * searches only a window around each cube's last measured pose (its 60 mm box projected into the image, plus a margin;
    twice the margin unless its tags were found in the previous processed frame). A measured pose is aprilcube's estimate
    from tags or from its optical-flow corner tracking (not a pure Kalman prediction). The whole frame is searched when a
    searched cube has had no tag detection for STALE_S seconds (e.g. at the start, after an occlusion, after flow-only
    tracking, or right after the held cube, not searched while held, is released), so a lost or drifting cube is searched
    for everywhere;
  * limits aprilcube's sharpened retry for a cube to a window around its last measured pose, or aprilcube's own last pose
    (the retry's precondition), with FALLBACK_MARGIN_SCALE times the margin.
Contrast equalization (CLAHE) still runs on the whole frame and the detector settings are unchanged, so a tag inside a window
is found with the same corners as by a whole-frame search.

The last measured pose is kept here because aprilcube forgets a cube's pose after one missed frame when frames are more than
its 0.1 s prediction limit apart. Relies on aprilcube 80ed7c7's CubePoseEstimator: process_frame calls
self.detector.detectMarkers(enhanced) once with the whole enhanced frame and, only if that found none of its tags,
self.fallback_detector.detectMarkers(sharpened); results carry rvec / tvec (camera frame, mm); box_corners_3d, camera_matrix
and dist_coeffs.
"""
from __future__ import annotations

import cv2
import numpy as np


def _merge(windows, gap=16):
    """Merge windows (x0, y0, x1, y1) that overlap or are within gap pixels into their bounding boxes."""
    windows = list(windows)
    merged = True
    while merged:
        merged = False
        for i in range(len(windows)):
            for j in range(i + 1, len(windows)):
                a, b = windows[i], windows[j]
                if a[0] - gap <= b[2] and b[0] - gap <= a[2] and a[1] - gap <= b[3] and b[1] - gap <= a[3]:
                    windows[i] = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
                    del windows[j]
                    merged = True
                    break
            if merged:
                break
    return windows


def _refine_subpix(image, corners, params, marker_size):
    """OpenCV 4.11 ArucoDetector's CORNER_REFINE_SUBPIX step (non-Aruco3 path) on the whole image: per marker, cornerSubPix
    with window min(cornerRefinementWinSize, round(relativeCornerRefinmentWinSize x average module size))."""
    criteria = (cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, params.cornerRefinementMaxIterations,
                params.cornerRefinementMinAccuracy)
    out = []
    for c in corners:
        q = np.asarray(c, np.float32).reshape(4, 2)
        side = sum(float(np.sqrt(((q[k] - q[(k + 1) % 4]) ** 2).sum())) for k in range(4))
        module = side / (4 * (marker_size + 2 * params.markerBorderBits))
        win = min(max(1, int(round(params.relativeCornerRefinmentWinSize * module))), params.cornerRefinementWinSize)
        q = q.reshape(-1, 1, 2).copy()
        cv2.cornerSubPix(image, q, (win, win), (-1, -1), criteria)
        out.append(q.reshape(1, 4, 2))
    return out


def search(aruco, image, windows):
    """detectMarkers over the whole image (windows None) or over each window, with corners in whole-image pixels.

    In a window: OpenCV's min/maxMarkerPerimeterRate are fractions of the searched image's larger side, so they are rescaled
    to give the whole-image pixel limits (otherwise a small window accepts far smaller candidate outlines); and sub-pixel corner
    refinement is done afterwards on the whole image, as detectMarkers does, so a tag found in a window gets bit-identical
    corners (refining in window coordinates changes float rounding, which moved edge-on tags' corners by up to 2 px)."""
    if windows is None:
        corners, ids, rejected = aruco.detectMarkers(image)
        return list(corners), ids, list(rejected)
    params = aruco.getDetectorParameters()
    rate_min, rate_max, refine = params.minMarkerPerimeterRate, params.maxMarkerPerimeterRate, params.cornerRefinementMethod
    full = max(image.shape[:2])
    corners, ids, rejected = [], [], []
    for x0, y0, x1, y1 in windows:
        side = max(x1 - x0, y1 - y0)
        params.minMarkerPerimeterRate, params.maxMarkerPerimeterRate = rate_min * full / side, rate_max * full / side
        if refine == cv2.aruco.CORNER_REFINE_SUBPIX:
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE
        aruco.setDetectorParameters(params)
        try:
            c, i, r = aruco.detectMarkers(np.ascontiguousarray(image[y0:y1, x0:x1]))
        finally:
            params.minMarkerPerimeterRate, params.maxMarkerPerimeterRate, params.cornerRefinementMethod = rate_min, rate_max, refine
            aruco.setDetectorParameters(params)
        offset = np.array([x0, y0], dtype=np.float32)
        found = [q + offset for q in c]
        if refine == cv2.aruco.CORNER_REFINE_SUBPIX and found:
            found = _refine_subpix(image, found, params, aruco.getDictionary().markerSize)
        corners += found
        rejected += [q + offset for q in r]
        if i is not None:
            ids.append(i)
    return corners, (np.concatenate(ids) if ids else None), rejected


class SharedTagSearch:
    MIN_MARGIN_PX = 80          # window margin around the projected cube box (covers the 53 px adaptive-threshold window)
    REL_MARGIN = 0.5            # ... or half the box's image size, whichever is larger
    MISSED_MARGIN_SCALE = 2.0   # cube missed in the previous processed frame
    FALLBACK_MARGIN_SCALE = 2.0
    STALE_S = 1.0               # older measured poses do not define a window

    def __init__(self, estimators):
        self.estimators = dict(estimators)
        first = next(iter(self.estimators.values()))
        self.aruco = first.detector
        if any(e.config.dict_id != first.config.dict_id for e in self.estimators.values()):
            raise ValueError("SharedTagSearch needs every cube to use the same tag dictionary")
        for name, est in self.estimators.items():
            est.detector = _Primary(self)
            est.fallback_detector = _Fallback(self, name, est.fallback_detector)
        self.fresh = {name: False for name in self.estimators}   # tags found in the previous processed frame
        self.memory = {name: None for name in self.estimators}   # (rvec, tvec, frame time) of the last measured pose
        self.tag_time = {name: None for name in self.estimators} # frame time of the last tag detection
        self.active = list(self.estimators)
        self.timestamp = None
        self._cache_image = None
        self._cache = None
        self.last = dict(windows=None, pixels=0, fallback=[])

    def begin_frame(self, active, timestamp):
        """Cubes searched in this frame (the held cube is skipped by the caller) and the frame time."""
        self.active = list(active)
        self.timestamp = float(timestamp)
        self.last = dict(windows=None, pixels=0, fallback=[])
        self._cache_image = self._cache = None

    def end_frame(self, results):
        """results: {cube: aprilcube result} for the cubes searched in this frame. A cube not searched (held) forgets its pose:
        it moves with the hand."""
        for name in self.estimators:
            r = results.get(name)
            measured = r is not None and bool(r["success"]) and not r.get("predicted") and r.get("rvec") is not None
            self.fresh[name] = measured and r["n_tags"] > 0
            if r is None:
                self.memory[name] = self.tag_time[name] = None
                continue
            if measured:
                self.memory[name] = (np.asarray(r["rvec"], float).copy(), np.asarray(r["tvec"], float).copy(), self.timestamp)
            if self.fresh[name]:
                self.tag_time[name] = self.timestamp

    def stale(self, name):
        t = self.tag_time[name]
        return self.memory[name] is None or t is None or self.timestamp is None or self.timestamp - t > self.STALE_S

    def window(self, name, shape, scale=None, pose=None):
        """Image window around the cube's last measured pose (or the given (rvec, tvec)); None if neither. Margin scale:
        given, else 1 if the cube's tags were found in the previous processed frame and MISSED_MARGIN_SCALE otherwise."""
        est, mem = self.estimators[name], self.memory[name]
        if pose is None:
            if mem is None:
                return None
            pose = mem[:2]
        if scale is None:
            scale = 1.0 if self.fresh[name] else self.MISSED_MARGIN_SCALE
        pts, _ = cv2.projectPoints(est.box_corners_3d, pose[0], pose[1], est.camera_matrix, est.dist_coeffs)
        pts = pts.reshape(-1, 2)
        if not np.isfinite(pts).all():
            return None
        (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
        m = scale * max(self.MIN_MARGIN_PX, self.REL_MARGIN * max(x1 - x0, y1 - y0))
        h, w = shape[:2]
        x0, y0 = max(0, int(np.floor(x0 - m))), max(0, int(np.floor(y0 - m)))
        x1, y1 = min(w, int(np.ceil(x1 + m))), min(h, int(np.ceil(y1 + m)))
        return (x0, y0, x1, y1) if x1 - x0 >= 16 and y1 - y0 >= 16 else None

    def primary(self, enhanced):
        # Both cubes' process_frame calls pass the same enhanced frame: search it once.
        if self._cache_image is not None and self._cache_image.shape == enhanced.shape and np.array_equal(self._cache_image, enhanced):
            return self._cache
        windows = None
        if self.active and not any(self.stale(n) for n in self.active):
            windows = [self.window(n, enhanced.shape) for n in self.active]
            windows = None if any(w is None for w in windows) else _merge(windows)
        self._cache = search(self.aruco, enhanced, windows)
        self._cache_image = enhanced
        self.last["windows"] = windows
        self.last["pixels"] = int(enhanced.shape[0] * enhanced.shape[1]) if windows is None else int(
            sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in windows))
        return self._cache


class _Primary:
    def __init__(self, shared):
        self.shared = shared

    def detectMarkers(self, enhanced):
        return self.shared.primary(enhanced)


class _Fallback:
    def __init__(self, shared, name, aruco):
        self.shared, self.name, self.aruco = shared, name, aruco

    def detectMarkers(self, sharpened):
        s, est = self.shared, self.shared.estimators[self.name]
        prev = None if est.prev_rvec is None or est.prev_tvec is None else (est.prev_rvec, est.prev_tvec)
        window = s.window(self.name, sharpened.shape, scale=SharedTagSearch.FALLBACK_MARGIN_SCALE,
                          pose=None if s.memory[self.name] is not None else prev)
        self.shared.last["fallback"].append((self.name, window))
        return search(self.aruco, sharpened, None if window is None else [window])
