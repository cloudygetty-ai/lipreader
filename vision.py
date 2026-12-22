"""Video -> aligned mouth crops, matching Auto-AVSR's training preprocessing.

25 fps -> MediaPipe face keypoints -> fill gaps -> smooth over 13 frames ->
similarity transform onto the mean face -> 88x88 grayscale around the mouth.
A second 88x88 stream keeps the whole face, for FLARE.
A lost face or a scene cut starts a new segment, so speakers never blend. Segments
where the lips don't open and close (photos, listeners, false faces) are dropped:
the models would otherwise invent words for them.
"""
import os
import urllib.request
from pathlib import Path

import cv2
import numpy as np

FPS, PS = 25, 256
HOME = Path(os.environ.get("LIPREADER_HOME", Path.home() / ".lipreader"))
MODELS = "https://storage.googleapis.com/mediapipe-models/"
FACE = "face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
MARKS = "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
TALKING = 0.005  # mean change in lip gap per 2 frames, as a share of face height; speech measured 0.010+
# Mean-face anchors: right eye, left eye, nose tip, mouth centre (256x256 reference)
REF = np.array([[102.0739, 94.2723], [156.3613, 93.5782], [129.0037, 135.9034], [129.3134, 157.8230]])


def frames(path, start=0.0, end=None):
    """Yield RGB frames resampled to exactly 25 fps, whatever the source rate."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Can't open {path}")
    src = cap.get(cv2.CAP_PROP_FPS) or FPS
    n, i, cur = 0, -1, None
    while end is None or start + n / FPS < end:
        want = int((start + (n + 0.5) / FPS) * src)
        while i < want:
            ok = cap.grab()
            if not ok:
                cap.release()
                return
            i += 1
            if i == want:
                ok, cur = cap.retrieve()
                if not ok:
                    return
        yield cv2.cvtColor(cur, cv2.COLOR_BGR2RGB)
        n += 1
    cap.release()


def asset(name):
    path = HOME / name.rsplit("/", 1)[1]
    if not path.exists():
        HOME.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODELS + name, path)
    return path.read_bytes()


class Faces:
    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self.mp = mp
        opts = lambda name: {"base_options": BaseOptions(model_asset_buffer=asset(name))}
        self.det = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(**opts(FACE), min_detection_confidence=0.5))
        self.marks = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(**opts(MARKS)))

    def close(self):
        self.det.close()
        self.marks.close()

    def talking(self, grays):
        """True when a real face is present and its lips open and close."""
        gaps = []
        for g in grays[::2]:
            data = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
            found = self.marks.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=data)).face_landmarks
            if found:
                d = lambda a, b: np.hypot(found[0][a].x - found[0][b].x, found[0][a].y - found[0][b].y)
                gaps.append(d(13, 14) / d(10, 152))
        return len(gaps) * 4 > len(grays) and np.abs(np.diff(gaps)).mean() > TALKING

    def inside(self, img, x, y, s):
        """Detect in one square region; coordinates come back in source pixels."""
        k = s / PS
        view = cv2.warpAffine(img, np.array([[1 / k, 0, -x / k], [0, 1 / k, -y / k]]), (PS, PS), flags=cv2.INTER_LINEAR)
        out = []
        for d in self.det.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=view)).detections:
            b = d.bounding_box
            out.append({"cx": x + (b.origin_x + b.width / 2) * k, "cy": y + (b.origin_y + b.height / 2) * k,
                        "w": b.width * k, "lm": np.array([[x + p.x * s, y + p.y * s] for p in d.keypoints[:4]])})
        return out

    def everywhere(self, img):
        """Whole frame, then overlapping tiles so distant faces are still found."""
        h, w = img.shape[:2]
        s = max(w, h)
        found = self.inside(img, (w - s) / 2, (h - s) / 2, s)
        if found:
            return found
        t = min(w, h) * 0.6
        for y in np.arange(0, h - t + 1, t / 2):
            for x in np.arange(0, w - t + 1, t / 2):
                for f in self.inside(img, x, y, t):
                    if all(dist(f, o) > f["w"] * 0.5 for o in found):
                        found.append(f)
        return found


def dist(a, b):
    return float(np.hypot(a["cx"] - b["cx"], a["cy"] - b["cy"]))


def segments(path, start=0.0, end=None, faces=None):
    """Yield (start second, uint8 mouth crops [T, 88, 88], face crops) for each unbroken view of one face."""
    faces = faces or Faces()
    last, miss, t0, buf = None, 0, 0.0, []

    def close():
        kept = buf[: len(buf) - min(miss, len(buf))]
        return (t0, *crop(kept)) if len(kept) >= 12 and faces.talking([k[0] for k in kept]) else None

    for i, img in enumerate(frames(path, start, end)):
        f = None
        if last:
            near = faces.inside(img, last["cx"] - last["w"] * 1.3, last["cy"] - last["w"] * 1.3, last["w"] * 2.6)
            f = min(near, key=lambda n: dist(n, last), default=None)
            if f and dist(f, last) > last["w"] * 0.6:
                f = None
        if not f and miss % 5 == 0:
            found = faces.everywhere(img)
            if found:
                f = min(found, key=lambda n: dist(n, last)) if last else max(found, key=lambda n: n["w"])
                if last and (dist(f, last) > last["w"] * 0.6 or abs(np.log(f["w"] / last["w"])) > 0.4):
                    if done := close():
                        yield done
                    buf = []
        if f:
            last, miss = f, 0
        else:
            miss += 1
            if miss > 10 and buf:
                if done := close():
                    yield done
                buf, miss = [], 1
        if not buf:
            if not f:
                continue
            t0 = start + i / FPS
        s = last["w"] * 2.6
        x, y, k = last["cx"] - s / 2, last["cy"] - s / 2, PS / s
        m = np.array([[k, 0, -x * k], [0, k, -y * k]])
        gray = cv2.cvtColor(cv2.warpAffine(img, m, (PS, PS), flags=cv2.INTER_LINEAR), cv2.COLOR_RGB2GRAY)
        buf.append((gray, None if f is None else (f["lm"] - [x, y]) * k, (x, y, k), (last["cx"], last["cy"], last["w"])))
    if done := close():
        yield done


def crop(buf):
    T = len(buf)
    # landmarks in source pixels, linearly filled where detection missed
    known = [i for i in range(T) if buf[i][1] is not None]
    src = np.array([buf[i][1] / buf[i][2][2] + buf[i][2][:2] for i in known]).reshape(len(known), 8)
    lm = np.stack([np.interp(np.arange(T), known, src[:, j]) for j in range(8)], 1).reshape(T, 4, 2)
    out, face = np.empty((2, T, 88, 88), np.uint8)
    boxes = np.array([b[3] for b in buf])
    for i, (gray, _, (x, y, k), _) in enumerate(buf):
        m = min(6, i, T - 1 - i)
        p = lm[i - m: i + m + 1].mean(0)
        p += lm[i].mean(0) - p.mean(0)
        a, b = p - p.mean(0), REF - REF.mean(0)
        c, d = np.array([(a * b).sum(), (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum()]) / (a * a).sum()
        R = np.array([[c, -d], [d, c]])
        off = REF.mean(0) - R @ p.mean(0)
        origin = np.round(R @ p[3] + off - 48) + 4
        # patch pixel -> source -> aligned 88x88
        out[i] = cv2.warpAffine(gray, np.c_[R / k, R @ [x, y] + off - origin], (88, 88), flags=cv2.INTER_LINEAR)
        # LRS-style face crop: 1.61 face widths, shifted down to keep the chin; middle 88 of 96 pixels
        cx, cy, w = boxes[i - m: i + m + 1].mean(0)
        z, sx, sy = 96 / (1.61 * w), cx - 0.805 * w, cy - 0.575 * w
        face[i] = cv2.warpAffine(gray, np.array([[z / k, 0, (x - sx) * z - 4], [0, z / k, (y - sy) * z - 4]]), (88, 88),
                                 flags=cv2.INTER_AREA)
    return out, face
