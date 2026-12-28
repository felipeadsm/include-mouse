"""Face landmark detection shared by the scripts, built on MediaPipe's Face Landmarker."""
import hashlib
import os
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

MODEL_URL = ('https://storage.googleapis.com/mediapipe-models/face_landmarker/'
             'face_landmarker/float16/1/face_landmarker.task')
MODEL_SHA256 = '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff'


def model_path():
    """Return the path to the model, downloading it (3.6 MB) the first time."""
    custom = os.environ.get('INCLUDE_MOUSE_MODEL')
    if custom:
        return Path(custom)

    path = Path.home() / '.cache' / 'include-mouse' / 'face_landmarker.task'
    if not path.exists():
        print('Downloading the face landmark model...')
        with urllib.request.urlopen(MODEL_URL, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
            raise RuntimeError('The downloaded face landmark model is corrupted. Try again.')
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix('.part')
        partial.write_bytes(data)
        partial.replace(path)
    return path


class FaceMesh:
    """Finds the 478 face landmarks (irises included) in each frame of a video."""

    def __init__(self):
        # The model goes in as bytes: MediaPipe may fail to open paths with accents on Windows
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=model_path().read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_tracking_confidence=0.5)
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_timestamp = -1

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._landmarker.close()

    def process(self, frame):
        """Return the landmarks of a BGR frame as an (478, 2) array of pixels, or None without a face."""
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        # MediaPipe requires timestamps that always increase
        self._last_timestamp = max(self._last_timestamp + 1, time.monotonic_ns() // 1_000_000)
        result = self._landmarker.detect_for_video(image, self._last_timestamp)

        if not result.face_landmarks:
            return None
        height, width = frame.shape[:2]
        # OpenCV only accepts int32 points
        return np.array([(p.x * width, p.y * height) for p in result.face_landmarks[0]]).astype(np.int32)
