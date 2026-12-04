"""Camera handling and ArUco marker detection, shared by the simulator and the real G1."""
import sys
import threading

try:
    import cv2
    import cv2.aruco as aruco
except ImportError:
    sys.exit("ArUco detection needs OpenCV contrib: pip install opencv-contrib-python")

WINDOW_NAME = "ArUco camera (press Q to close)"


def make_detector():
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    return aruco.ArucoDetector(dictionary, aruco.DetectorParameters())


def process_camera_frame(frame, detector, previous_ids, is_configured):
    """Draw marker outlines and IDs, print newly visible markers, and show the frame.

    Returns ({marker_id: {"center_error", "width_ratio"}}, quit_requested).
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)
    current_ids = set() if ids is None else {int(marker_id) for marker_id in ids.flatten()}
    for marker_id in sorted(current_ids - previous_ids):
        print(
            f"[ARUCO] Detected: ID {marker_id} | Action configured: "
            f"{str(is_configured(marker_id)).lower()}",
            flush=True,
        )
    previous_ids.clear()
    previous_ids.update(current_ids)

    width = frame.shape[1]
    observations = {}
    if ids is not None:
        aruco.drawDetectedMarkers(frame, corners, ids)
        for marker_corners, marker_id in zip(corners, ids.flatten()):
            points = marker_corners.reshape(4, 2).astype("int32")
            marker_id = int(marker_id)
            label_x = int(points[:, 0].min())
            label_y = max(20, int(points[:, 1].min()) - 8)
            cv2.putText(
                frame,
                str(marker_id),
                (label_x, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            observations[marker_id] = {
                # -1 = marker at the left edge, 0 = centred, +1 = right edge
                "center_error": (float(points[:, 0].mean()) - width / 2) / (width / 2),
                # marker width as a fraction of the frame width (bigger = closer)
                "width_ratio": float(points[:, 0].max() - points[:, 0].min()) / width,
            }

    cv2.imshow(WINDOW_NAME, frame)
    return observations, cv2.waitKey(1) & 0xFF == ord("q")


class Camera:
    """Keeps the latest marker observations from whichever thread delivers frames.

    The simulator uses start_stream(url), which reads frames in its own thread.
    The real G1 pushes frames in with handle_frame() from its WebRTC video track.
    """

    def __init__(self, is_configured=None):
        self.is_configured = is_configured or (lambda marker_id: False)
        self.detector = make_detector()
        self.stop_event = threading.Event()  # set when Q is pressed or the camera fails
        self.first_frame = threading.Event()
        self.errors = []
        self._previous_ids = set()
        self._lock = threading.Lock()
        self._frame_id = 0
        self._observations = {}
        self._thread = None

    def handle_frame(self, frame):
        observations, quit_requested = process_camera_frame(
            frame, self.detector, self._previous_ids, self.is_configured
        )
        with self._lock:
            self._frame_id += 1
            self._observations = observations
        self.first_frame.set()
        if quit_requested:
            self.stop_event.set()

    def latest(self):
        """Return (frame_id, observations) of the newest processed frame."""
        with self._lock:
            return self._frame_id, dict(self._observations)

    def fail(self, message):
        self.errors.append(message)
        self.stop_event.set()

    def raise_if_failed(self):
        if self.errors:
            raise RuntimeError(self.errors[0])

    def wait_first_frame(self, timeout, source="camera"):
        if not self.first_frame.wait(timeout=timeout):
            self.raise_if_failed()
            raise TimeoutError(f"Timed out waiting for the {source}'s first frame.")
        self.raise_if_failed()

    def start_stream(self, url, source="simulator camera"):
        """Read frames from a video URL in a background thread."""

        def loop():
            capture = cv2.VideoCapture(url)
            if not capture.isOpened():
                self.fail(f"Could not open the {source} stream.")
                return
            try:
                while not self.stop_event.is_set():
                    ok, frame = capture.read()
                    if not ok:
                        if not self.stop_event.is_set():
                            self.fail(f"{source.capitalize()} stream ended.")
                        break
                    self.handle_frame(frame)
            except Exception as exc:
                self.fail(str(exc))
            finally:
                capture.release()
                cv2.destroyAllWindows()

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def close(self):
        self.stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
