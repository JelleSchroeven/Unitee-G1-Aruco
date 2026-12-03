import asyncio
import sys, time, math, threading
try:
    import cv2
    import cv2.aruco as aruco
except ImportError:
    sys.exit("ArUco detection needs OpenCV contrib: pip install opencv-contrib-python")

sys.path.append(r"C:\Users\Jelle\Desktop\School\Unitee-G1-Arucao\robotSimulatorAPI\python")
from botopia import RemoteSession
from aruco_actions import ARUCO_ACTIONS

SESSION = "7LRZUW"   # check the code on the simulator page, it changes per session
CAMERA_SOURCE = 0  # 0 = simulator, 1 = real G1 access point
s = RemoteSession("https://robotics.dinno.be/api/index.php", SESSION)

def process_camera_frame(frame, detector, previous_ids):
    """Draw marker outlines and IDs, print newly visible markers, and show the frame."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)
    current_ids = set() if ids is None else {int(marker_id) for marker_id in ids.flatten()}
    for marker_id in sorted(current_ids - previous_ids):
        action_configured = action_for_marker(marker_id) is not None
        print(
            f"[ARUCO] Detected: ID {marker_id} | Action configured: "
            f"{str(action_configured).lower()}",
            flush=True,
        )
    previous_ids.clear()
    previous_ids.update(current_ids)

    width = frame.shape[1]
    observations = {}
    if ids is not None:
        for marker_corners, marker_id in zip(corners, ids.flatten()):
            points = marker_corners.reshape(4, 2).astype("int32")
            cv2.polylines(frame, [points], True, (0, 255, 0), 2)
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
                "center_error": (float(points[:, 0].mean()) - width / 2) / (width / 2),
                "width_ratio": float(points[:, 0].max() - points[:, 0].min()) / width,
            }

    cv2.imshow("ArUco camera (press Q to close)", frame)
    return observations, cv2.waitKey(1) & 0xFF == ord("q")


def action_for_marker(marker_id):
    """Return a configured walk-to-marker action, if one is assigned."""
    action = ARUCO_ACTIONS.get(marker_id)
    if action is None:
        return None
    if action.get("action") != "walk_to_marker":
        raise ValueError(f"Unsupported action for ArUco marker {marker_id}: {action.get('action')}")
    return action


def velocity_for_marker(observation, action):
    """Return forward/yaw velocity; stop when centered marker reaches its configured size."""
    if observation is None or observation["width_ratio"] >= action["stop_width_ratio"]:
        return 0.0, 0.0, observation is not None

    center_error = observation["center_error"]
    if abs(center_error) > action["center_tolerance"]:
        yaw_rate = max(-action["turn_speed"], min(action["turn_speed"], -center_error * action["turn_speed"]))
        return 0.0, yaw_rate, False
    return action["forward_speed"], 0.0, False


def action_config_for_visible_marker(observations):
    """Select the first configured walk-to-marker action visible in the current frame."""
    for marker_id in sorted(observations):
        action = action_for_marker(marker_id)
        if action is not None:
            return marker_id, action, observations[marker_id]
    return None


def confirmed_action_for_frame(observations, frame_id, state, required_frames=3):
    """Return a configured action only after it appears in consecutive fresh frames."""
    if frame_id == state["frame_id"]:
        return state["confirmed"]

    state["frame_id"] = frame_id
    visible = action_config_for_visible_marker(observations)
    if visible is None:
        state["candidate_id"] = None
        state["count"] = 0
        state["confirmed"] = None
        return None

    marker_id = visible[0]
    if marker_id == state["candidate_id"]:
        state["count"] += 1
    else:
        state["candidate_id"] = marker_id
        state["count"] = 1
        state["confirmed"] = None

    if state["count"] >= required_frames:
        state["confirmed"] = visible
    return state["confirmed"]


def run_simulator_to_marker():
    """Show the camera before moving, then run the initial path and approach a marker."""
    stop_event = threading.Event()
    first_frame_ready = threading.Event()
    latest = {"frame_id": 0, "observations": {}}
    observations_lock = threading.Lock()
    camera_errors = []

    def camera_loop():
        camera = cv2.VideoCapture(s.stream_url(fps=10, width=640))
        if not camera.isOpened():
            camera_errors.append("Could not open the simulator camera stream.")
            stop_event.set()
            return
        dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
        detector = aruco.ArucoDetector(dictionary, aruco.DetectorParameters())
        previous_ids = set()
        try:
            while not stop_event.is_set():
                ok, frame = camera.read()
                if not ok:
                    if not stop_event.is_set():
                        camera_errors.append("Simulator camera stream ended.")
                    stop_event.set()
                    break
                detected, quit_requested = process_camera_frame(frame, detector, previous_ids)
                with observations_lock:
                    latest["frame_id"] += 1
                    latest["observations"] = detected
                first_frame_ready.set()
                if quit_requested:
                    stop_event.set()
        except Exception as exc:
            camera_errors.append(str(exc))
            stop_event.set()
        finally:
            camera.release()
            cv2.destroyAllWindows()

    camera_thread = threading.Thread(target=camera_loop, daemon=True)
    camera_thread.start()
    active_marker = None
    target_acquired = False
    action_deadline = None
    last_command = None
    last_command_at = 0.0
    try:
        if not first_frame_ready.wait(timeout=10):
            if camera_errors:
                raise RuntimeError(camera_errors[0])
            raise TimeoutError("Timed out waiting for the simulator camera's first frame.")
        if stop_event.is_set():
            return False

        # Show the live camera before starting the robot's movement.
        if not fsm(200, wait_for={200, 500}, settle=2):
            raise RuntimeError("Could not reach walk mode, see the printed state above.")
        yaw0 = pose()["yaw"]
        walk_distance(1)
        if not turn_to(yaw0 + math.pi):
            return False

        confirmation = {
            "frame_id": 0,
            "candidate_id": None,
            "count": 0,
            "confirmed": None,
        }
        with observations_lock:
            action_start_frame = latest["frame_id"]

        while not stop_event.is_set():
            with observations_lock:
                frame_id = latest["frame_id"]
                observations = latest["observations"]
            visible = None
            if frame_id > action_start_frame:
                visible = confirmed_action_for_frame(observations, frame_id, confirmation)
            if visible is None:
                if target_acquired:
                    command = (0.0, 0.0)
                else:
                    if action_deadline is None:
                        action_deadline = time.monotonic() + ARUCO_ACTIONS[0]["search_timeout_seconds"]
                    command = (ARUCO_ACTIONS[0]["search_forward_speed"], 0.0)
            else:
                marker_id, marker_action, observation = visible
                if marker_id != active_marker:
                    active_marker = marker_id
                    target_acquired = True
                    action_deadline = time.monotonic() + marker_action["timeout_seconds"]
                    print(
                        f"[ARUCO] Action started: ID {marker_id} | "
                        f"{marker_action['action']}",
                        flush=True,
                    )
                vx, wz, reached = velocity_for_marker(observation, marker_action)
                command = (vx, wz)
                if reached:
                    print(f"[ARUCO] Reached marker {marker_id}; stopping.", flush=True)
                    return True
            now = time.monotonic()
            if active_marker is not None and action_deadline is not None and now >= action_deadline:
                raise TimeoutError(f"Timed out while approaching ArUco marker {active_marker}.")
            if not target_acquired and action_deadline is not None and now >= action_deadline:
                print("[ARUCO] Marker 0 was not found during the search; stopping.", flush=True)
                return False
            if not target_acquired and visible is None and last_command is None:
                print(
                    "[ARUCO] Waiting for marker 0 in 3 fresh frames; "
                    "unconfigured markers do not trigger actions.",
                    flush=True,
                )
            if command != last_command or (command != (0.0, 0.0) and now - last_command_at >= 0.15):
                velocity(vx=command[0], wz=command[1], duration=0.3)
                last_command, last_command_at = command, now
            time.sleep(0.15)
        if camera_errors:
            raise RuntimeError(camera_errors[0])
        return False
    finally:
        velocity(0, 0, 0, duration=0.3)
        stop_event.set()
        camera_thread.join(timeout=3)


async def detect_webrtc_aruco():
    """Read the real G1 camera and execute its configured marker action over WebRTC."""
    try:
        from unitree_webrtc_connect.webrtc_driver import (
            UnitreeWebRTCConnection,
            WebRTCConnectionMethod,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Real G1 mode needs unitree_webrtc_connect: "
            "pip install unitree_webrtc_connect"
        ) from exc

    conn = UnitreeWebRTCConnection(WebRTCConnectionMethod.LocalAP)
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    detector = aruco.ArucoDetector(dictionary, aruco.DetectorParameters())
    previous_ids = set()
    stop_event = asyncio.Event()
    active_marker = None
    last_command = None
    last_command_at = 0.0
    target_acquired = False
    loop = asyncio.get_running_loop()
    action_deadline = None
    confirmation = {
        "frame_id": 0,
        "candidate_id": None,
        "count": 0,
        "confirmed": None,
    }

    async def receive_camera(track):
        nonlocal active_marker, last_command, last_command_at, action_deadline, target_acquired
        while not stop_event.is_set():
            frame = await track.recv()
            image = frame.to_ndarray(format="bgr24")
            observations, quit_requested = process_camera_frame(image, detector, previous_ids)
            confirmation["frame_id"] += 1
            visible = confirmed_action_for_frame(
                observations,
                confirmation["frame_id"],
                confirmation,
            )
            command = (0.0, 0.0)
            if visible is not None:
                marker_id, action, observation = visible
                if marker_id != active_marker:
                    active_marker = marker_id
                    target_acquired = True
                    action_deadline = loop.time() + action["timeout_seconds"]
                    print(
                        f"[ARUCO] Action started: ID {marker_id} | "
                        f"{action['action']}",
                        flush=True,
                    )
                if action_deadline is not None and loop.time() >= action_deadline:
                    print(f"[ARUCO] Timed out approaching marker {marker_id}; stopping.", flush=True)
                    stop_event.set()
                    break
                vx, wz, reached = velocity_for_marker(observation, action)
                command = (vx, wz)
                if reached:
                    print(f"[ARUCO] Reached marker {marker_id}; stopping.", flush=True)
                    stop_event.set()
            elif not target_acquired:
                search_action = ARUCO_ACTIONS[0]
                command = (search_action["search_forward_speed"], 0.0)
                if action_deadline is None:
                    action_deadline = loop.time() + search_action["search_timeout_seconds"]
                if action_deadline is not None and loop.time() >= action_deadline:
                    print("[ARUCO] Marker 0 was not found during the search; stopping.", flush=True)
                    stop_event.set()
            elif active_marker is not None:
                print("[ARUCO] Target marker lost; stopping until it is visible again.", flush=True)
                active_marker = None
            if target_acquired and action_deadline is not None and loop.time() >= action_deadline:
                print("[ARUCO] Timed out approaching the target; stopping.", flush=True)
                stop_event.set()

            now = loop.time()
            if command != last_command or (command != (0.0, 0.0) and now - last_command_at >= 0.15):
                await conn.datachannel.pub_sub.publish_request_new(
                    "rt/api/sport/request",
                    {
                        "api_id": 7105,
                        "parameter": {
                            "velocity": [command[0], 0.0, command[1]],
                            "duration": 0.3,
                        },
                    },
                )
                last_command, last_command_at = command, now
            if quit_requested:
                stop_event.set()
        stop_event.set()

    await conn.connect()
    print(
        "[WEBRTC] Connected in LocalAP mode. Put the G1 in a safe walking state, "
        "clear the area, and press Q to exit.",
        flush=True,
    )
    try:
        conn.video.switchVideoChannel(True)
        conn.video.add_track_callback(receive_camera)
        await stop_event.wait()
    finally:
        try:
            await conn.datachannel.pub_sub.publish_request_new(
                "rt/api/sport/request",
                {"api_id": 7105, "parameter": {"velocity": [0.0, 0.0, 0.0], "duration": 0.3}},
            )
        finally:
            await conn.disconnect()
            cv2.destroyAllWindows()


def extra():
    return s.state()["obs"]["extra"]

def pose():
    return s.state()["obs"]["pose"]

def fsm(n, wait_for=None, timeout=10, settle=1):
    """Send an FSM state, wait until fsm_id matches, then wait `settle` seconds."""
    s.command(action={"webrtc": {"topic": "rt/api/sport/request",
                                 "api_id": 7101, "parameter": {"data": n}}})
    if wait_for is None:
        wait_for = {n}
    t0 = time.time()
    while time.time() - t0 < timeout:
        e = extra()
        if e["fsm_id"] in wait_for:
            print(f"state {n} reached: id={e['fsm_id']} name={e['fsm_name']}")
            time.sleep(settle)
            return True
        time.sleep(0.3)
    e = extra()
    print(f"WARNING: state {n} not reached, now id={e['fsm_id']} name={e['fsm_name']}")
    print("webrtc answers:", e.get("webrtc"))
    return False

def velocity(vx=0.0, vy=0.0, wz=0.0, duration=0.5):
    s.command(action={"webrtc": {"topic": "rt/api/sport/request",
                                 "api_id": 7105,
                                 "parameter": {"velocity": [vx, vy, wz],
                                               "duration": duration}}})

def walk_distance(meters, speed=0.5):
    p0 = pose()
    timeout = meters / speed * 3 + 3
    t0 = time.time()
    try:
        while time.time() - t0 < timeout:
            p = pose()
            d = math.hypot(p["x"] - p0["x"], p["z"] - p0["z"])
            remaining = meters - d
            if remaining <= 0.02:
                break
            v = min(speed, max(0.15, remaining * 1.0))        # slow down near the end
            velocity(vx=v, duration=0.3)
            time.sleep(0.15)
        else:
            print("WARNING: timeout in walk_distance")
    finally:
        velocity(0, 0, 0, duration=0.3)
        time.sleep(1)

def angle_diff(a, b):
    """Return a - b wrapped to -pi..pi."""
    return (a - b + math.pi) % (2 * math.pi) - math.pi

def turn_to(target_yaw, tol=math.radians(2), max_rate=0.8, timeout=20):
    """Turn in place until the simulator reports the requested yaw."""
    t0 = time.time()
    try:
        while time.time() - t0 < timeout:
            err = angle_diff(target_yaw, pose()["yaw"])
            if abs(err) < tol:
                velocity(0, 0, 0, duration=0.3)
                time.sleep(0.5)
                if abs(angle_diff(target_yaw, pose()["yaw"])) < tol:
                    print(f"Turn complete: {math.degrees(target_yaw):.1f} deg", flush=True)
                    return True
                continue
            rate = max(0.15, min(max_rate, 1.5 * abs(err)))
            velocity(wz=rate if err > 0 else -rate, duration=0.3)
            time.sleep(0.15)
        raise TimeoutError("Timed out while turning to the requested heading.")
    finally:
        velocity(0, 0, 0, duration=0.3)

def run_simulator():
    if ARUCO_ACTIONS:
        run_simulator_to_marker()


if __name__ == "__main__":
    if CAMERA_SOURCE == 0:
        run_simulator()
    elif CAMERA_SOURCE == 1:
        print(
            "[WEBRTC] Connect this computer to the G1 access-point Wi-Fi first. "
            "The robot will only move while a configured marker is visible. "
            "Clear the area and put the G1 in a safe walking state before continuing.",
            flush=True,
        )
        try:
            asyncio.run(detect_webrtc_aruco())
        except KeyboardInterrupt:
            print("\n[WEBRTC] Stopped.", flush=True)
    else:
        sys.exit("Set CAMERA_SOURCE to 0 (simulator) or 1 (real G1).")