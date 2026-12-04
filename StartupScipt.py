import asyncio
import sys, time, math, threading
try:
    import cv2
    import cv2.aruco as aruco
except ImportError:
    sys.exit("ArUco detection needs OpenCV contrib: pip install opencv-contrib-python")

sys.path.append(r"C:\Users\Jelle\Desktop\School\Unitee-G1-Arucao\robotSimulatorAPI\python")
from aruco_actions import ARUCO_ACTIONS

SESSION = "PMMAWF"   # check the code on the simulator page, it changes per session
CAMERA_SOURCE =0  # 0 = simulator, 1 = real G1 access point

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
    """Walk toward a visible marker while turning to center it in the camera."""
    if observation is None or observation["width_ratio"] >= action["stop_width_ratio"]:
        return 0.0, 0.0, observation is not None

    center_error = observation["center_error"]
    if abs(center_error) > action["center_tolerance"]:
        yaw_rate = math.copysign(action["turn_speed"], -center_error)
        return action["forward_speed"], yaw_rate, False
    return action["forward_speed"], 0.0, False


def reacquisition_velocity(observation, action):
    """Turn toward the marker's last observed side when it leaves the camera view."""
    center_error = observation["center_error"]
    direction = -1.0 if center_error > 0 else 1.0
    return 0.0, direction * action["turn_speed"]


def action_config_for_visible_marker(observations):
    """Select the first configured walk-to-marker action visible in the current frame."""
    for marker_id in sorted(observations):
        action = action_for_marker(marker_id)
        if action is not None:
            return marker_id, action, observations[marker_id]
    return None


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
        walk_distance(1)
        print("[ARUCO] Starting full-circle scan in 5-degree steps.", flush=True)
        scan_angle = math.radians(5)
        scan_steps = math.ceil(math.tau / scan_angle)
        scan_pause = 1.25
        visible = None
        last_frame_id = 0

        for step in range(1, scan_steps + 1):
            yaw_start = pose()["yaw"]
            turn_deadline = time.monotonic() + 5
            while abs(angle_diff(pose()["yaw"], yaw_start)) < scan_angle:
                with observations_lock:
                    frame_id = latest["frame_id"]
                    observations = latest["observations"]
                if frame_id > last_frame_id:
                    last_frame_id = frame_id
                    visible = action_config_for_visible_marker(observations)
                    if visible is not None:
                        break
                if time.monotonic() >= turn_deadline:
                    raise TimeoutError(f"Simulator scan turn {step} did not reach 5 degrees.")
                velocity(wz=0.25, duration=0.3)
                time.sleep(0.1)
            velocity(0, 0, 0, duration=0.3)
            if visible is not None:
                break

            print(f"[ARUCO] Scan step {step}/{scan_steps}; checking for {scan_pause:.2f} s.", flush=True)
            scan_deadline = time.monotonic() + scan_pause
            while time.monotonic() < scan_deadline:
                with observations_lock:
                    frame_id = latest["frame_id"]
                    observations = latest["observations"]
                if frame_id > last_frame_id:
                    last_frame_id = frame_id
                    visible = action_config_for_visible_marker(observations)
                    if visible is not None:
                        break
                time.sleep(0.05)
            if visible is not None:
                break

        if visible is None:
            print("[ARUCO] Full-circle scan complete; no configured marker was found.", flush=True)
            return False

        active_marker, marker_action, _ = visible
        action_deadline = time.monotonic() + marker_action["timeout_seconds"]
        last_target_observation = visible[2]
        last_target_seen_at = time.monotonic()
        target_was_visible = True
        print(
            f"[ARUCO] Action started: ID {active_marker} | {marker_action['action']}",
            flush=True,
        )

        while not stop_event.is_set():
            with observations_lock:
                observations = latest["observations"]
            now = time.monotonic()
            observation = observations.get(active_marker)
            if observation is not None:
                if not target_was_visible:
                    print(f"[ARUCO] Target marker {active_marker} reacquired.", flush=True)
                target_was_visible = True
                last_target_observation = observation
                last_target_seen_at = now
                vx, wz, reached = velocity_for_marker(observation, marker_action)
                if reached:
                    print(f"[ARUCO] Reached marker {active_marker}; stopping.", flush=True)
                    return True
                command = (vx, wz)
            else:
                if target_was_visible:
                    print(
                        f"[ARUCO] Target marker {active_marker} lost; "
                        "turning to reacquire it.",
                        flush=True,
                    )
                target_was_visible = False
                if now - last_target_seen_at <= 0.75:
                    vx, wz, _ = velocity_for_marker(last_target_observation, marker_action)
                    command = (vx, wz)
                else:
                    command = reacquisition_velocity(last_target_observation, marker_action)
            if active_marker is not None and action_deadline is not None and now >= action_deadline:
                raise TimeoutError(f"Timed out while approaching ArUco marker {active_marker}.")
            if command != last_command or (command != (0.0, 0.0) and now - last_command_at >= 0.15):
                velocity(vx=command[0], wz=command[1], duration=0.3)
                if command != last_command:
                    print(
                        f"[ARUCO] Marker {active_marker} command: "
                        f"forward={command[0]:.2f} m/s, turn={command[1]:.2f} rad/s",
                        flush=True,
                    )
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
        from unitree_webrtc_connect.constants import RTC_TOPIC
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
    camera_ready = asyncio.Event()
    telemetry_ready = asyncio.Event()
    marker_action_found = asyncio.Event()
    robot_state = {
        "position": None,
        "velocity": None,
        "updated_at": None,
        "distance_walked": 0.0,
        "previous_position": None,
        "previous_velocity_sample": None,
        "yaw_speed": None,
        "turn_angle": 0.0,
        "previous_yaw_speed_sample": None,
        "distance_source": None,
        "walking": False,
        "turning": False,
        "error": None,
    }
    startup_stage = "walk"
    active_marker = None
    last_command = None
    last_command_at = 0.0
    target_acquired = False
    loop = asyncio.get_running_loop()
    action_deadline = None

    async def publish_velocity(vx, wz, duration=0.3):
        del duration
        conn.datachannel.pub_sub.publish_without_callback(
            "rt/wirelesscontroller",
            {
                "lx": 0.0,
                "ly": max(-1.0, min(1.0, vx)),
                "rx": max(-1.0, min(1.0, wz)),
                "ry": 0.0,
                "keys": 0,
            },
        )

    def receive_sport_state(message):
        data = message.get("data")
        if not isinstance(data, dict):
            robot_state["error"] = "Sport-state telemetry did not contain a data object."
            telemetry_ready.set()
            return

        position = data.get("position")
        if isinstance(position, dict):
            try:
                coordinates = (float(position["x"]), float(position["y"]))
                if not all(math.isfinite(value) for value in coordinates):
                    raise ValueError("position contains a non-finite value")
            except (TypeError, ValueError) as exc:
                robot_state["error"] = f"Could not read G1 position telemetry: {exc}"
                telemetry_ready.set()
                return
        elif isinstance(position, (list, tuple)) and len(position) >= 2:
            try:
                coordinates = (float(position[0]), float(position[1]))
                if not all(math.isfinite(value) for value in coordinates):
                    raise ValueError("position contains a non-finite value")
            except (TypeError, ValueError) as exc:
                robot_state["error"] = f"Could not read G1 position telemetry: {exc}"
                telemetry_ready.set()
                return
        else:
            coordinates = None

        velocity = data.get("velocity")
        velocity_xy = None
        if isinstance(velocity, dict):
            try:
                velocity_xy = (
                    float(velocity.get("x", velocity.get("vx"))),
                    float(velocity.get("y", velocity.get("vy"))),
                )
            except (TypeError, ValueError):
                velocity_xy = None
        elif isinstance(velocity, (list, tuple)) and len(velocity) >= 2:
            try:
                velocity_xy = (float(velocity[0]), float(velocity[1]))
            except (TypeError, ValueError):
                velocity_xy = None
        if velocity_xy is not None and not all(math.isfinite(value) for value in velocity_xy):
            velocity_xy = None
        robot_state["velocity"] = velocity_xy

        if robot_state["distance_source"] is None:
            if coordinates is not None:
                robot_state["distance_source"] = "position"
            elif velocity_xy is not None:
                robot_state["distance_source"] = "velocity"
            else:
                robot_state["error"] = (
                    "G1 sport-state telemetry has no usable position or velocity; "
                    f"received fields: {', '.join(sorted(data))}"
                )
                telemetry_ready.set()
                return

        if robot_state["distance_source"] == "position":
            if coordinates is None:
                robot_state["error"] = (
                    f"Position telemetry stopped or became invalid; "
                    f"received fields: {', '.join(sorted(data))}"
                )
                telemetry_ready.set()
                return
            previous_position = robot_state["previous_position"]
            if robot_state["walking"] and previous_position is not None:
                robot_state["distance_walked"] += math.hypot(
                    coordinates[0] - previous_position[0],
                    coordinates[1] - previous_position[1],
                )
            robot_state["position"] = coordinates
            robot_state["previous_position"] = coordinates
        elif robot_state["distance_source"] == "velocity":
            if velocity_xy is None:
                robot_state["error"] = (
                    f"Velocity telemetry stopped or became invalid; "
                    f"received fields: {', '.join(sorted(data))}"
                )
                telemetry_ready.set()
                return
            now = loop.time()
            previous_sample = robot_state["previous_velocity_sample"]
            if robot_state["walking"] and previous_sample is not None:
                previous_time, previous_speed = previous_sample
                sample_interval = now - previous_time
                if sample_interval > 1.0:
                    robot_state["error"] = (
                        f"Velocity telemetry gap ({sample_interval:.2f} s); "
                        "cannot verify the 1 m walk accurately."
                    )
                    telemetry_ready.set()
                    return
                if sample_interval > 0:
                    speed = max(0.0, velocity_xy[0])
                    robot_state["distance_walked"] += (
                        (previous_speed + speed) * 0.5 * sample_interval
                    )
            robot_state["previous_velocity_sample"] = (now, max(0.0, velocity_xy[0]))

        now = loop.time()
        try:
            yaw_speed = float(data["yaw_speed"])
            if not math.isfinite(yaw_speed):
                raise ValueError("yaw_speed is non-finite")
        except (KeyError, TypeError, ValueError):
            robot_state["error"] = (
                "G1 sport-state telemetry has no usable yaw_speed; "
                f"received fields: {', '.join(sorted(data))}"
            )
            telemetry_ready.set()
            return

        previous_yaw_sample = robot_state["previous_yaw_speed_sample"]
        if robot_state["turning"] and yaw_speed is not None and previous_yaw_sample is not None:
            previous_time, previous_speed = previous_yaw_sample
            sample_interval = now - previous_time
            if sample_interval > 1.0:
                robot_state["error"] = (
                    f"Yaw-speed telemetry gap ({sample_interval:.2f} s); "
                    "cannot verify the scan turn."
                )
                telemetry_ready.set()
                return
            if sample_interval > 0:
                robot_state["turn_angle"] += (
                    abs(previous_speed) + abs(yaw_speed)
                ) * 0.5 * sample_interval
        robot_state["yaw_speed"] = yaw_speed
        if yaw_speed is not None:
            robot_state["previous_yaw_speed_sample"] = (now, yaw_speed)
        robot_state["updated_at"] = now
        robot_state["error"] = None
        telemetry_ready.set()

    async def search_movement():
        nonlocal startup_stage
        await camera_ready.wait()
        walk_speed = 0.25
        walk_distance_meters = 1.0
        turn_angle = math.radians(5)
        turn_command = 0.25
        turn_scan_pause = 1.25
        turn_steps = math.ceil(math.tau / turn_angle)

        async def wait_for_scan_or_action(timeout):
            try:
                await asyncio.wait_for(marker_action_found.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                pass
            return marker_action_found.is_set() or stop_event.is_set()

        try:
            print("[WEBRTC] Switching G1 to walk mode.", flush=True)
            await conn.datachannel.pub_sub.publish_request_new(
                "rt/api/sport/request",
                {"api_id": 7101, "parameter": {"data": 500}},
            )
            await asyncio.sleep(2)
            if stop_event.is_set():
                return

            if robot_state["error"] is not None:
                raise RuntimeError(robot_state["error"])
            robot_state["distance_walked"] = 0.0
            robot_state["previous_position"] = robot_state["position"]
            robot_state["previous_velocity_sample"] = None
            await telemetry_ready.wait()
            if robot_state["error"] is not None:
                raise RuntimeError(robot_state["error"])
            robot_state["walking"] = True
            print(
                f"[WEBRTC] Walking forward until {robot_state['distance_source']} telemetry "
                f"reports {walk_distance_meters:.1f} m.",
                flush=True,
            )
            last_walk_progress = -1
            while not stop_event.is_set() and startup_stage == "walk":
                if robot_state["error"] is not None:
                    raise RuntimeError(robot_state["error"])
                updated_at = robot_state["updated_at"]
                if updated_at is None or loop.time() - updated_at > 1.0:
                    raise RuntimeError("G1 distance telemetry stopped updating during the walk.")
                distance_walked = robot_state["distance_walked"]
                if distance_walked >= walk_distance_meters:
                    await publish_velocity(0.0, 0.0)
                    stop_deadline = loop.time() + 2.0
                    stopped = False
                    while loop.time() < stop_deadline:
                        if robot_state["error"] is not None:
                            raise RuntimeError(robot_state["error"])
                        velocity_xy = robot_state["velocity"]
                        if velocity_xy is not None and math.hypot(*velocity_xy) < 0.03:
                            stopped = True
                            break
                        await asyncio.sleep(0.05)
                    if not stopped:
                        raise TimeoutError(
                            "G1 telemetry did not confirm the robot stopped after "
                            "the 1 m startup walk."
                        )
                    robot_state["walking"] = False
                    measured_distance = robot_state["distance_walked"]
                    if measured_distance > walk_distance_meters + 0.05:
                        raise RuntimeError(
                            f"G1 telemetry measured {measured_distance:.2f} m after stopping, "
                            f"more than the 1.05 m startup-walk limit."
                        )
                    startup_stage = "turn"
                    print(
                        f"[WEBRTC] Telemetry measured {measured_distance:.2f} m "
                        "after stopping; "
                        f"searching with {math.degrees(turn_angle):.0f}-degree turns.",
                        flush=True,
                    )
                    break
                progress = int(distance_walked * 10)
                if progress > last_walk_progress:
                    print(
                        f"[WEBRTC] Telemetry distance: {distance_walked:.2f}/"
                        f"{walk_distance_meters:.1f} m.",
                        flush=True,
                    )
                    last_walk_progress = progress
                walk_command = min(
                    walk_speed,
                    max(0.05, (walk_distance_meters - distance_walked) * 0.75),
                )
                await publish_velocity(walk_command, 0.0)
                if await wait_for_scan_or_action(0.15):
                    robot_state["walking"] = False
                    break

            for step in range(1, turn_steps + 1):
                if stop_event.is_set() or startup_stage != "turn":
                    break
                if robot_state["yaw_speed"] is None:
                    raise RuntimeError(
                        "G1 sport-state telemetry has no yaw_speed; cannot verify 5-degree scan turns."
                    )
                robot_state["turn_angle"] = 0.0
                robot_state["previous_yaw_speed_sample"] = (
                    loop.time(),
                    robot_state["yaw_speed"],
                )
                robot_state["turning"] = True
                turn_deadline = loop.time() + 5.0
                print(f"[WEBRTC] Turning step {step}/{turn_steps} toward 5 degrees.", flush=True)
                while robot_state["turn_angle"] < turn_angle:
                    if stop_event.is_set() or startup_stage != "turn":
                        break
                    if robot_state["error"] is not None:
                        raise RuntimeError(robot_state["error"])
                    if loop.time() - robot_state["updated_at"] > 1.0:
                        raise RuntimeError("G1 yaw-speed telemetry stopped updating during scan.")
                    if loop.time() >= turn_deadline:
                        raise TimeoutError(
                            f"G1 turned only {math.degrees(robot_state['turn_angle']):.1f} degrees "
                            f"in scan step {step}."
                        )
                    await publish_velocity(0.0, turn_command)
                    await asyncio.sleep(0.1)
                if startup_stage != "marker_action":
                    await publish_velocity(0.0, 0.0)
                robot_state["turning"] = False
                if stop_event.is_set() or startup_stage != "turn":
                    break
                print(
                    f"[WEBRTC] Turned {math.degrees(robot_state['turn_angle']):.1f} degrees; "
                    f"scanning for {turn_scan_pause:.2f} s.",
                    flush=True,
                )
                if await wait_for_scan_or_action(turn_scan_pause):
                    break
            if not stop_event.is_set() and startup_stage == "turn":
                startup_stage = "done"
                print("[WEBRTC] Full-circle search complete; no configured marker was found.", flush=True)
                stop_event.set()
        finally:
            if startup_stage != "marker_action":
                await publish_velocity(0.0, 0.0)

    async def receive_camera(track):
        nonlocal startup_stage, active_marker, last_command, last_command_at, action_deadline, target_acquired
        while not stop_event.is_set():
            frame = await track.recv()
            image = frame.to_ndarray(format="bgr24")
            observations, quit_requested = process_camera_frame(image, detector, previous_ids)
            camera_ready.set()
            if quit_requested:
                stop_event.set()
                continue
            visible = (
                action_config_for_visible_marker(observations)
                if startup_stage in {"turn", "marker_action"}
                else None
            )
            command = (0.0, 0.0)
            if visible is not None:
                marker_id, action, observation = visible
                if startup_stage in {"walk", "turn"}:
                    startup_stage = "marker_action"
                    marker_action_found.set()
                    print(
                        f"[WEBRTC] Configured marker {marker_id} detected; stopping the search.",
                        flush=True,
                    )
                    await publish_velocity(0.0, 0.0)
                    last_command = None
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
            elif active_marker is not None:
                print("[ARUCO] Target marker temporarily not visible; continuing target lock.", flush=True)
            if target_acquired and action_deadline is not None and loop.time() >= action_deadline:
                print("[ARUCO] Timed out approaching the target; stopping.", flush=True)
                stop_event.set()

            now = loop.time()
            if startup_stage not in {"walk", "turn"} and (
                command != last_command
                or (command != (0.0, 0.0) and now - last_command_at >= 0.15)
            ):
                await publish_velocity(command[0], command[1], 0.3)
                last_command, last_command_at = command, now
            if quit_requested:
                stop_event.set()
        stop_event.set()

    await conn.connect()
    conn.datachannel.pub_sub.subscribe(
        RTC_TOPIC["SPORT_MOD_STATE"],
        receive_sport_state,
    )
    print(
        "[WEBRTC] Connected in LocalAP mode. Put the G1 in a safe walking state "
        "and clear at least 1 m of space ahead.",
        flush=True,
    )
    try:
        conn.video.switchVideoChannel(True)
        conn.video.add_track_callback(receive_camera)
        try:
            await asyncio.wait_for(
                asyncio.gather(camera_ready.wait(), telemetry_ready.wait()),
                timeout=15,
            )
        except asyncio.TimeoutError as exc:
            missing = []
            if not camera_ready.is_set():
                missing.append("camera frame")
            if not telemetry_ready.is_set():
                if robot_state["error"] is not None:
                    missing.append(robot_state["error"])
                else:
                    missing.append("usable position/velocity telemetry")
            raise RuntimeError(
                f"Timed out waiting for G1 {' and '.join(missing)}."
            ) from exc
        if robot_state["error"] is not None:
            raise RuntimeError(robot_state["error"])
        movement_task = asyncio.create_task(search_movement())
        movement_errors = []

        def capture_movement_error(task):
            if not task.cancelled() and task.exception() is not None:
                movement_errors.append(task.exception())
                stop_event.set()

        movement_task.add_done_callback(capture_movement_error)
        await stop_event.wait()
        if not movement_task.done():
            movement_task.cancel()
            await asyncio.gather(movement_task, return_exceptions=True)
        if movement_errors:
            raise movement_errors[0]
    finally:
        try:
            await publish_velocity(0.0, 0.0)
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

def walk_distance(meters, speed=0.25):
    p0 = pose()
    timeout = meters / speed * 3 + 3
    t0 = time.time()
    last_progress = -1
    try:
        while time.time() - t0 < timeout:
            p = pose()
            d = math.hypot(p["x"] - p0["x"], p["z"] - p0["z"])
            remaining = meters - d
            if remaining <= 0.005:
                break
            progress = int(d * 10)
            if progress > last_progress:
                print(f"[SIM] Telemetry distance: {d:.2f}/{meters:.1f} m.", flush=True)
                last_progress = progress
            v = min(speed, max(0.04, remaining * 0.75))
            velocity(vx=v, duration=0.15)
            time.sleep(0.1)
        else:
            p = pose()
            distance = math.hypot(p["x"] - p0["x"], p["z"] - p0["z"])
            raise TimeoutError(
                f"Simulator telemetry measured only {distance:.2f}/{meters:.1f} m "
                "before the startup walk timed out."
            )
    finally:
        velocity(0, 0, 0, duration=0.3)
        time.sleep(1)
    final_pose = pose()
    distance = math.hypot(
        final_pose["x"] - p0["x"],
        final_pose["z"] - p0["z"],
    )
    if distance > meters + 0.05:
        raise RuntimeError(
            f"Simulator telemetry measured {distance:.2f} m after stopping, "
            f"more than the {meters + 0.05:.2f} m startup-walk limit."
        )
    print(f"[SIM] Telemetry measured {distance:.2f} m; startup walk complete.", flush=True)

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
    from botopia import RemoteSession

    global s
    s = RemoteSession("https://robotics.dinno.be/api/index.php", SESSION)
    if ARUCO_ACTIONS:
        run_simulator_to_marker()


if __name__ == "__main__":
    if CAMERA_SOURCE == 0:
        run_simulator()
    elif CAMERA_SOURCE == 1:
        print(
            "[WEBRTC] Connect this computer to the G1 access-point Wi-Fi first. "
            "The robot walks forward, then turns one full circle searching for configured markers. "
            "Clear the area and put the G1 in a safe walking state before continuing.",
            flush=True,
        )
        try:
            asyncio.run(detect_webrtc_aruco())
        except KeyboardInterrupt:
            print("\n[WEBRTC] Stopped.", flush=True)
    else:
        sys.exit("Set CAMERA_SOURCE to 0 (simulator) or 1 (real G1).")