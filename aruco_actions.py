"""What the G1 does for each ArUco marker.

1. ARUCO_ACTIONS (top): which marker IDs have an action, and its settings.
2. Action handlers: one function per "action" name, listed in ACTION_HANDLERS.
   To add a new action, write a function(robot, marker_id, cfg, observation)
   and add it to ACTION_HANDLERS.
3. scan_for_marker(): turn in place until a configured marker is in view.

Handlers only use the Robot interface from movement.py, so they work the same
in the simulator and on the real G1.
"""
import math
import time

ARUCO_ACTIONS = {
    0: {
        "action": "walk_to_marker",
        "forward_speed": 0.12,  # metres per second
        "turn_speed": 0.2,  # max turn rate while steering, radians per second
        "turn_gain": 0.6,  # turn rate per unit of off-centre error (-1 left edge .. +1 right edge)
        "max_walk_error": 0.5,  # this far off-centre (or more): stop walking, only turn to re-centre
        "stop_width_ratio": 0.12,  # stop while the marker is still small in frame
        "timeout_seconds": 60,
    },
}


# --------------------------------------------------------------------------- lookup


def action_for_marker(marker_id):
    """Return the configured action for a marker, or None."""
    action = ARUCO_ACTIONS.get(marker_id)
    if action is None:
        return None
    if action.get("action") not in ACTION_HANDLERS:
        raise ValueError(f"Unsupported action for ArUco marker {marker_id}: {action.get('action')}")
    return action


def is_configured(marker_id):
    return action_for_marker(marker_id) is not None


def find_configured_marker(observations):
    """Return (marker_id, observation) of the lowest configured marker in view, or None."""
    for marker_id in sorted(observations):
        if is_configured(marker_id):
            return marker_id, observations[marker_id]
    return None


# --------------------------------------------------------------------------- search


def scan_for_marker(robot, step_deg=5, pause=1.25, turn_rate=0.25):
    """Turn a full circle in small steps, pausing after each, until a configured marker is seen.

    Returns (marker_id, observation) or None if the full circle found nothing."""
    step = math.radians(step_deg)
    steps = math.ceil(math.tau / step)
    last_frame_id = 0
    print(f"[ARUCO] Starting full-circle scan in {step_deg}-degree steps.", flush=True)

    def check_new_frame():
        nonlocal last_frame_id
        frame_id, observations = robot.camera.latest()
        if frame_id > last_frame_id:
            last_frame_id = frame_id
            return find_configured_marker(observations)
        return None

    for n in range(1, steps + 1):
        found = robot.turn_by(step, rate=turn_rate, stop_when=check_new_frame)
        if not found:
            print(f"[ARUCO] Scan step {n}/{steps}; checking for {pause:.2f} s.", flush=True)
            deadline = time.monotonic() + pause
            while not found and time.monotonic() < deadline:
                robot.check_running()
                found = check_new_frame()
                time.sleep(0.05)
        if found:
            print(f"[ARUCO] Configured marker {found[0]} detected; stopping the scan.", flush=True)
            return found

    print("[ARUCO] Full-circle scan complete; no configured marker was found.", flush=True)
    return None


# --------------------------------------------------------------------------- walk_to_marker


def velocity_for_marker(observation, cfg):
    """Walk toward a visible marker while continuously steering it to the image centre.

    The turn rate is proportional to how far off-centre the marker is (no dead zone),
    capped at turn_speed. Forward speed drops as the marker drifts off-centre and is
    zero at max_walk_error, so the robot re-centres before it can walk the marker
    out of view. Returns (vx, wz, reached)."""
    if observation is None or observation["width_ratio"] >= cfg["stop_width_ratio"]:
        return 0.0, 0.0, observation is not None

    center_error = observation["center_error"]
    turn_speed = cfg["turn_speed"]
    yaw_rate = max(-turn_speed, min(turn_speed, -cfg["turn_gain"] * center_error))
    walk_scale = max(0.0, 1.0 - abs(center_error) / cfg["max_walk_error"])
    return cfg["forward_speed"] * walk_scale, yaw_rate, False


def reacquisition_velocity(observation, cfg):
    """Turn toward the marker's last observed side when it leaves the camera view."""
    direction = -1.0 if observation["center_error"] > 0 else 1.0
    return 0.0, direction * cfg["turn_speed"]


def walk_to_marker(robot, marker_id, cfg, observation):
    """Approach a marker until it fills `stop_width_ratio` of the frame.

    If the marker is lost, keep the last command for 0.75 s, then turn toward
    the side it was last seen on. Returns True when reached, False on timeout."""
    deadline = time.monotonic() + cfg["timeout_seconds"]
    last_observation = observation
    last_seen_at = time.monotonic()
    was_visible = True
    last_command = None
    last_command_at = 0.0
    last_print_at = 0.0
    try:
        while True:
            robot.check_running()
            now = time.monotonic()
            _, observations = robot.camera.latest()
            observation = observations.get(marker_id)
            if observation is not None:
                if not was_visible:
                    print(f"[ARUCO] Target marker {marker_id} reacquired.", flush=True)
                was_visible = True
                last_observation = observation
                last_seen_at = now
                vx, wz, reached = velocity_for_marker(observation, cfg)
                if reached:
                    print(f"[ARUCO] Reached marker {marker_id}; stopping.", flush=True)
                    return True
                command = (vx, wz)
            else:
                if was_visible:
                    print(
                        f"[ARUCO] Target marker {marker_id} lost; turning to reacquire it.",
                        flush=True,
                    )
                was_visible = False
                if now - last_seen_at <= 0.75:
                    vx, wz, _ = velocity_for_marker(last_observation, cfg)
                    command = (vx, wz)
                else:
                    command = reacquisition_velocity(last_observation, cfg)

            if now >= deadline:
                print(f"[ARUCO] Timed out approaching marker {marker_id}; stopping.", flush=True)
                return False

            if command != last_command or (command != (0.0, 0.0) and now - last_command_at >= 0.15):
                robot.set_velocity(vx=command[0], wz=command[1], duration=0.3)
                if now - last_print_at >= 1.0:  # steering changes every frame; log once a second
                    last_print_at = now
                    print(
                        f"[ARUCO] Marker {marker_id} command: "
                        f"forward={command[0]:.2f} m/s, turn={command[1]:.2f} rad/s",
                        flush=True,
                    )
                last_command, last_command_at = command, now
            time.sleep(0.15)
    finally:
        robot.stop()


# --------------------------------------------------------------------------- registry

ACTION_HANDLERS = {
    "walk_to_marker": walk_to_marker,
}


def run_action(robot, marker_id, observation):
    """Run the configured action for `marker_id`. Returns the handler's result."""
    cfg = action_for_marker(marker_id)
    if cfg is None:
        raise ValueError(f"No action configured for ArUco marker {marker_id}.")
    print(f"[ARUCO] Action started: ID {marker_id} | {cfg['action']}", flush=True)
    return ACTION_HANDLERS[cfg["action"]](robot, marker_id, cfg, observation)
