"""Actions to run when particular ArUco marker IDs are visible."""

ARUCO_ACTIONS = {
    0: {
        "action": "walk_to_marker",
        "forward_speed": 0.12,  # metres per second
        "turn_speed": 0.2,  # radians per second
        "center_tolerance": 0.08,
        "stop_width_ratio": 0.12,  # stop while the marker is still small in frame
        "timeout_seconds": 60,
        "search_forward_speed": 0.08,  # speed while marker 0 is not yet visible
        "search_timeout_seconds": 10,  # stop if marker 0 is not found in time
    },
}
