# Unitee-G1-Arucao

Run `python main.py`. Set `SESSION` and `CAMERA_SOURCE` (0 = simulator, 1 = real G1) at the top.

| File | What it holds |
| --- | --- |
| `main.py` | Settings and `mission()`: the instruction set the G1 runs |
| `movement.py` | `SimRobot` / `G1Robot`: walk mode, velocity, telemetry-checked walk and turn |
| `aruco_actions.py` | `ARUCO_ACTIONS` per marker ID, action handlers, `scan_for_marker` |
| `vision.py` | Camera window and ArUco detection |
| `go2_relay.py` | Signalling relay for the browser simulator page |

`StartupScipt.py` is the old all-in-one script, kept for reference until the new layout is tested on the simulator and the robot.
