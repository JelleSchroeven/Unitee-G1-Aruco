# Unitee-G1-Arucao

Run `python main.py`. Set `SESSION` and `CAMERA_SOURCE` (0 = simulator, 1 = real G1) at the top.

| File | What it holds |
| --- | --- |
| `main.py` | Settings and `mission()`: the instruction set the G1 runs |
| `follow-Aruco.py` | Waits in lock stand for a marker, then follows it in walk mode (FSM 200) until stopped: `python follow-Aruco.py [--marker ID] [--session CODE] [--seconds N]` |
| `Methods/movement.py` | `SimRobot` / `G1Robot`: reset, lock stand, walk mode, velocity, telemetry-checked walk and turn |
| `Methods/vision.py` | Camera window and ArUco detection |
| `aruco_actions.py` | `ARUCO_ACTIONS` per marker ID, action handlers, `scan_for_marker` |
| `go2_relay.py` | Signalling relay for the browser simulator page |

`StartupScipt.py` only starts `main.py`; the old all-in-one version is in git history (commit 9dfd9ce).
