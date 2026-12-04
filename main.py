"""Start file: run `python main.py`.

Edit SESSION / CAMERA_SOURCE below, and change mission() to change what the G1 does.
Movement lives in movement.py, marker actions in aruco_actions.py, detection in vision.py.
"""
import math
import sys

sys.path.append(r"C:\Users\Jelle\Desktop\School\Unitee-G1-Arucao\robotSimulatorAPI\python")

from aruco_actions import is_configured, run_action, scan_for_marker
from movement import G1Robot, MissionStopped, SimRobot

SESSION = "PMMAWF"  # check the code on the simulator page, it changes per session
CAMERA_SOURCE = 0  # 0 = simulator, 1 = real G1 access point


def mission(robot):
    """The instruction set: runs top to bottom once the camera is live."""
    robot.enter_walk_mode()
    robot.walk_distance(1.0)

    found = scan_for_marker(robot, step_deg=5, pause=1.25)
    if found is None:
        return
    marker_id, observation = found
    run_action(robot, marker_id, observation)

    # More steps go here, e.g.:
    # robot.turn_by(math.radians(90))
    # robot.walk_distance(0.5)


def make_robot():
    if CAMERA_SOURCE == 0:
        return SimRobot(SESSION, is_configured=is_configured)
    if CAMERA_SOURCE == 1:
        print(
            "[WEBRTC] Connect this computer to the G1 access-point Wi-Fi first. "
            "Clear the area and put the G1 in a safe walking state before continuing.",
            flush=True,
        )
        return G1Robot(is_configured=is_configured)
    sys.exit("Set CAMERA_SOURCE to 0 (simulator) or 1 (real G1).")


def main():
    robot = make_robot()
    try:
        robot.wait_until_ready()  # show the live camera before anything moves
        mission(robot)
    except MissionStopped as exc:
        print(f"\n[MAIN] {exc}", flush=True)
    except KeyboardInterrupt:
        print("\n[MAIN] Stopped.", flush=True)
    finally:
        robot.close()


if __name__ == "__main__":
    main()
