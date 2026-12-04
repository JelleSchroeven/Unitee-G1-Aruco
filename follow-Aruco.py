"""Follow an ArUco marker: run `python follow-Aruco.py` (Ctrl+C or Q in the camera window stops it).

The G1 stands in lock stand (FSM 4) until it sees FOLLOW_MARKER_ID. Then it switches to
walk (FSM 200) and keeps approaching the marker:
  * turns so the marker stays in the centre of the camera image,
  * steps sideways so the marker ends up square (parallel) to the camera,
  * walks forward, slowing down near the marker, and stops at the same safe distance
    as marker 0's walk_to_marker action (stop_width_ratio in aruco_actions.py).
When the marker moves away it follows again; when it is lost it stands still and waits.
So a person can lead the G1 around by holding the marker.

Simulator only: the scene is reset first (the G1 starts sitting), then it goes to
lock stand and waits SIM_LOCK_STAND_WAIT seconds before watching for the marker.

Options: --session CODE (simulator session, default: SESSION in main.py),
         --marker ID, --real (use the real G1), --seconds N (stop after N s, for testing).
"""
import argparse
import time

import main as settings  # SESSION, CAMERA_SOURCE, SIM_* and the botopia sys.path
from aruco_actions import ARUCO_ACTIONS
from Methods.movement import G1Robot, MissionStopped, SimRobot

FOLLOW_MARKER_ID = 0

# Safe distance: the same marker size at which walk_to_marker stops for marker 0.
STOP_SIZE_RATIO = ARUCO_ACTIONS[0]["stop_width_ratio"]
RESUME_SIZE_RATIO = STOP_SIZE_RATIO * 0.85  # walk again once the marker is this much farther

FORWARD_SPEED = 0.25  # m/s when the marker is far away
MIN_FORWARD_SPEED = 0.08  # m/s; slower than this the G1 barely steps
TURN_GAIN = 0.8  # rad/s per unit of centre error (-1 left edge .. +1 right edge)
MAX_TURN_SPEED = 0.4  # rad/s
MAX_WALK_ERROR = 0.5  # this far off-centre: stop walking forward, only turn
# Skew is a small number: in the simulator ~0.45 m sideways offset at the safe distance
# changes it by only ~0.015, so the gain is high and the dead zone small.
STRAFE_GAIN = 6.0  # m/s per unit of skew
MAX_STRAFE_SPEED = 0.15  # m/s
SKEW_DEADBAND = 0.005  # skew this small counts as parallel
SKEW_SMOOTHING = 0.3  # 0..1, how much of each new skew reading is used (filters jitter)
LOST_AFTER = 1.0  # s without the marker before the G1 stops and waits
COMMAND_PERIOD = 0.15  # s between repeated velocity commands


def clamp(value, limit):
    return max(-limit, min(limit, value))


class Follower:
    def __init__(self):
        self.skew = 0.0
        self.holding = False  # True while at the safe distance

    def velocity(self, observation):
        """Return (vx, vy, wz) for one marker observation."""
        error = observation["center_error"]
        size = observation["size_ratio"]
        self.skew += SKEW_SMOOTHING * (observation["skew"] - self.skew)

        # 1. keep the marker centred, always
        wz = clamp(-TURN_GAIN * error, MAX_TURN_SPEED)

        # 2. step sideways until the marker is square to the camera; the turn above
        #    keeps it centred meanwhile, so together the G1 arcs around the marker
        vy = 0.0
        if abs(self.skew) > SKEW_DEADBAND:
            vy = clamp(-STRAFE_GAIN * self.skew, MAX_STRAFE_SPEED)

        # 3. walk closer, slowing down near the safe distance (with hysteresis)
        if size >= STOP_SIZE_RATIO:
            self.holding = True
        elif size <= RESUME_SIZE_RATIO:
            self.holding = False
        vx = 0.0
        if not self.holding:
            closeness = min(1.0, (STOP_SIZE_RATIO - size) / (STOP_SIZE_RATIO * 0.5))
            centred = max(0.0, 1.0 - abs(error) / MAX_WALK_ERROR)
            vx = FORWARD_SPEED * closeness * centred
            if 0.0 < vx < MIN_FORWARD_SPEED and centred > 0.5:
                vx = MIN_FORWARD_SPEED
        return vx, vy, wz


def stand_up(robot):
    if isinstance(robot, SimRobot):
        if settings.SIM_RESET_LANE:
            robot.reset(settings.SIM_RESET_LANE)
        robot.enter_lock_stand()
        print(f"[FOLLOW] Lock stand; waiting {settings.SIM_LOCK_STAND_WAIT:.0f} s.", flush=True)
        time.sleep(settings.SIM_LOCK_STAND_WAIT)
    else:
        robot.enter_lock_stand()


def follow(robot, marker_id, seconds=None):
    end = None if seconds is None else time.monotonic() + seconds
    follower = Follower()
    walking = False
    lost = False
    last_frame_id = 0
    last_seen_at = None
    last_command = None
    last_command_at = 0.0
    last_print_at = 0.0
    print(f"[FOLLOW] Waiting in lock stand for marker {marker_id}.", flush=True)

    while end is None or time.monotonic() < end:
        robot.check_running()
        frame_id, observations = robot.camera.latest()
        now = time.monotonic()
        if frame_id != last_frame_id:
            last_frame_id = frame_id
            observation = observations.get(marker_id)
            if observation is not None:
                if not walking:
                    print(f"[FOLLOW] Marker {marker_id} seen; switching to walk (FSM 200).", flush=True)
                    robot.enter_walk_mode(200)
                    walking = True
                    now = time.monotonic()
                elif lost:
                    print(f"[FOLLOW] Marker {marker_id} back in view; following.", flush=True)
                lost = False
                last_seen_at = now
                command = follower.velocity(observation)
                if now - last_print_at >= 1.0:
                    last_print_at = now
                    print(
                        f"[FOLLOW] size={observation['size_ratio']:.3f}/{STOP_SIZE_RATIO:.2f} "
                        f"centre={observation['center_error']:+.2f} skew={follower.skew:+.3f} -> "
                        f"forward={command[0]:.2f} side={command[1]:+.2f} turn={command[2]:+.2f}"
                        + (" (holding at safe distance)" if follower.holding else ""),
                        flush=True,
                    )
            elif walking and last_seen_at is not None and now - last_seen_at > LOST_AFTER:
                if not lost:
                    print(f"[FOLLOW] Marker {marker_id} lost; standing still and waiting.", flush=True)
                lost = True
                command = (0.0, 0.0, 0.0)
            else:
                command = last_command or (0.0, 0.0, 0.0)

            if walking and (
                command != last_command
                or (command != (0.0, 0.0, 0.0) and now - last_command_at >= COMMAND_PERIOD)
            ):
                robot.set_velocity(vx=command[0], wz=command[2], vy=command[1], duration=0.3)
                last_command, last_command_at = command, now
        time.sleep(0.03)
    print("[FOLLOW] Time limit reached.", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Make the G1 follow an ArUco marker.")
    parser.add_argument("--session", default=settings.SESSION, help="simulator session code")
    parser.add_argument("--marker", type=int, default=FOLLOW_MARKER_ID, help="marker ID to follow")
    parser.add_argument("--real", action="store_true", default=settings.CAMERA_SOURCE == 1,
                        help="use the real G1 instead of the simulator")
    parser.add_argument("--seconds", type=float, default=None, help="stop after this many seconds")
    args = parser.parse_args()

    def is_target(marker_id):
        return marker_id == args.marker

    if args.real:
        print("[WEBRTC] Connect this computer to the G1 access-point Wi-Fi first.", flush=True)
        robot = G1Robot(is_configured=is_target)
    else:
        robot = SimRobot(args.session, is_configured=is_target)
    try:
        robot.wait_until_ready()
        stand_up(robot)
        follow(robot, args.marker, args.seconds)
    except MissionStopped as exc:
        print(f"\n[FOLLOW] {exc}", flush=True)
    except KeyboardInterrupt:
        print("\n[FOLLOW] Stopped.", flush=True)
    finally:
        try:
            robot.stop()
            robot.enter_lock_stand()
        except Exception as exc:
            print(f"[FOLLOW] Could not return to lock stand: {exc}", flush=True)
        robot.close()


if __name__ == "__main__":
    main()
