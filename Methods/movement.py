"""Movement for the Unitree G1: one interface, two backends.

    SimRobot  - the Botopia simulator (RemoteSession)
    G1Robot   - the real robot over WebRTC (LocalAP)

Both expose the same plain (non-async) methods, so main.py and aruco_actions.py
never need to know which one they are driving:

    wait_until_ready()            camera (and telemetry) running before anything moves
    enter_walk_mode()
    set_velocity(vx, wz)          forward m/s, turn rad/s (positive = left)
    stop()
    walk_distance(meters)         telemetry-verified straight walk
    turn_by(radians, stop_when=)  telemetry-verified turn in place
    check_running()               raises MissionStopped after Q / camera failure
    close()
"""
import asyncio
import math
import threading
import time

from Methods.vision import Camera

SIM_API_URL = "https://robotics.dinno.be/api/index.php"


class MissionStopped(Exception):
    """Raised when the camera window was closed with Q."""


def angle_diff(a, b):
    """Return a - b wrapped to -pi..pi."""
    return (a - b + math.pi) % (2 * math.pi) - math.pi


class Robot:
    camera: Camera

    def check_running(self):
        self.camera.raise_if_failed()
        if self.camera.stop_event.is_set():
            raise MissionStopped("Camera window closed with Q.")

    def wait_until_ready(self, timeout=15):
        raise NotImplementedError

    def enter_lock_stand(self):
        raise NotImplementedError

    def enter_walk_mode(self, mode=None):
        raise NotImplementedError

    def set_velocity(self, vx=0.0, wz=0.0, duration=0.3, vy=0.0):
        """vx forward m/s, wz turn rad/s (+ = left), vy sideways m/s (+ = left)."""
        raise NotImplementedError

    def stop(self):
        self.set_velocity(0.0, 0.0)

    def walk_distance(self, meters, speed=0.25):
        raise NotImplementedError

    def turn_by(self, radians, rate=0.25, timeout=5.0, stop_when=None):
        raise NotImplementedError

    def close(self):
        raise NotImplementedError


# --------------------------------------------------------------------------- simulator


class SimRobot(Robot):
    WALK_MODE = 200
    LOCK_STAND = 4

    def __init__(self, session_code, is_configured=None, api_url=SIM_API_URL):
        from botopia import RemoteSession

        self.session = RemoteSession(api_url, session_code)
        self.camera = Camera(is_configured)
        self.camera.start_stream(self.session.stream_url(fps=10, width=640))

    # --- telemetry
    def extra(self):
        return self.session.state()["obs"]["extra"]

    def pose(self):
        return self.session.state()["obs"]["pose"]

    # --- commands
    def fsm(self, n, wait_for=None, timeout=10, settle=1):
        """Send an FSM state, wait until fsm_id matches, then wait `settle` seconds."""
        self.session.command(action={"webrtc": {"topic": "rt/api/sport/request",
                                                "api_id": 7101, "parameter": {"data": n}}})
        if wait_for is None:
            wait_for = {n}
        t0 = time.time()
        while time.time() - t0 < timeout:
            e = self.extra()
            if e["fsm_id"] in wait_for:
                print(f"state {n} reached: id={e['fsm_id']} name={e['fsm_name']}")
                time.sleep(settle)
                return True
            time.sleep(0.3)
        e = self.extra()
        print(f"WARNING: state {n} not reached, now id={e['fsm_id']} name={e['fsm_name']}")
        print("webrtc answers:", e.get("webrtc"))
        return False

    def wait_until_ready(self, timeout=10):
        self.camera.wait_first_frame(timeout, source="simulator camera")
        self.check_running()

    def reset(self, lane="free", settle=2):
        """Reset the simulator scene (same as pressing R on the page): robot back on its start."""
        print(f"[SIM] Resetting the simulator (lane '{lane}').", flush=True)
        before = self.session.state()["obs"].get("t", 0.0)
        self.session.command(reset={"lane": lane})
        # Wait until the page has really reset (its clock `t` restarts), otherwise the
        # next FSM check can still read the state from before the reset.
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            time.sleep(0.3)
            t = self.session.state()["obs"].get("t", 0.0)
            if t < before or t < 1.0:
                break
        else:
            print("[SIM] WARNING: could not confirm the reset (simulator clock did not restart).")
        time.sleep(settle)

    def enter_lock_stand(self, settle=1):
        """FSM 4: stand up and hold still (on the start square the G1 starts sitting)."""
        if not self.fsm(self.LOCK_STAND, settle=settle):
            raise RuntimeError("Could not reach lock stand, see the printed state above.")

    def enter_walk_mode(self, mode=None):
        if not self.fsm(mode or self.WALK_MODE, wait_for={200, 500}, settle=2):
            raise RuntimeError("Could not reach walk mode, see the printed state above.")

    def set_velocity(self, vx=0.0, wz=0.0, duration=0.3, vy=0.0):
        self.session.command(action={"webrtc": {"topic": "rt/api/sport/request",
                                                "api_id": 7105,
                                                "parameter": {"velocity": [vx, vy, wz],
                                                              "duration": duration}}})

    def walk_distance(self, meters, speed=0.25):
        p0 = self.pose()
        timeout = meters / speed * 3 + 3
        t0 = time.time()
        last_progress = -1
        try:
            while time.time() - t0 < timeout:
                self.check_running()
                p = self.pose()
                d = math.hypot(p["x"] - p0["x"], p["z"] - p0["z"])
                remaining = meters - d
                if remaining <= 0.02:  # within 2 cm counts as arrived
                    break
                progress = int(d * 10)
                if progress > last_progress:
                    print(f"[SIM] Telemetry distance: {d:.2f}/{meters:.1f} m.", flush=True)
                    last_progress = progress
                # below ~0.05 m/s the simulated G1 stops stepping, so keep 0.08 minimum
                v = min(speed, max(0.08, remaining * 0.75))
                self.set_velocity(vx=v, duration=0.15)
                time.sleep(0.1)
            else:
                p = self.pose()
                distance = math.hypot(p["x"] - p0["x"], p["z"] - p0["z"])
                raise TimeoutError(
                    f"Simulator telemetry measured only {distance:.2f}/{meters:.1f} m "
                    "before the walk timed out."
                )
        finally:
            self.stop()
            time.sleep(1)
        final_pose = self.pose()
        distance = math.hypot(final_pose["x"] - p0["x"], final_pose["z"] - p0["z"])
        if distance > meters + 0.05:
            raise RuntimeError(
                f"Simulator telemetry measured {distance:.2f} m after stopping, "
                f"more than the {meters + 0.05:.2f} m walk limit."
            )
        print(f"[SIM] Telemetry measured {distance:.2f} m; walk complete.", flush=True)

    def turn_by(self, radians, rate=0.25, timeout=5.0, stop_when=None):
        """Turn in place by `radians` (positive = left). Returns stop_when()'s value if it fired."""
        yaw_start = self.pose()["yaw"]
        deadline = time.monotonic() + timeout
        wz = math.copysign(rate, radians)
        try:
            while abs(angle_diff(self.pose()["yaw"], yaw_start)) < abs(radians):
                self.check_running()
                if stop_when is not None:
                    result = stop_when()
                    if result:
                        return result
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Simulator turn did not reach {math.degrees(abs(radians)):.0f} degrees."
                    )
                self.set_velocity(wz=wz, duration=0.3)
                time.sleep(0.1)
        finally:
            self.stop()
        return None

    def turn_to(self, target_yaw, tol=math.radians(2), max_rate=0.8, timeout=20):
        """Turn in place until the simulator reports the requested yaw (simulator only)."""
        t0 = time.time()
        try:
            while time.time() - t0 < timeout:
                self.check_running()
                err = angle_diff(target_yaw, self.pose()["yaw"])
                if abs(err) < tol:
                    self.stop()
                    time.sleep(0.5)
                    if abs(angle_diff(target_yaw, self.pose()["yaw"])) < tol:
                        print(f"Turn complete: {math.degrees(target_yaw):.1f} deg", flush=True)
                        return True
                    continue
                rate = max(0.15, min(max_rate, 1.5 * abs(err)))
                self.set_velocity(wz=rate if err > 0 else -rate, duration=0.3)
                time.sleep(0.15)
            raise TimeoutError("Timed out while turning to the requested heading.")
        finally:
            self.stop()

    def close(self):
        try:
            self.stop()
        finally:
            self.camera.close()


# --------------------------------------------------------------------------- real G1


class G1Robot(Robot):
    """Real G1 over WebRTC. The asyncio connection runs in a background thread;
    the public methods are ordinary blocking calls."""

    WALK_MODE = 500
    LOCK_STAND = 4
    # The G1 is driven with wireless-controller stick values (-1..1), not m/s.
    # set_velocity divides by these to get the stick value. 1.0 keeps the old
    # behaviour (vx is sent as-is); calibrate them once you know the real speeds.
    MAX_VX = 1.0
    MAX_VY = 1.0
    MAX_WZ = 1.0

    def __init__(self, is_configured=None):
        self.camera = Camera(is_configured)
        self.conn = None
        self._closing = False
        self._lock = threading.Lock()
        self._telemetry_ready = threading.Event()
        self.state = {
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
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        try:
            self._run(self._connect(), timeout=30)
        except BaseException:
            self._shutdown_loop()
            raise

    # --- bridge between the caller's thread and the asyncio thread
    def _run(self, coro, timeout=10):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout)

    def _call(self, fn, *args, timeout=5):
        async def runner():
            return fn(*args)

        return self._run(runner(), timeout=timeout)

    # --- connection (runs in the asyncio thread)
    async def _connect(self):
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

        self.conn = UnitreeWebRTCConnection(WebRTCConnectionMethod.LocalAP)
        await self.conn.connect()
        self.conn.datachannel.pub_sub.subscribe(RTC_TOPIC["SPORT_MOD_STATE"], self._on_sport_state)
        print(
            "[WEBRTC] Connected in LocalAP mode. Put the G1 in a safe walking state "
            "and clear the space around it.",
            flush=True,
        )
        self.conn.video.switchVideoChannel(True)
        self.conn.video.add_track_callback(self._receive_camera)

    async def _receive_camera(self, track):
        try:
            while not self._closing:
                frame = await track.recv()
                self.camera.handle_frame(frame.to_ndarray(format="bgr24"))
        except Exception as exc:
            if not self._closing:
                self.camera.fail(f"G1 camera stream failed: {exc}")

    def _publish_joystick(self, vx, wz, vy=0.0):
        # Stick convention: ly + = forward, lx + = step right, rx + = turn right.
        # Our vy / wz are + = left, so both are negated.
        self.conn.datachannel.pub_sub.publish_without_callback(
            "rt/wirelesscontroller",
            {
                "lx": max(-1.0, min(1.0, -vy / self.MAX_VY)),
                "ly": max(-1.0, min(1.0, vx / self.MAX_VX)),
                "rx": max(-1.0, min(1.0, -wz / self.MAX_WZ)),
                "ry": 0.0,
                "keys": 0,
            },
        )

    # --- telemetry (callback runs in the asyncio thread)
    def _on_sport_state(self, message):
        with self._lock:
            self._update_state(message)
        self._telemetry_ready.set()

    def _update_state(self, message):
        state = self.state
        data = message.get("data")
        if not isinstance(data, dict):
            state["error"] = "Sport-state telemetry did not contain a data object."
            return

        position = data.get("position")
        if isinstance(position, dict):
            raw = (position.get("x"), position.get("y"))
        elif isinstance(position, (list, tuple)) and len(position) >= 2:
            raw = (position[0], position[1])
        else:
            raw = None
        coordinates = None
        if raw is not None:
            try:
                coordinates = (float(raw[0]), float(raw[1]))
                if not all(math.isfinite(value) for value in coordinates):
                    raise ValueError("position contains a non-finite value")
            except (TypeError, ValueError) as exc:
                state["error"] = f"Could not read G1 position telemetry: {exc}"
                return

        velocity = data.get("velocity")
        velocity_xy = None
        try:
            if isinstance(velocity, dict):
                velocity_xy = (
                    float(velocity.get("x", velocity.get("vx"))),
                    float(velocity.get("y", velocity.get("vy"))),
                )
            elif isinstance(velocity, (list, tuple)) and len(velocity) >= 2:
                velocity_xy = (float(velocity[0]), float(velocity[1]))
        except (TypeError, ValueError):
            velocity_xy = None
        if velocity_xy is not None and not all(math.isfinite(value) for value in velocity_xy):
            velocity_xy = None
        state["velocity"] = velocity_xy

        if state["distance_source"] is None:
            if coordinates is not None:
                state["distance_source"] = "position"
            elif velocity_xy is not None:
                state["distance_source"] = "velocity"
            else:
                state["error"] = (
                    "G1 sport-state telemetry has no usable position or velocity; "
                    f"received fields: {', '.join(sorted(data))}"
                )
                return

        now = time.monotonic()
        if state["distance_source"] == "position":
            if coordinates is None:
                state["error"] = (
                    "Position telemetry stopped or became invalid; "
                    f"received fields: {', '.join(sorted(data))}"
                )
                return
            previous_position = state["previous_position"]
            if state["walking"] and previous_position is not None:
                state["distance_walked"] += math.hypot(
                    coordinates[0] - previous_position[0],
                    coordinates[1] - previous_position[1],
                )
            state["position"] = coordinates
            state["previous_position"] = coordinates
        else:
            if velocity_xy is None:
                state["error"] = (
                    "Velocity telemetry stopped or became invalid; "
                    f"received fields: {', '.join(sorted(data))}"
                )
                return
            previous_sample = state["previous_velocity_sample"]
            if state["walking"] and previous_sample is not None:
                previous_time, previous_speed = previous_sample
                sample_interval = now - previous_time
                if sample_interval > 1.0:
                    state["error"] = (
                        f"Velocity telemetry gap ({sample_interval:.2f} s); "
                        "cannot verify the walk accurately."
                    )
                    return
                if sample_interval > 0:
                    speed = max(0.0, velocity_xy[0])
                    state["distance_walked"] += (previous_speed + speed) * 0.5 * sample_interval
            state["previous_velocity_sample"] = (now, max(0.0, velocity_xy[0]))

        try:
            yaw_speed = float(data["yaw_speed"])
            if not math.isfinite(yaw_speed):
                raise ValueError("yaw_speed is non-finite")
        except (KeyError, TypeError, ValueError):
            state["error"] = (
                "G1 sport-state telemetry has no usable yaw_speed; "
                f"received fields: {', '.join(sorted(data))}"
            )
            return

        previous_yaw_sample = state["previous_yaw_speed_sample"]
        if state["turning"] and previous_yaw_sample is not None:
            previous_time, previous_speed = previous_yaw_sample
            sample_interval = now - previous_time
            if sample_interval > 1.0:
                state["error"] = (
                    f"Yaw-speed telemetry gap ({sample_interval:.2f} s); cannot verify the turn."
                )
                return
            if sample_interval > 0:
                state["turn_angle"] += (abs(previous_speed) + abs(yaw_speed)) * 0.5 * sample_interval
        state["yaw_speed"] = yaw_speed
        state["previous_yaw_speed_sample"] = (now, yaw_speed)
        state["updated_at"] = now
        state["error"] = None

    def _read(self, *keys):
        with self._lock:
            return tuple(self.state[key] for key in keys)

    def _check_telemetry(self, what):
        error, updated_at = self._read("error", "updated_at")
        if error is not None:
            raise RuntimeError(error)
        if updated_at is None or time.monotonic() - updated_at > 1.0:
            raise RuntimeError(f"G1 {what} telemetry stopped updating.")

    # --- public interface
    def wait_until_ready(self, timeout=15):
        deadline = time.monotonic() + timeout
        camera_ok = self.camera.first_frame.wait(timeout=max(0.0, deadline - time.monotonic()))
        telemetry_ok = self._telemetry_ready.wait(timeout=max(0.0, deadline - time.monotonic()))
        if not (camera_ok and telemetry_ok):
            self.camera.raise_if_failed()
            missing = []
            if not camera_ok:
                missing.append("camera frame")
            if not telemetry_ok:
                missing.append("usable position/velocity telemetry")
            raise RuntimeError(f"Timed out waiting for G1 {' and '.join(missing)}.")
        (error,) = self._read("error")
        if error is not None:
            raise RuntimeError(error)
        self.check_running()

    def _send_fsm(self, mode, settle, check=True):
        self._run(
            self.conn.datachannel.pub_sub.publish_request_new(
                "rt/api/sport/request",
                {"api_id": 7101, "parameter": {"data": mode}},
            ),
            timeout=10,
        )
        time.sleep(settle)
        if check:
            self.check_running()

    def enter_lock_stand(self, settle=1):
        print("[WEBRTC] Switching G1 to lock stand (FSM 4).", flush=True)
        self._send_fsm(self.LOCK_STAND, settle, check=False)  # also used when shutting down

    def enter_walk_mode(self, mode=None):
        mode = mode or self.WALK_MODE
        print(f"[WEBRTC] Switching G1 to walk mode (FSM {mode}).", flush=True)
        self._send_fsm(mode, 2)

    def set_velocity(self, vx=0.0, wz=0.0, duration=0.3, vy=0.0):
        # The joystick topic has no duration: the robot keeps the last stick value,
        # so callers must keep re-sending (or send 0) themselves.
        del duration
        self._call(self._publish_joystick, vx, wz, vy)

    def walk_distance(self, meters, speed=0.25):
        with self._lock:
            if self.state["error"] is not None:
                raise RuntimeError(self.state["error"])
            self.state["distance_walked"] = 0.0
            self.state["previous_position"] = self.state["position"]
            self.state["previous_velocity_sample"] = None
            self.state["walking"] = True
            source = self.state["distance_source"]
        print(
            f"[WEBRTC] Walking forward until {source} telemetry reports {meters:.1f} m.",
            flush=True,
        )
        last_progress = -1
        try:
            while True:
                self.check_running()
                self._check_telemetry("distance")
                (distance_walked,) = self._read("distance_walked")
                if distance_walked >= meters:
                    break
                progress = int(distance_walked * 10)
                if progress > last_progress:
                    print(
                        f"[WEBRTC] Telemetry distance: {distance_walked:.2f}/{meters:.1f} m.",
                        flush=True,
                    )
                    last_progress = progress
                self.set_velocity(min(speed, max(0.05, (meters - distance_walked) * 0.75)), 0.0)
                time.sleep(0.15)

            self.stop()
            stop_deadline = time.monotonic() + 2.0
            while True:
                error, velocity_xy = self._read("error", "velocity")
                if error is not None:
                    raise RuntimeError(error)
                if velocity_xy is not None and math.hypot(*velocity_xy) < 0.03:
                    break
                if time.monotonic() >= stop_deadline:
                    raise TimeoutError(
                        "G1 telemetry did not confirm the robot stopped after the walk."
                    )
                time.sleep(0.05)
        finally:
            with self._lock:
                self.state["walking"] = False
            self.stop()

        (measured,) = self._read("distance_walked")
        if measured > meters + 0.05:
            raise RuntimeError(
                f"G1 telemetry measured {measured:.2f} m after stopping, "
                f"more than the {meters + 0.05:.2f} m walk limit."
            )
        print(f"[WEBRTC] Telemetry measured {measured:.2f} m after stopping.", flush=True)

    def turn_by(self, radians, rate=0.25, timeout=5.0, stop_when=None):
        """Turn in place by `radians` (positive = left), measured by integrating yaw_speed.

        Returns stop_when()'s value if it fired before the turn finished."""
        with self._lock:
            yaw_speed = self.state["yaw_speed"]
            if yaw_speed is None:
                raise RuntimeError("G1 sport-state telemetry has no yaw_speed; cannot verify turns.")
            self.state["turn_angle"] = 0.0
            self.state["previous_yaw_speed_sample"] = (time.monotonic(), yaw_speed)
            self.state["turning"] = True
        deadline = time.monotonic() + timeout
        wz = math.copysign(rate, radians)
        result = None
        try:
            while True:
                (turned,) = self._read("turn_angle")
                if turned >= abs(radians):
                    break
                self.check_running()
                self._check_telemetry("yaw-speed")
                if stop_when is not None:
                    result = stop_when()
                    if result:
                        break
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"G1 turned only {math.degrees(turned):.1f} of "
                        f"{math.degrees(abs(radians)):.0f} degrees."
                    )
                self.set_velocity(0.0, wz)
                time.sleep(0.1)
        finally:
            self.stop()
            with self._lock:
                self.state["turning"] = False
        if not result:
            (turned,) = self._read("turn_angle")
            print(f"[WEBRTC] Turned {math.degrees(turned):.1f} degrees.", flush=True)
        return result

    def _shutdown_loop(self):
        self._closing = True
        try:
            self._call(_destroy_windows)
        except Exception:
            pass
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=3)

    def close(self):
        self._closing = True
        self.camera.stop_event.set()
        try:
            if self.conn is not None:
                try:
                    self.stop()
                finally:
                    self._run(self.conn.disconnect(), timeout=10)
        finally:
            self._shutdown_loop()


def _destroy_windows():
    import cv2

    cv2.destroyAllWindows()
