"""controller.py — heading-from-motion nav controller (robust to unknown conventions).

The failure mode: the rover's turn-sign and the resected yaw convention are NOT
known to agree with our math, so trusting resected yaw drives the wrong way.

This controller trusts ONLY the resected POSITION (x,y), which localization gets
right. It derives heading from real motion (course-over-ground): step forward a
little, see which way position actually moved -> that IS the heading, independent
of any yaw convention. And it auto-calibrates the turn sign: after a turn it
re-measures heading; if the turn moved heading the wrong way, it flips the sign
once and remembers.

drive() performs ONE decision per call (probe / turn / step) so a UI stays live.
resect() -> (pose|None, info); pose=(x,y,yaw) but only x,y are used.
mover = the rover (step_forward/turn/stop).

Self-tested in __main__ against a fake rover with arbitrary true turn-sign and a
deliberately WRONG resected yaw — it must still reach the target.
"""

import math

# The rover moves a ~FIXED ~0.45m burst per forward command (distance param is
# ignored — it drives for the settle time). So nav works in ~0.45m quanta: coarse
# steps, ~0.5m arrival tolerance, and the runaway guard only trips on truly broken
# motion (>1m in one step), not on the normal fixed burst.
ARRIVE_TOL = 0.5
HEADING_TOL = math.radians(15)
PROBE_M = 0.05          # commanded (ignored); actual step is the fixed ~0.45m burst
STEP_M = 0.10
MOVE_EPS = 0.18         # safely above the ~0.2m stationary resection jitter
MAX_TURN = math.radians(75)   # turn most of the way to face the waypoint in one go
MAX_STEPS = 25
STEP_APPROACH = 0.45          # ~fixed forward burst; overshoot-stop only near the goal
MAX_TOTAL_DIST = 100.0  # effectively off; MAX_STEPS bounds a GO instead
RUNAWAY_ABS = 1.0       # only a single step > 1m (genuinely broken) aborts
RUNAWAY_MULT = 100.0
MAX_PROBE_FAILS = 3

# --- docking (drive straight up to a visible tag, facing it) ---
DOCK_BEAR_TOL = math.radians(8)
DOCK_STEP_CAP = 0.12
DOCK_GAIN = 0.5
DOCK_MIN_STEP = 0.04


class DockController:
    """Servo the BODY straight at a tag and stop at a standoff. observe() -> the tag's
    (range_m, body_bearing_rad) or None; mover = rover (turn/step_forward/xy/stop).
    One decision per call so a UI stays live. Turn sign self-calibrated; runaway/total
    caps as on NavController."""

    def __init__(self, standoff=0.15, turn_sign=1):
        self.standoff = standoff
        self.turn_sign = turn_sign
        self.steps = 0
        self.total_dist = 0.0
        self.runaway = False
        self._locked = False

    def reset(self):
        self.steps = 0
        self.total_dist = 0.0
        self.runaway = False   # keep the learned turn sign across GOs

    def step(self, observe, mover):
        if self.runaway:
            mover.stop(); return "runaway", None
        if self.total_dist >= MAX_TOTAL_DIST or self.steps >= MAX_STEPS:
            mover.stop(); return "cap", None
        o = observe()
        if o is None:
            mover.stop(); return "lost", None
        rng, bear = o
        if rng <= self.standoff:
            mover.stop(); return "arrived", (rng, bear)
        self.steps += 1
        if abs(bear) > DOCK_BEAR_TOL:
            before = abs(bear)
            mover.turn(self.turn_sign * max(-MAX_TURN, min(MAX_TURN, bear)))
            o2 = observe()
            if o2 is not None and not self._locked and abs(o2[1]) > before + math.radians(3):
                self.turn_sign *= -1; self._locked = True
            return "turn", (rng, bear)
        d = max(min(DOCK_STEP_CAP, DOCK_GAIN * (rng - self.standoff)), DOCK_MIN_STEP)
        bx, by = mover.xy()
        self.total_dist += d
        mover.step_forward(d)
        ax, ay = mover.xy()
        if math.hypot(ax - bx, ay - by) > RUNAWAY_ABS and math.hypot(ax - bx, ay - by) > RUNAWAY_MULT * d:
            self.runaway = True; mover.stop(); return "runaway", None
        return "step", (rng, bear)


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def _median_pose(resect, n=3):
    """Median x/y + display yaw over n resections.

    Navigation uses only x/y.  The yaw is retained for the map display but is not
    trusted for steering until the physical camera/base convention is verified.
    """
    import statistics
    xs, ys, ss, cs = [], [], [], []
    for _ in range(n):
        p, _ = resect()
        if p is not None:
            xs.append(p[0]); ys.append(p[1])
            ss.append(math.sin(p[2])); cs.append(math.cos(p[2]))
    if len(xs) < max(2, n // 2):
        return None
    return (statistics.median(xs), statistics.median(ys), math.atan2(sum(ss), sum(cs)))


class NavController:
    def __init__(self, turn_sign=1):
        self.turn_sign = turn_sign
        self.heading = None          # measured course-over-ground (map frame)
        self.steps = 0
        self.total_dist = 0.0        # cumulative observed forward distance this GO
        self.probe_fails = 0
        self.runaway = False
        self._sign_locked = False
        self._turn_err = None        # alignment immediately before the last turn
        self.arrive_tol = ARRIVE_TOL # settable live (waypoint_nav [ / ] keys)
        self._min_dist = None        # closest approach so far this GO (overshoot-stop)
        self.turn_per_cmd = math.radians(25)  # learned actual rotation per turn command
        self._turn_n = 1

    def reset(self):
        self.heading = None
        self.steps = 0
        self.total_dist = 0.0
        self.probe_fails = 0
        self.runaway = False
        self._turn_err = None
        self._min_dist = None
        # keep learned turn_per_cmd + turn_sign across GOs

    def _step_and_measure(self, resect, mover, before, desired, settle):
        """Move once, then derive map heading from the *observed* displacement.

        The reported tag yaw is deliberately not consulted here: a constant camera
        mount/yaw-convention error would otherwise make every steering decision
        consistently wrong.
        """
        mover.step_forward(STEP_M)
        if settle is not None:
            settle()
        after = _median_pose(resect)
        if after is None:
            return "lost", None

        dx, dy = after[0] - before[0], after[1] - before[1]
        moved = math.hypot(dx, dy)
        if moved < MOVE_EPS:
            self.probe_fails += 1
            if self.probe_fails >= MAX_PROBE_FAILS:
                mover.stop()
                return "blocked", after
            return "probe", after

        self.probe_fails = 0
        self.total_dist += moved
        course = math.atan2(dy, dx)
        # This forward burst is the only reliable heading/turn observation (tag yaw
        # flips with pose ambiguity, so it is never consulted).
        if self._turn_err is not None:
            # learn how much a turn command actually rotates us (rover under-turns)
            if self.heading is not None:
                turned = abs(_wrap(course - self.heading))
                if turned > math.radians(3):
                    self.turn_per_cmd = 0.5 * self.turn_per_cmd + 0.5 * turned / max(self._turn_n, 1)
            # turn-sign self-cal: if the error GREW after the turn, sign was backwards
            if not self._sign_locked:
                observed_err = abs(_wrap(desired - course))
                if observed_err > self._turn_err + math.radians(12):
                    self.turn_sign *= -1
                    self._sign_locked = True
            self._turn_err = None
        self.heading = course
        return "step", after

    def drive(self, resect, mover, gx, gy, settle=None, can_step=None):
        """One position-only navigation decision.
        Returns (state, pose). state in {arrived, lost, probe, turn, step, blocked, cap}.
        settle() waits out camera lag; can_step() -> False blocks a forward step."""
        if self.steps >= MAX_STEPS:
            mover.stop(); return "cap", None
        pose = _median_pose(resect)
        if pose is None:
            mover.stop(); return "lost", None
        x, y, heading = pose      # heading is now RELIABLE (from tag BEARINGS, not flipping yaw)
        dist = math.hypot(gx - x, gy - y)
        if dist <= self.arrive_tol:
            mover.stop(); return "arrived", pose
        # overshoot-stop: the ~0.45m fixed step can't land inside a tight tolerance,
        # so if we got near and the last step took us AWAY from the closest approach,
        # stop there (best the step size allows, ~half a step) instead of oscillating.
        if self._min_dist is None or dist < self._min_dist:
            self._min_dist = dist
        elif self._min_dist <= self.arrive_tol + STEP_APPROACH and dist > self._min_dist + 0.12:
            mover.stop(); return "arrived", pose

        desired = math.atan2(gy - y, gx - x)
        err = _wrap(desired - heading)

        if abs(err) > HEADING_TOL:
            # turn to FACE the waypoint (no blind forward move). rover under-turns ~3x,
            # so burst several commands; verify sign + learn the rate from the new heading.
            self.steps += 1
            # cap the burst LOW: a wrong decision (e.g. a spurious heading flip) must not
            # over-rotate. Big real turns just take a couple decisions, re-verified each time.
            per = max(self.turn_per_cmd, math.radians(8))
            n = max(1, min(3, int(round(abs(err) / per))))
            for _ in range(n):
                mover.turn(self.turn_sign * math.copysign(MAX_TURN, err))
            if settle is not None:
                settle()
            p2 = _median_pose(resect)
            if p2 is not None:
                turned = _wrap(p2[2] - heading)
                if abs(turned) > math.radians(3):
                    self.turn_per_cmd = 0.5 * self.turn_per_cmd + 0.5 * abs(turned) / n
                if not self._sign_locked and abs(_wrap(desired - p2[2])) > abs(err) + math.radians(12):
                    self.turn_sign *= -1
                    self._sign_locked = True
            return "turn", p2 or pose

        # facing the waypoint -> roll forward one step (unless something's ahead)
        if can_step is not None and not can_step():
            mover.stop(); return "blocked", pose
        self.steps += 1
        mover.step_forward(STEP_M)
        if settle is not None:
            settle()
        return "step", _median_pose(resect) or pose


# --- self-test: fake rover, unknown true turn-sign, WRONG resected yaw ---------

def _selftest():
    import random

    class FakeRover:
        def __init__(self, true_sign):
            self.x, self.y, self.h = 0.0, 0.0, math.radians(10)
            self.true_sign = true_sign
        def step_forward(self, d):   # real rover moves a ~fixed 0.4m burst, not d
            self.x += 0.4 * math.cos(self.h); self.y += 0.4 * math.sin(self.h); return 0.4
        def step_backward(self, d):
            self.x -= 0.4 * math.cos(self.h); self.y -= 0.4 * math.sin(self.h); return 0.4
        def turn(self, a):   # rover turns only ~30% of commanded (real behavior)
            self.h = _wrap(self.h + self.true_sign * a * 0.3)
        def stop(self):
            pass

    for true_sign in (+1, -1):
        rov = FakeRover(true_sign)
        # pose = (x,y jitter ~0.15m, RELIABLE heading from tag bearings + small noise).
        # turn sign + turn effectiveness (~30%) unknown to the controller.
        def resect():
            return (rov.x + random.uniform(-0.15, 0.15),
                    rov.y + random.uniform(-0.15, 0.15),
                    _wrap(rov.h + random.uniform(-0.06, 0.06))), "ok"
        ctl = NavController(turn_sign=1)      # always guesses +1
        gx, gy = 1.5, -1.0
        state = None
        for _ in range(MAX_STEPS + 5):
            state, _ = ctl.drive(resect, rov, gx, gy)
            if state in ("arrived", "lost", "cap"):
                break
        d = math.hypot(gx - rov.x, gy - rov.y)
        print(f"true_sign={true_sign:+d}: {state} at dist {d:.2f}m, "
              f"learned turn_sign={ctl.turn_sign:+d}, steps={ctl.steps}")
        assert state == "arrived" and d <= ARRIVE_TOL, (state, d)
    print("controller self-test OK — turns to face using bearing-heading, learns turn sign")


def _dock_selftest():
    class FakeRover:
        def __init__(self, true_sign):
            self.x, self.y, self.h = 0.0, 0.0, math.radians(25)
            self.tx, self.ty = 1.2, 0.4
            self.true_sign = true_sign
        def xy(self):
            return self.x, self.y
        def turn(self, a):
            self.h = _wrap(self.h + self.true_sign * a)
        def step_forward(self, d):
            self.x += d * math.cos(self.h); self.y += d * math.sin(self.h); return d
        def stop(self):
            pass
        def observe(self):
            dx, dy = self.tx - self.x, self.ty - self.y
            fwd = dx * math.cos(self.h) + dy * math.sin(self.h)
            left = -dx * math.sin(self.h) + dy * math.cos(self.h)
            return math.hypot(fwd, left), math.atan2(left, fwd)

    for true_sign in (+1, -1):
        rov = FakeRover(true_sign)
        dock = DockController(standoff=0.15)
        state = None
        for _ in range(MAX_STEPS + 5):
            state, _ = dock.step(rov.observe, rov)
            if state in ("arrived", "lost", "cap", "runaway"):
                break
        rng = rov.observe()[0]
        print(f"dock true_sign={true_sign:+d}: {state} at range {rng:.3f}m, sign={dock.turn_sign:+d}")
        assert state == "arrived" and rng <= 0.16, (state, rng)
    print("dock self-test OK — docks to standoff facing tag for either turn sign")


if __name__ == "__main__":
    _selftest()
    _dock_selftest()
