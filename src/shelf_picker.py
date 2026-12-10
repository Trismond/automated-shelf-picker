# shelf_picker.py - camera-guided shelf picker for the arm
#
# Servo control, kinematics and the pick-and-place sequence / run_pick loop are the same
# as in shelf_picker_sim.py. The only change is the scan:
#   - the camera frame is undistorted, then rotated 90 deg left
#   - the ArUco marker pose is solved in 3D (solvePnP) instead of a flat homography
#   - each object's pixel is intersected with the plane the objects sit on (ray / plane),
#     and the search mask is the projected shelf VOLUME, so the top row under the marker is covered
#
# The camera window streams live the whole time, also while the arm runs its pick sequence.
#
# Commands at the prompt: 1 (pick by shape only) / 2 (by color only) / 3 (by color and shape),
#                         s (scan only) / q / r
# The drop location always depends on the picked object's color.
#
# The last arm position is saved to arm_state.json after each pick sequence and whenever the program
# stops (q, r, Ctrl+C, error). At startup it is read back: if the arm was left at home, homing is skipped.
#
# Run:  python3 shelf_picker.py          (full program)
#       python3 shelf_picker.py view     (camera window only, the arm does not move; q stops)
# Hold the arm near home before the first command.

import json
import math
import os
import threading
import time
from collections import Counter, deque

import board
import busio
import cv2
import numpy as np
from adafruit_pca9685 import PCA9685
from time import sleep

# ============================================================
# PICK SETTINGS
# ============================================================

PICK_COLORS = ("red", "green")       # colors the user may ask for (white is not used yet)
PICK_SHAPES = ("circle", "square")   # shapes the user may ask for (triangles are detected but not picked)

BASE = 0                             # servo 0 = base rotation
GRIPPER = 5                          # servo 5 = gripper

BASE_START_DEG = 0.0                 # base angle that faces the shelf
BASE_APPROACH_DEG = 90.0             # base angle used while the arm moves to the object
DROP_BASE_DEG = {                    # where each color is dropped
    "green": 90.0,                   # same side as the approach angle
    "red": 55.0,                    # same side as green, between the shelf (0) and green (90)
}                                    # (servo 0 range is about -45 .. +146 deg, so both are well inside it)

GRIP_OPEN_DEG = 90.0
GRIP_CLOSED_DEG = 15.0
GRIP_RELEASE_DEG = 30.0              # gripper angle when releasing the object at the bin (GRIP_OPEN_DEG is only
                                     # used to open around the object at the shelf)

LIFT_MM = 0.0          # raise the object this much after gripping, before swinging (0 = off)
RETRACT_X_MM = 75.0    # after release, pull the tip back to this x before the base swings again
                       # (reachable down to ~70 mm on the top row with the current limits)

# Low release: after the base swings to the drop angle, the tip is lowered to DROP_Y_MM[color] so the object
# does not fall from the pick height. This is BELOW the normal workspace (Y_MIN = 130), so it is checked
# with the IK only. With the tool held level, y ~ 60 needs shoulder angle < servo 1's lower limit, so the
# tool is allowed to tilt down (negative phi) for this move; it only tilts as far as it has to.
# After every release the arm goes back to the home pose (go_home) before the sequence continues.
HOLD_HOME_COLORS = ()            # colors that go to the home pose (base at HOLD_HOME_BASE_DEG) right after they
                                 # are gripped. Empty now: red no longer swings to the far side.
HOLD_HOME_BASE_DEG = -90.0       # base angle used in that home pose (servo 0 limit currently stops it at -45)
DROP_Y_MM = {                    # tip height at release per color (robot Y, same frame as ROBOT_ROW_HEIGHTS_MM)
    "green": 50.0,
    "red": 50.0,                 # None = no low release for that color (release at the pick height)
}
DROP_X_MM = 120.0                # tip x at release; None = keep the x the tip had when it gripped
DROP_PHI_RANGE = (-90.0, 0.0)    # tool pitch (deg) allowed while lowering to the drop height. The pitch does
                                 # not matter at the bin, so it is left almost free (0 = level, -90 = straight
                                 # down). The real limits are the servo ranges and the L1 + L2 reach, e.g.
                                 # (x = 100, y = 30) is reachable with good margin at a tool pitch of ~ -58 deg.

SETTLE_S = 0.3         # pause after each base move
GRIP_S = 0.6           # pause after each gripper move
SERVO_4_S = 0.6

PICK_TOP_FIRST = True          # order: top -> bottom (False = bottom -> top)
MAX_ATTEMPTS_PER_ROW = 2       # (unused now: the shelf is scanned once, objects are not re-scanned)

SERVO_4 = 4
HOME_SERVO_4_DEG = 5.0         # servo 4 at the home pose
HOME_GRIPPER_DEG = 15.0        # servo 5 (gripper) at the home pose (= GRIP_CLOSED_DEG)
SERVO_4_START_DEG = 0.0
SERVO_4_APPROACH_DEG = -75.0

SERVO_2 = 2
SERVO_2_START_DEG = -90.0
SERVO_2_APPROACH_DEG = 0.0
SERVO_2_S = 0.6                # pause after each servo 2 move (servo_2() used this but it was undefined)

# Camera-clear scan pose: from home, servo 1 adds this much and servo 2 adds this much so the
# camera has a clear view of the shelf. Every scan is taken in this pose; then both return to home.
CLEAR_VIEW_SERVO_1_ADD_DEG = 45.0
CLEAR_VIEW_SERVO_2_ADD_DEG = 90.0
CLEAR_VIEW_WAIT_S = 3.0           # hold in the clear-view pose before each scan

# ============================================================
# CAMERA / VISION SETTINGS
# ============================================================

CALIBRATION_FILE = "camera_calibration_data.npz"
CAMERA_INDEX = 0

# The camera is mounted turned 90 deg to the right, so every frame is rotated back 90 deg
# Clockwise (after undistortion) before detection. Options: "ccw", "cw", "180", None.
# Shelf coordinates come from the marker itself, so this does not change the picked positions;
# if the preview looks sideways, just try the other direction.
CAMERA_ROTATION = "cw"

ARUCO_DICTIONARY = cv2.aruco.DICT_4X4_50
ARUCO_ID = 5

# Shelf frame: x = left -> right across the shelf, y = up from the bottom of the shelf.
SHELF_WIDTH_MM = 59.0
SHELF_HEIGHT_MM = 117.0
MARKER_SIZE_MM = 40.0        # black outer square only, without the white border
WHITE_BORDER_MM = 12.0       # white border between the shelf top and the black square

# 3D settings (the marker plane is the front of the shelf; depth is measured BEHIND it)
OBJECT_DEPTH_MM = 0.0        # how far behind the marker plane the object's visible face / center sits.
                             # 0 = same plane as the marker (old homography behaviour).
                             # MEASURE this and set it; it removes the parallax error on the rows.
SHELF_DEPTH_MM = 60.0        # how deep the shelf is; sets the size of the search mask
MASK_MARGIN_MM = 5.0         # extra margin around the shelf volume in the search mask

# Shelf y (mm above the shelf bottom) of the object centers: top, middle, bottom.
# Measured from the live view (marker = 40 mm ruler) with OBJECT_DEPTH_MM = 0; raise a value to
# move its cross UP in the preview, lower it to move it down. Re-check if you change OBJECT_DEPTH_MM.
SHELF_ROW_LOCATIONS_MM = [101.0, 67.0, 32.0]
ROW_TOLERANCE_MM = 20.0                      # keep below half the 35 mm row spacing
Z_DIRECTION = 1.0                            # +1: increasing shelf x is robot +Z, -1: opposite

MIN_OBJECT_AREA = 750        # pixels

# The camera streams (and the preview window updates) continuously in a background thread,
# also while the arm is moving. A scan uses the frames that arrive AFTER it is requested,
# merged so a single bad frame does not add or remove an object.
SCAN_FRAMES = 5              # frames with the marker visible that are merged
SCAN_TIMEOUT_S = 5.0         # give up if the marker is not seen for this long
MERGE_DIST_MM = 10.0         # detections closer than this (same color + row) are the same object

SHOW_PREVIEW = True          # live window with the detection overlay (auto-off if no display)
SHOW_DEBUG_OVERLAY = False   # False = window looks like the original detection.py (marker, contours,
                             # "shape, color, row X Y Z" labels). True adds the shelf box, the three row
                             # crosses and a marker distance / tilt line, for aiming the camera.
SAVE_SCAN_IMAGE = "last_scan.jpg"   # latest annotated frame, saved after each scan (None = off)


# ============================================================
# SERVOS (from arm.py)
# ============================================================
# The angle you type is the same angle the kinematics uses (theta):
#   joint 1 (servo 1): theta1 = angle of L1 above the forward horizontal (vertical = 90)
#   joint 2 (servo 2): theta2 = relative angle between L1's extension and L2 (L2 forward with L1 vertical = -90)
# Each servo has THETA_HOME = the true joint angle when you send its CENTER pulse.
#   code_angle = theta - THETA_HOME      pulse = center + dir * code_angle * us_deg

pca = PCA9685(busio.I2C(board.SCL, board.SDA))
pca.frequency = 50

US_DEG = 11.1   # placeholder: 2000 us per 180 deg. MEASURE per servo and replace.

# Servo 1 calibration: runs at the standard US_DEG (11.1 us/deg).
# Home = 90 deg. Typing -40 must land on the 2419 us pulse (the position it reached
# before), so the home/center pulse is back-computed: 2419 - (90 - (-40)) * 11.1 = 976 us.
S1_HOME = 90.0
S1_REF_THETA = -40.0
S1_REF_US = 2419
S1_CENTER = round(S1_REF_US - (S1_HOME - S1_REF_THETA) * US_DEG)   # 976 us

# center     = pulse (us) at the home pose
# theta_home = true joint angle (deg) at the center pulse
# lo/hi      = measured safe pulse limits (us)
# dir        = +1 if a LARGER joint angle needs a LARGER pulse, -1 if a SMALLER pulse
SERVOS = {
    0: dict(center=880,  theta_home=0.0,   lo=380,  hi=2500, dir=+1, us_deg=US_DEG),
    # servo 1: home = 90 deg (L1 vertical). Smaller angle -> larger pulse, so dir = -1.
    # TODO: add the measured 5 deg offset here once the sign is confirmed
    1: dict(center=S1_CENTER, theta_home=S1_HOME, lo=500, hi=2500, dir=1, us_deg=US_DEG),
    # servo 2: home = 0 deg at the 1620 us center pulse (the position that used to be entered as 93)
    2: dict(center=1620, theta_home=-90.0, lo=500,  hi=2500, dir=-1, us_deg=US_DEG),
    # servo 3: home = -45 deg at the 2494 us center pulse
    3: dict(center=1995, theta_home=-45.0, lo=1200, hi=2500, dir=1, us_deg=US_DEG),
    4: dict(center=1360, theta_home=5.0,   lo=500, hi=2500, dir=+1, us_deg=US_DEG),  # lo/hi GUESSED
    5: dict(center=1360, theta_home=0.0,   lo=500, hi=2500, dir=+1, us_deg=US_DEG),  # lo/hi GUESSED
}

current = {0: 0.0, 1: 180.0, 2: -100.0, 3: -45.0, 4: 5.0, 5: 15.0}  # last commanded joint angle per servo (assumed at theta_home on first move)


def theta_to_us(ch, theta):
    s = SERVOS[ch]
    code = theta - s["theta_home"]
    us = s["center"] + s["dir"] * code * s["us_deg"]
    return max(s["lo"], min(s["hi"], us))          # never leave measured limits


def us_to_theta(ch, us):
    s = SERVOS[ch]
    return s["theta_home"] + s["dir"] * (us - s["center"]) / s["us_deg"]


arm_released = False     # True after release(): the servos are limp, so the saved angles are no longer true
pulses_sent = False      # True once any servo has been commanded in this run


def send(ch, us):
    global arm_released, pulses_sent
    pca.channels[ch].duty_cycle = int(us / 20000 * 0xFFFF)
    arm_released = False
    pulses_sent = True


def move(ch, target, step=2.0, delay=0.02):
    """Move smoothly to a joint angle (deg). Returns (final_angle, pulse_us)."""
    target = us_to_theta(ch, theta_to_us(ch, target))   # apply limits
    start = current.get(ch, SERVOS[ch]["theta_home"])
    n = max(1, int(abs(target - start) / step))
    for i in range(1, n + 1):
        th = start + (target - start) * i / n
        send(ch, theta_to_us(ch, th))
        current[ch] = th                    # updated every step, so a Ctrl+C mid-move saves the true angle
        time.sleep(delay)
    current[ch] = target
    return target, theta_to_us(ch, target)


def release():
    global arm_released
    for ch in SERVOS:
        pca.channels[ch].duty_cycle = 0
    arm_released = True


# ============================================================
# SAVED ARM POSITION
# ============================================================
# The last commanded angle of every servo is written to STATE_FILE when a pick sequence finishes
# and when the program stops (Ctrl+C, q, r, or an error). At startup the file is read:
#   - the saved angles become `current`, so the first smooth move starts from where the arm really is
#   - if the arm was left at home, the homing move is skipped; otherwise the arm is homed
# If the file is missing or unreadable, or the arm was released (r), the old behaviour is used
# (hold the arm near home, then it is homed).

STATE_FILE = "arm_state.json"
HOME_TOLERANCE_DEG = 1.0     # a saved angle this close to its home angle counts as "at home"


def home_angles():
    """Home pose of every servo except the base (the base is never moved by homing)."""
    angles = {ch: SERVOS[ch]["theta_home"] for ch in (1, 2, 3)}
    angles[4] = HOME_SERVO_4_DEG
    angles[5] = HOME_GRIPPER_DEG
    return angles


def save_state():
    """Write the last commanded angles to STATE_FILE (written to a temp file first, so a crash
    during the write never leaves a half-written file)."""
    data = dict(angles={str(ch): round(float(th), 2) for ch, th in current.items()},
                released=arm_released,
                saved_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    tmp = STATE_FILE + ".tmp"
    try:
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, STATE_FILE)
    except OSError as e:
        print(f"  (could not save the arm position: {e})")


def load_state():
    """Saved state dict {"angles": {ch: deg}, "released": bool}, or None if there is no usable file."""
    try:
        with open(STATE_FILE) as f:
            data = json.load(f)
        angles = {int(ch): float(th) for ch, th in data["angles"].items()}
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not all(ch in angles for ch in SERVOS):
        return None
    return dict(angles=angles, released=bool(data.get("released", False)),
                saved_at=data.get("saved_at", "?"))


def is_at_home(angles):
    return all(abs(angles[ch] - th) <= HOME_TOLERANCE_DEG for ch, th in home_angles().items())


# ============================================================
# KINEMATICS (from arm_ik.py)
# ============================================================
#   theta1 = angle of L1 above the forward horizontal (vertical = 90)
#   theta2 = angle of L2 relative to the extension of L1   (L2 forward with L1 vertical = -90)
#   theta3 = angle of L3 relative to the extension of L2   (ASSUMED same sign convention, CCW = +)
#   phi    = theta1 + theta2 + theta3 = absolute pitch of L3 (0 = pointing straight forward)
# Frame: +x forward, +y up, side view. The shoulder pivot (servo 1 axis) is at (BASE_X, BASE_Y).
#
# Forward kinematics:
#   elbow = base  + L1 * (cos t1,        sin t1)
#   wrist = elbow + L2 * (cos(t1+t2),    sin(t1+t2))
#   tip   = wrist + L3 * (cos phi, sin phi) + TIP_DROP * (sin phi, -cos phi)

L1, L2, L3 = 79.0, 76.0, 147.0
TIP_DROP = 19.0             # mm, tip is this far below the end of L3 (perpendicular to L3)
BASE_X, BASE_Y = 0.0, 89.0
JOINTS = (1, 2, 3)          # servo channels for joints 1, 2, 3

# Allowed tip workspace (mm). Targets outside this box are refused before any IK or move.
X_MAX = 120.0               # x must be <= 120
Y_MIN, Y_MAX = 130.0, 210.0 # y must be between 130 and 210

PHI_RANGE = (0.0, 0.0)      # tool pitch locked level (0 = L3 horizontal, -90 = pointing down)
MIN_MARGIN = 5.0            # deg; keep this far from every servo limit when a solution allows it
MAX_JOINT_STEP = 8.0        # deg; a straight-line path with a bigger jump between steps is refused


def fk(t1, t2, t3):
    """Joint angles (deg) -> (tip_x, tip_y, phi) with phi in deg."""
    a1 = math.radians(t1)
    a2 = math.radians(t1 + t2)
    a3 = math.radians(t1 + t2 + t3)
    x = BASE_X + L1 * math.cos(a1) + L2 * math.cos(a2) + L3 * math.cos(a3) + TIP_DROP * math.sin(a3)
    y = BASE_Y + L1 * math.sin(a1) + L2 * math.sin(a2) + L3 * math.sin(a3) - TIP_DROP * math.cos(a3)
    return x, y, t1 + t2 + t3


def _limits(ch):
    s = SERVOS[ch]
    return sorted((us_to_theta(ch, s["lo"]), us_to_theta(ch, s["hi"])))


def _angle_ok(ch, theta):
    a, b = _limits(ch)
    return a - 1e-6 <= theta <= b + 1e-6


def _two_link(wx, wy):
    """Wrist point relative to the shoulder -> [(t1, t2) elbow-up, (t1, t2) elbow-down] in deg."""
    c2 = (wx * wx + wy * wy - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    if c2 < -1.0 or c2 > 1.0:
        return []
    out = []
    for t2 in (-math.acos(c2), math.acos(c2)):
        t1 = math.atan2(wy, wx) - math.atan2(L2 * math.sin(t2), L1 + L2 * math.cos(t2))
        out.append((math.degrees(t1), math.degrees(t2)))
    return out


def margin(sol):
    """Smallest distance (deg) from any of the three joint angles to its servo limit."""
    m = 1e9
    for ch, th in zip(JOINTS, sol[:3]):
        a, b = _limits(ch)
        m = min(m, th - a, b - th)
    return m


def ik_all(x, y, phi_range=None):
    """Every solution (t1, t2, t3, phi) inside the servo limits for tip (x, y).
    phi_range = (lo, hi) tool pitch in deg to search; None = the default PHI_RANGE (level)."""
    lo, hi = PHI_RANGE if phi_range is None else phi_range
    sols = []
    for k in range(int(lo), int(hi) + 1):
        phi = float(k)
        pr = math.radians(phi)
        wx = x - L3 * math.cos(pr) - TIP_DROP * math.sin(pr) - BASE_X
        wy = y - L3 * math.sin(pr) + TIP_DROP * math.cos(pr) - BASE_Y
        for t1, t2 in _two_link(wx, wy):
            t3 = phi - t1 - t2
            t3 = (t3 + 180.0) % 360.0 - 180.0            # wrap into -180..180
            if _angle_ok(1, t1) and _angle_ok(2, t2) and _angle_ok(3, t3):
                sols.append((t1, t2, t3, phi))
    return sols


def ik(x, y, prev=None, phi_range=None):
    """Tip (x, y) mm -> (t1, t2, t3, phi) deg. prev = previous (t1, t2, t3, ...) to stay close to.
    phi_range = optional (lo, hi) tool pitch to allow instead of PHI_RANGE.
    Raises ValueError if the point can't be reached inside the servo limits."""
    sols = ik_all(x, y, phi_range)
    if not sols:
        d = math.hypot(x - BASE_X, y - BASE_Y)
        raise ValueError(f"({x:.0f}, {y:.0f}) mm can't be reached within the servo limits "
                         f"(distance from shoulder {d:.0f} mm, arm reach up to {L1 + L2 + math.hypot(L3, TIP_DROP):.0f} mm)")
    sols = [q for q in sols if margin(q) >= MIN_MARGIN] or sols
    if prev is None:   # most clearance from the servo limits
        return max(sols, key=margin)
    return min(sols, key=lambda s: sum((a - b) ** 2 for a, b in zip(s[:3], prev[:3])))


def in_workspace(x, y):
    return x <= X_MAX and Y_MIN <= y <= Y_MAX


def current_pose():
    """Last commanded (t1, t2, t3), or None if not all three joints have moved yet."""
    if all(ch in current for ch in JOINTS):
        return tuple(current[ch] for ch in JOINTS)
    return None


def _joint_move(start, target, step_deg=2.0, delay=0.02):
    """Move all three joints together, in a straight line in joint space."""
    n = max(1, int(max(abs(b - a) for a, b in zip(start, target)) / step_deg))
    for i in range(1, n + 1):
        for ch, a, b in zip(JOINTS, start, target):
            th = a + (b - a) * i / n
            send(ch, theta_to_us(ch, th))
            current[ch] = th
        time.sleep(delay)


def move_xy(x, y, step_mm=2.0, delay=0.02, check_workspace=True, phi_range=None):
    """Move the tip to (x, y). Returns (t1, t2, t3, phi).
    Straight-line tip path when possible, otherwise a joint-space move.
    The whole path is solved and checked BEFORE anything moves.
    phi_range = optional (lo, hi) tool pitch allowed for this move (default: PHI_RANGE, level).
    With a range, each step takes the solution closest to the previous pose, so the tool only
    tilts as far as the height requires."""
    if check_workspace and not in_workspace(x, y):
        raise ValueError(f"({x:.0f}, {y:.0f}) mm is outside the allowed workspace "
                         f"(x <= {X_MAX:.0f}, {Y_MIN:.0f} <= y <= {Y_MAX:.0f})")
    goal = ik(x, y, None, phi_range)                    # validates the end point first
    cur = current_pose() or tuple(current.get(ch, SERVOS[ch]["theta_home"]) for ch in JOINTS)
    x0, y0, _ = fk(*cur)
    n = max(1, int(math.hypot(x - x0, y - y0) / step_mm))
    path, prev = [], cur
    try:
        for i in range(1, n + 1):
            sol = ik(x0 + (x - x0) * i / n, y0 + (y - y0) * i / n, prev, phi_range)
            if max(abs(a - b) for a, b in zip(sol[:3], prev)) > MAX_JOINT_STEP:
                raise ValueError("joint jump")
            path.append(sol)
            prev = sol
    except ValueError:                                   # can't follow a straight line from here
        _joint_move(cur, goal[:3], delay=delay)
        return goal
    for sol in path:
        for ch, th in zip(JOINTS, sol[:3]):
            send(ch, theta_to_us(ch, th))
            current[ch] = th
        time.sleep(delay)
    return path[-1]


# ============================================================
# SHELF GEOMETRY
# ============================================================

ROBOT_X_MM = 120.0                       # shelf is 120 mm from the arm
ROBOT_ROW_HEIGHTS_MM = [210.0, 165.0, 125.0]    # top, middle, bottom (robot Y)
ROW_NAMES = ["top", "middle", "bottom"]

# Marker frame used by solvePnP: origin = center of the black square,
# x = right, y = up, z = out of the marker toward the camera (objects are at negative z).
TAG_CENTER_X_MM = SHELF_WIDTH_MM / 2.0
TAG_CENTER_Y_MM = SHELF_HEIGHT_MM + WHITE_BORDER_MM + MARKER_SIZE_MM / 2.0   # in shelf coordinates

_h = MARKER_SIZE_MM / 2.0
MARKER_OBJECT_POINTS = np.array([[-_h,  _h, 0.0],     # top-left
                                 [ _h,  _h, 0.0],     # top-right
                                 [ _h, -_h, 0.0],     # bottom-right
                                 [-_h, -_h, 0.0]],    # bottom-left (OpenCV corner order)
                                dtype=np.float32)


def make_object(row_index, color, shape, shelf_x, shelf_y):
    """Same object dict the pick code has always used."""
    return dict(shape=shape, color=color,
                shelf_x_mm=round(shelf_x, 2), shelf_y_mm=round(shelf_y, 2),
                row=ROW_NAMES[row_index], row_index=row_index,
                robot_x_mm=ROBOT_X_MM,
                robot_y_mm=ROBOT_ROW_HEIGHTS_MM[row_index],
                robot_z_mm=round(Z_DIRECTION * (shelf_x - SHELF_WIDTH_MM / 2.0), 2))


# ============================================================
# CAMERA + VISION
# ============================================================

camera = None
camera_matrix = None
dist_coeffs = None
last_marker_info = None      # (distance mm, tilt deg) of the marker in the last detect_frame call

_ROTATE_CODES = {
    "ccw": cv2.ROTATE_90_COUNTERCLOCKWISE,
    "cw": cv2.ROTATE_90_CLOCKWISE,
    "180": cv2.ROTATE_180,
}

aruco_dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICTIONARY)
try:
    # OpenCV 4.7 and newer
    _aruco_detector = cv2.aruco.ArucoDetector(aruco_dictionary, cv2.aruco.DetectorParameters())

    def detect_aruco(image):
        return _aruco_detector.detectMarkers(image)
except AttributeError:
    # Older OpenCV versions
    _aruco_parameters = cv2.aruco.DetectorParameters_create()

    def detect_aruco(image):
        return cv2.aruco.detectMarkers(image, aruco_dictionary, parameters=_aruco_parameters)


def rotate_image(image):
    code = _ROTATE_CODES.get(CAMERA_ROTATION)
    return image if code is None else cv2.rotate(image, code)


def rotate_camera_matrix(K, width, height, rotation):
    """Intrinsics of the image after cv2.rotate. width/height = size BEFORE the rotation.
    Distortion must already be removed (frames are undistorted first)."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    if rotation == "ccw":        # (x, y) -> (y, W-1-x)
        new = [[fy, 0, cy], [0, fx, width - 1 - cx], [0, 0, 1]]
    elif rotation == "cw":       # (x, y) -> (H-1-y, x)
        new = [[fy, 0, height - 1 - cy], [0, fx, cx], [0, 0, 1]]
    elif rotation == "180":      # (x, y) -> (W-1-x, H-1-y)
        new = [[fx, 0, width - 1 - cx], [0, fy, height - 1 - cy], [0, 0, 1]]
    else:
        return K.copy()
    return np.array(new, dtype=np.float64)


def setup_camera():
    """Load the calibration and open the camera. Called once, before the arm moves."""
    global camera, camera_matrix, dist_coeffs
    calibration = np.load(CALIBRATION_FILE)
    camera_matrix = calibration["camera_matrix"].astype(np.float64)
    dist_coeffs = calibration["dist_coeffs"]
    camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        raise RuntimeError("Could not open camera.")
    try:
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)          # keep the frame queue short (not all drivers obey)
    except Exception:
        pass


def close_camera():
    stop_vision()
    if camera is not None:
        camera.release()
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass


def create_color_masks(image):
    """Masks for the colors the arm can pick (red, green)."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    masks = {}

    # Red wraps around the HSV hue boundary
    red_low = cv2.inRange(hsv, np.array([0, 80, 60]), np.array([10, 255, 255]))
    red_high = cv2.inRange(hsv, np.array([170, 80, 60]), np.array([180, 255, 255]))
    masks["red"] = cv2.bitwise_or(red_low, red_high)

    masks["green"] = cv2.inRange(hsv, np.array([35, 50, 40]), np.array([90, 255, 255]))

    # Remove noise and close small gaps
    kernel = np.ones((5, 5), np.uint8)
    for color in masks:
        masks[color] = cv2.morphologyEx(masks[color], cv2.MORPH_OPEN, kernel)
        masks[color] = cv2.morphologyEx(masks[color], cv2.MORPH_CLOSE, kernel)
    return masks


def classify_shape(contour):
    """Classify a contour as triangle, square, or circle."""
    perimeter = cv2.arcLength(contour, True)
    if perimeter == 0:
        return "unknown"

    approximation = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
    vertex_count = len(approximation)
    area = cv2.contourArea(contour)
    if area == 0:
        return "unknown"

    if vertex_count == 3:
        return "triangle"

    if vertex_count == 4:
        width, height = cv2.minAreaRect(contour)[1]
        if width == 0 or height == 0:
            return "unknown"
        if min(width, height) / max(width, height) > 0.90:
            return "square"
        return "unknown"

    circularity = 4.0 * np.pi * area / (perimeter * perimeter)
    if circularity > 0.75:
        return "circle"
    return "unknown"


def contour_center(contour):
    m = cv2.moments(contour)
    if m["m00"] == 0:
        return None
    return m["m10"] / m["m00"], m["m01"] / m["m00"]


def shelf_row(shelf_y):
    """Closest row index for a shelf y, or None if it is not near any row."""
    errors = [abs(loc - shelf_y) for loc in SHELF_ROW_LOCATIONS_MM]
    row_index = int(np.argmin(errors))
    return row_index if errors[row_index] <= ROW_TOLERANCE_MM else None


def pixel_to_shelf(u, v, pose):
    """Image pixel -> (shelf_x, shelf_y) mm on the plane OBJECT_DEPTH_MM behind the marker plane.
    The pixel is turned into a ray from the camera and intersected with that plane."""
    ray_cam = pose["K_inv"] @ np.array([u, v, 1.0])
    ray = pose["R"].T @ ray_cam                         # ray direction in the marker frame
    cam = pose["cam"]                                   # camera position in the marker frame
    if abs(ray[2]) < 1e-9:
        return None
    s = (-OBJECT_DEPTH_MM - cam[2]) / ray[2]
    if s <= 0:
        return None
    p = cam + s * ray
    return p[0] + TAG_CENTER_X_MM, p[1] + TAG_CENTER_Y_MM


def shelf_to_marker(shelf_x, shelf_y, depth):
    """Shelf coordinates + depth behind the marker plane -> marker-frame 3D point."""
    return [shelf_x - TAG_CENTER_X_MM, shelf_y - TAG_CENTER_Y_MM, -depth]


def project(points, rvec, tvec, K):
    pts = np.array(points, dtype=np.float64).reshape(-1, 1, 3)
    img, _ = cv2.projectPoints(pts, rvec, tvec, K, None)
    return img.reshape(-1, 2)


def shelf_volume_hull(rvec, tvec, K):
    """Image outline of the whole 3D shelf box (width x height x depth) - the detection area."""
    m = MASK_MARGIN_MM
    xs = (-m, SHELF_WIDTH_MM + m)
    ys = (-m, SHELF_HEIGHT_MM + m)
    zs = (-SHELF_DEPTH_MM, m)                           # depth behind the marker plane, and a bit in front
    corners = [shelf_to_marker(x, y, -z) for x in xs for y in ys for z in zs]
    pts = project(corners, rvec, tvec, K)
    return cv2.convexHull(np.round(pts).astype(np.int32))


def detect_frame(frame):
    """One camera frame -> (detections, annotated_image).
    detections is None when the marker is not visible."""
    global last_marker_info
    last_marker_info = None
    undistorted = cv2.undistort(frame, camera_matrix, dist_coeffs)
    height, width = undistorted.shape[:2]
    image = rotate_image(undistorted)
    clean = image.copy()             # colors are read from this copy; overlays are drawn on `image` only
    K = rotate_camera_matrix(camera_matrix, width, height, CAMERA_ROTATION)

    corners, ids, _ = detect_aruco(image)
    marker_index = None
    if ids is not None:
        for index, marker_id in enumerate(ids.flatten()):
            if marker_id == ARUCO_ID:
                marker_index = index
                break
    if marker_index is None:
        text = "ArUco marker not detected" if ids is None else f"Marker ID {ARUCO_ID} not found"
        cv2.putText(image, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return None, image

    # --- 3D pose of the marker (replaces the flat homography) ---
    image_points = corners[marker_index][0].astype(np.float32)
    ok, rvec, tvec = cv2.solvePnP(MARKER_OBJECT_POINTS, image_points, K, None,
                                  flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        cv2.putText(image, "Marker pose failed", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return None, image

    R, _ = cv2.Rodrigues(rvec)
    pose = dict(R=R, cam=-R.T @ tvec.reshape(3), K_inv=np.linalg.inv(K))
    tilt = math.degrees(math.acos(min(1.0, abs(float((R @ np.array([0.0, 0.0, 1.0]))[2])))))
    last_marker_info = (float(np.linalg.norm(tvec)), tilt)   # distance (mm), angle off head-on (deg)

    # --- search area = projected shelf volume ---
    hull = shelf_volume_hull(rvec, tvec, K)
    region = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(region, hull, 255)

    if SHOW_DEBUG_OVERLAY:
        cv2.polylines(image, [hull], True, (255, 255, 0), 1)
        # row targets (where the arm will aim) so the alignment can be checked by eye
        for i, name in enumerate(ROW_NAMES):
            target = project([shelf_to_marker(SHELF_WIDTH_MM / 2.0, SHELF_ROW_LOCATIONS_MM[i], OBJECT_DEPTH_MM)],
                             rvec, tvec, K)[0]
            cv2.drawMarker(image, (int(target[0]), int(target[1])), (255, 255, 0), cv2.MARKER_CROSS, 14, 1)
            cv2.putText(image, name, (int(target[0]) + 8, int(target[1]) + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1, cv2.LINE_AA)

    # --- objects ---
    detections = []
    for color_name, color_mask in create_color_masks(clean).items():
        color_mask = cv2.bitwise_and(color_mask, region)
        contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if cv2.contourArea(contour) < MIN_OBJECT_AREA:
                continue
            shape_name = classify_shape(contour)
            if shape_name == "unknown":
                continue
            center = contour_center(contour)
            if center is None:
                continue
            pixel_x, pixel_y = center

            shelf_pos = pixel_to_shelf(pixel_x, pixel_y, pose)
            if shelf_pos is None:
                continue
            shelf_x, shelf_y = shelf_pos
            row_index = shelf_row(shelf_y)
            if row_index is None:
                continue

            detections.append(dict(color=color_name, shape=shape_name, row_index=row_index,
                                   shelf_x=shelf_x, shelf_y=shelf_y))

            cv2.drawContours(image, [contour], -1, (255, 0, 255), 2)
            cv2.circle(image, (int(pixel_x), int(pixel_y)), 5, (0, 255, 255), -1)
            # same label as the original detection window: shape, color, row, robot X / Y / Z
            label = (f"{shape_name}, {color_name}, {ROW_NAMES[row_index]} "
                     f"X={ROBOT_X_MM:.1f} "
                     f"Y={ROBOT_ROW_HEIGHTS_MM[row_index]:.1f} "
                     f"Z={Z_DIRECTION * (shelf_x - SHELF_WIDTH_MM / 2.0):.1f}")
            cv2.putText(image, label, (10, int(pixel_y) - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1, cv2.LINE_AA)

    cv2.aruco.drawDetectedMarkers(image, [corners[marker_index]], np.array([[ARUCO_ID]]))
    return detections, image


def merge_detections(per_frame):
    """Merge detections from several frames; keep objects seen in at least half of them."""
    clusters = []
    for detections in per_frame:
        for d in detections:
            for c in clusters:
                if (c["color"] == d["color"] and c["row_index"] == d["row_index"]
                        and abs(np.mean(c["xs"]) - d["shelf_x"]) <= MERGE_DIST_MM):
                    c["xs"].append(d["shelf_x"])
                    c["ys"].append(d["shelf_y"])
                    c["shapes"].append(d["shape"])
                    break
            else:
                clusters.append(dict(color=d["color"], row_index=d["row_index"],
                                     xs=[d["shelf_x"]], ys=[d["shelf_y"]], shapes=[d["shape"]]))
    min_hits = (len(per_frame) + 1) // 2
    return [make_object(c["row_index"], c["color"], Counter(c["shapes"]).most_common(1)[0][0],
                        float(np.mean(c["xs"])), float(np.mean(c["ys"])))
            for c in clusters if len(c["xs"]) >= min_hits]


# ---- continuous vision thread ----
# One thread reads the camera, runs detect_frame, updates the preview window and keeps the
# recent results. All OpenCV window calls happen in this thread only.

WINDOW_NAME = "Robot Shelf Vision"
_results = deque(maxlen=120)         # (timestamp, detections or None) for every processed frame
_results_lock = threading.Lock()
_latest_image = None
_vision_thread = None
_vision_stop = threading.Event()


def _vision_loop(stop_on_q):
    global _latest_image, SHOW_PREVIEW
    while not _vision_stop.is_set():
        t_read = time.time()                             # frame is stamped BEFORE the read, so it is never older than its stamp
        success, frame = camera.read()
        if not success:
            time.sleep(0.01)
            continue
        try:
            detections, image = detect_frame(frame)
            if SHOW_DEBUG_OVERLAY and detections is not None and last_marker_info is not None:
                dist, tilt = last_marker_info
                cv2.putText(image, f"marker {dist:.0f} mm, {tilt:.0f} deg off head-on, "
                                   f"{len(detections)} object(s)",
                            (10, image.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        except Exception as e:                           # never let one bad frame kill the stream
            print(f"  (vision error: {e})")
            time.sleep(0.1)
            continue
        with _results_lock:
            _results.append((t_read, detections))
            _latest_image = image
        if SHOW_PREVIEW:
            try:
                cv2.imshow(WINDOW_NAME, image)
                if cv2.waitKey(1) & 0xFF == ord("q") and stop_on_q:
                    _vision_stop.set()
            except cv2.error:
                SHOW_PREVIEW = False                     # no display (e.g. over SSH)
                print("  (no display available - preview off, see " + str(SAVE_SCAN_IMAGE) + ")")


def start_vision(stop_on_q=False):
    """Start the background camera stream (preview window + detections)."""
    global _vision_thread
    if _vision_thread is not None and _vision_thread.is_alive():
        return
    _vision_stop.clear()
    _vision_thread = threading.Thread(target=_vision_loop, args=(stop_on_q,), daemon=True)
    _vision_thread.start()


def stop_vision():
    _vision_stop.set()
    if _vision_thread is not None and _vision_thread.is_alive():
        _vision_thread.join(timeout=2.0)


def scan_shelf():
    """Real scan: same return type as before (list of objects sorted by row).
    Uses the frames the vision thread produces AFTER this call, so the arm's last move is not blurred in.
    Raises RuntimeError if the marker can't be seen, so a blind scan is never read as 'shelf empty'."""
    if _vision_thread is None or not _vision_thread.is_alive():
        raise RuntimeError("camera stream is not running")

    t0 = time.time()
    per_frame = []
    while time.time() - t0 < SCAN_TIMEOUT_S:
        with _results_lock:
            per_frame = [d for t, d in _results if t > t0 and d is not None]
        if len(per_frame) >= SCAN_FRAMES:
            break
        time.sleep(0.02)

    if SAVE_SCAN_IMAGE:
        with _results_lock:
            image = None if _latest_image is None else _latest_image.copy()
        if image is not None:
            cv2.imwrite(SAVE_SCAN_IMAGE, image)
    if not per_frame:
        raise RuntimeError(f"ArUco marker {ARUCO_ID} not visible (check the camera view / " +
                           (f"{SAVE_SCAN_IMAGE})" if SAVE_SCAN_IMAGE else "lighting)"))

    result = merge_detections(per_frame)
    result.sort(key=lambda o: o["row_index"], reverse=not PICK_TOP_FIRST)
    return result


def print_inventory(objects):
    """Print the scan grouped by shelf row, with shape and color."""
    print("\nShelf scan:")
    if not objects:
        print("  (no red or green objects found)")
        return
    for i, name in enumerate(ROW_NAMES):
        row = [o for o in objects if o["row_index"] == i]
        items = ", ".join(f"{o['color']} {o['shape']} (Z={o['robot_z_mm']:+.0f})" for o in row) or "-"
        print(f"  {name:6s} (Y={ROBOT_ROW_HEIGHTS_MM[i]:.0f} mm): {items}")


# ============================================================
# PICK AND PLACE (unchanged)
# ============================================================

def base_to(angle):
    move(BASE, angle)
    time.sleep(SETTLE_S)


def gripper_to(angle):
    move(GRIPPER, angle)
    time.sleep(GRIP_S)

def servo_4(angle):
    move(SERVO_4,angle)
    time.sleep(SERVO_4_S)
def servo_2(angle):
    move(SERVO_2,angle)
    time.sleep(SERVO_2_S)
def retract():
    """Pull the tip back toward the arm at the current height so the base can swing safely."""
    pose = current_pose()
    if pose is None:
        return
    x_now, y, _ = fk(*pose)
    y = min(max(y, Y_MIN), Y_MAX)
    # RETRACT_X_MM is not reachable at every height (top row: arm is fully stretched below x ~ 81 mm),
    # so use the closest reachable x at or above it instead of failing.
    x = RETRACT_X_MM
    while x < x_now and not ik_all(x, y):
        x += 1.0
    if x >= x_now:
        return
    move_xy(x, y, check_workspace=False)


def scan_from_clear_view():
    """Scan with the arm in the camera-clear pose: base left where it is, servo 1 = home + 45 deg,
    servo 2 = home + 90 deg. Waits CLEAR_VIEW_WAIT_S so the image settles, THEN scans, and only after
    the scan succeeds are servo 2 and servo 1 returned to home.
    If the marker is not seen, scan_shelf() raises RuntimeError and the arm stays in the clear-view
    pose so the camera view can be fixed and the scan retried.
    Servo limits still apply, so the angle actually reached is printed."""
    home1 = SERVOS[1]["theta_home"]
    home2 = SERVOS[2]["theta_home"]
    want1 = home1 + CLEAR_VIEW_SERVO_1_ADD_DEG
    want2 = home2 + CLEAR_VIEW_SERVO_2_ADD_DEG

    # The base is NOT moved for the scan (swinging it here knocked the shelf); only servo 1 and 2 move.
    print(f"  scan pose: servo 1 -> {want1:.0f} deg, servo 2 -> {want2:.0f} deg")
    got1, _ = move(1, want1)
    got2, _ = move(2, want2)
    for n, want, got in ((1, want1, got1), (2, want2, got2)):
        if abs(got - want) > 0.5:
            print(f"  note: servo {n} stopped at {got:.1f} deg (limit), asked for {want:.0f} deg")

    time.sleep(CLEAR_VIEW_WAIT_S)                # let the arm and the image settle before scanning
    objects = scan_shelf()                       # raises RuntimeError if the marker is not confirmed

    print("  scan confirmed: servo 2 and servo 1 -> home")
    move(2, home2)
    move(1, home1)
    return objects


def pick_and_place(obj):
    """Run the full pick sequence for one object from the scan."""
    x, y = obj["robot_x_mm"], obj["robot_y_mm"]
    color = obj["color"]

    # Check everything before anything moves
    if not in_workspace(x, y):
        raise ValueError(f"target ({x:.0f}, {y:.0f}) mm is outside the workspace")
    ik(x, y)
    if LIFT_MM:
        ik(x, min(y + LIFT_MM, Y_MAX))
    drop_x = x if DROP_X_MM is None else DROP_X_MM
    drop_y = DROP_Y_MM.get(color)
    if drop_y is not None:
        ik(drop_x, drop_y, None, DROP_PHI_RANGE)      # low release pose must be reachable too
    if abs(obj["robot_z_mm"]) > 10:
        print(f"  note: object is {obj['robot_z_mm']:+.0f} mm off the shelf center; "
              "the arm only reaches the center line")

    # (step 1, the base swing to BASE_APPROACH_DEG, was removed: the base stays where it is)
    servo_2(SERVO_2_APPROACH_DEG)

    servo_2(SERVO_2_START_DEG)
    t1, t2, t3, _ = move_xy(x, y)
    print(f"  2. tip -> ({x:.0f}, {y:.0f}) mm  (theta1 {t1:.1f}, theta2 {t2:.1f}, theta3 {t3:.1f})")
    
    print(f"  3. gripper open ({GRIP_OPEN_DEG:.0f} deg)")
    gripper_to(GRIP_OPEN_DEG)
    print(f"  3.1 SERVO_4 APPROACH ({SERVO_4_APPROACH_DEG:.0f} deg)")
    servo_4(SERVO_4_APPROACH_DEG)
    print(f"  4. base -> {BASE_START_DEG:+.0f} deg (gripper around the object)")
    base_to(BASE_START_DEG)
    print(f"  4.1 SERVO_4 START ({SERVO_4_START_DEG:.0f} deg)")
    servo_4(SERVO_4_START_DEG)
    print(f"  5. gripper close ({GRIP_CLOSED_DEG:.0f} deg)")
    gripper_to(GRIP_CLOSED_DEG)

    if LIFT_MM:
        move_xy(x, min(y + LIFT_MM, Y_MAX))

    if color in HOLD_HOME_COLORS:
        # Red: with the object in the gripper, go to the home pose (joints 1-3 and servo 4 at home,
        # gripper stays closed on the object) but with the base at HOLD_HOME_BASE_DEG instead of
        # the usual approach angle. The arm is pulled back out of the shelf first, then the base swings.
        print(f"  5.1 holding the {color} object: joints -> home, servo 4 -> {HOME_SERVO_4_DEG:.0f} deg")
        for ch in JOINTS:
            move(ch, SERVOS[ch]["theta_home"])
        move(SERVO_4, HOME_SERVO_4_DEG)
        got, _ = move(BASE, HOLD_HOME_BASE_DEG)
        time.sleep(SETTLE_S)
        print(f"  5.2 base -> {got:+.0f} deg")
        if abs(got - HOLD_HOME_BASE_DEG) > 0.5:
            print(f"  note: servo 0 stopped at {got:.1f} deg (limit), asked for {HOLD_HOME_BASE_DEG:.0f} deg")

    drop = DROP_BASE_DEG[color]
    print(f"  6. base -> {drop:+.0f} deg ({color} drop)")
    base_to(drop)

    if drop_y is not None:
        # lower the tip toward the bin (fk/ik move, tool tilts down only as needed)
        rx = x if DROP_X_MM is None else DROP_X_MM
        t1, t2, t3, phi = move_xy(rx, drop_y, check_workspace=False, phi_range=DROP_PHI_RANGE)
        print(f"  6.1 tip lowered to ({rx:.0f}, {drop_y:.0f}) mm  "
              f"(theta1 {t1:.1f}, theta2 {t2:.1f}, theta3 {t3:.1f}, tool pitch {phi:.0f} deg)")

    print(f"  7. gripper open ({GRIP_RELEASE_DEG:.0f} deg), released")
    gripper_to(GRIP_RELEASE_DEG)
    print(f"  7.05 gripper close ({GRIP_CLOSED_DEG:.0f} deg) so it clears the shelf / platform")
    gripper_to(GRIP_CLOSED_DEG)

    # After the release the arm goes back to the home pose: joints first (arm pulled in), then the base
    # swings back to BASE_START_DEG, so every object's sequence starts from the same place as the first
    # one (step 1 no longer moves the base, so without this the next pick started at the drop angle).
    print(f"  8. arm -> home (joints 1-3, servo 4 = {HOME_SERVO_4_DEG:.0f} deg, gripper = {HOME_GRIPPER_DEG:.0f} deg)")
    go_home()
    print(f"  8.1 base -> {BASE_START_DEG:+.0f} deg (home)")
    base_to(BASE_START_DEG)


def go_home():
    """Joints 1-3 to their home angles together (straight line in joint space), then servo 4 and the
    gripper to their home angles. The base is not moved."""
    cur = current_pose() or tuple(current.get(ch, SERVOS[ch]["theta_home"]) for ch in JOINTS)
    _joint_move(cur, tuple(SERVOS[ch]["theta_home"] for ch in JOINTS))
    move(SERVO_4, HOME_SERVO_4_DEG)
    move(GRIPPER, HOME_GRIPPER_DEG)


shelf_objects = None      # inventory from the one initial scan (None = no successful scan yet)


def run_pick(color=None, shape=None):
    """Pick every object from the initial scan that matches the given filters:
    color only, shape only, or both (None = no filter on that property).
    The drop location depends on each object's own color (DROP_BASE_DEG), so a shape-only
    pick sorts red and green objects to their own drop spots. No re-scan between picks:
    the servo 1 / servo 2 camera pose is only used by scan_from_clear_view()."""
    if shelf_objects is None:
        print("No shelf scan yet - press s to scan first.")
        return
    wanted = " ".join(w for w in (color, shape) if w) or "any"
    if color is None:
        wanted = f"any-color {shape}"
    elif shape is None:
        wanted = f"{color} (any shape)"
    targets = [o for o in shelf_objects
               if (color is None or o["color"] == color)
               and (shape is None or o["shape"] == shape)]   # already sorted by row
    if not targets:
        print(f"\nNo {wanted} objects in the scan.")
        return

    picked = 0
    for obj in targets:
        print(f"\nPicking {obj['color']} {obj['shape']} on the {obj['row']} row")
        try:
            pick_and_place(obj)
            picked += 1
            shelf_objects.remove(obj)                # it is off the shelf now
        except ValueError as e:
            print(f"  can't pick it: {e}")
        save_state()                                 # sequence for this object finished
    print(f"\nDone with {wanted}: {picked} of {len(targets)} picked.")

    # Park: arm at home, base kept clear of the shelf (never at BASE_START_DEG while idle)
    go_home()
    base_to(BASE_APPROACH_DEG)
    save_state()


def ask_choice(label, options):
    """Ask for one of the options. Returns it, or None if the answer is not valid."""
    answer = input(f"{label} ({' / '.join(options)}): ").strip().lower()
    if answer not in options:
        print(f"Only {' and '.join(options)} are supported for now.")
        return None
    return answer


def main():
    global shelf_objects
    setup_camera()                                  # fail here, before the arm moves, if the camera/calibration is bad
    start_vision()                                  # live camera window runs for the whole session
    state_valid = False                             # save on exit only once `current` matches the real arm
    try:
        saved = load_state()
        if saved is None:
            need_home = True
            print("No saved arm position. Hold the arm near home, then press Enter to start.")
        elif saved["released"]:
            need_home = True
            print(f"The arm was released (servos off) at the last stop ({saved['saved_at']}), so its "
                  "position is unknown.\nHold the arm near home, then press Enter to start.")
        else:
            current.update(saved["angles"])          # first moves start from the saved position
            state_valid = True
            need_home = not is_at_home(saved["angles"])
            where = "at home" if not need_home else "away from home"
            print(f"Saved arm position from {saved['saved_at']}: {where}.")
            print("  " + ", ".join(f"servo {ch} = {th:.1f}" for ch, th in sorted(saved["angles"].items())))
            print("Press Enter to start" + (" (the arm will move to home)." if need_home else "."))
        input()

        # The base is NOT swung at startup (swinging it knocked the shelf): it stays where it is
        # while the joints go home and the scan runs. It first turns in step 4 of a pick.
        if need_home:
            for ch in JOINTS:
                move(ch, SERVOS[ch]["theta_home"])
            move(SERVO_4, HOME_SERVO_4_DEG)         # home also includes servo 4 = 5 deg
            move(GRIPPER, HOME_GRIPPER_DEG)         # and the gripper (servo 5) = 15 deg
            state_valid = True
            save_state()
        else:
            # Already at home: hold the saved pulses (no motion) so every servo is powered.
            for ch, th in current.items():
                send(ch, theta_to_us(ch, th))
            print("Arm already at home - homing skipped.")
        try:                                     # the one scan: clear-view pose, then back to home
            shelf_objects = scan_from_clear_view()
            print_inventory(shelf_objects)
        except RuntimeError as e:
            print(f"Scan failed: {e}\nArm held in the clear-view pose; fix the view and press s to retry.")

        while True:
            t = input("\nPick by:  1 = shape only   2 = color only   3 = color and shape\n"
                      "          s = scan   q = quit (hold)   r = quit and release\n> ").strip().lower()
            if t == "q":
                break
            if t == "r":
                release()
                break
            if t == "s":
                try:
                    shelf_objects = scan_from_clear_view()      # manual re-scan, replaces the inventory
                    print_inventory(shelf_objects)
                except RuntimeError as e:
                    print(f"Scan failed: {e}")
                continue
            if t not in ("1", "2", "3"):
                print("Type 1, 2, 3, s, q or r.")
                continue

            color = shape = None
            if t in ("2", "3"):
                color = ask_choice("Color", PICK_COLORS)
                if color is None:
                    continue
            if t in ("1", "3"):
                shape = ask_choice("Shape", PICK_SHAPES)
                if shape is None:
                    continue
            try:
                run_pick(color, shape)
            except RuntimeError as e:               # the camera lost the marker mid-run
                print(f"\nStopped: {e}")
    except KeyboardInterrupt:
        print("\nStopped (servos holding position).")
    finally:
        # Saved on every exit: q, r (marked as released), Ctrl+C, or an error.
        # If the arm never moved and no saved position was loaded, `current` is only a guess, so skip it.
        if state_valid or pulses_sent:
            save_state()
            print(f"Arm position saved to {STATE_FILE}.")
        close_camera()


def view_only():
    """python3 shelf_picker.py view  -> camera window only, the arm is never moved."""
    setup_camera()
    start_vision(stop_on_q=True)
    print("Live view: press q in the window (or Ctrl+C) to stop.")
    try:
        while _vision_thread.is_alive() and not _vision_stop.is_set():
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        close_camera()


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "view":
        view_only()
    else:
        main()