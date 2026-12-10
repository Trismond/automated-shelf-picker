# Automated Shelf Picker

A camera-guided 6-DOF robot arm that finds colored objects on a shelf, picks the one you ask for, and drops it in the bin for its color. Built for EEE 187 Robotics Lab, California State University, Sacramento, Fall 2026, by Michail Yarovoy and Tris Giang.

| Shelf detection output | 3D-printed shelves and objects |
|:--:|:--:|
| ![Detection](images/02-shelf-detection-output.jpg) | ![Shelves and objects](images/03-3d-printed-shelves-and-objects.jpg) |

## What it does

1. A USB camera on a Raspberry Pi 4 looks at a 3-row shelf. An ArUco tag on the shelf gives a known reference, so camera pixels map to shelf positions in mm.
2. OpenCV finds red and green circles and squares by color and shape, and reports each object's row and position.
3. At a terminal menu you choose to pick by shape, by color, or both.
4. The arm's inverse kinematics turns the object's position into joint angles. The Pi sends them over I2C to a PCA9685 PWM driver, which drives six servos.
5. The arm grips the object and places it in the bin for its color.

Vision details:
- Camera calibration, then `solvePnP` on the ArUco tag.
- Color masks in HSV space.
- Shape classification from polygon approximation and circularity.
- Detections merged over several frames.

## Running it

All of the control code lives in [`src/shelf_picker.py`](src/shelf_picker.py), which runs on the Raspberry Pi 4.

```bash
pip install adafruit-circuitpython-pca9685 opencv-contrib-python numpy
python3 src/shelf_picker.py          # full program
python3 src/shelf_picker.py view     # camera window only; the arm does not move
```

Hold the arm near its home pose before the first command. At the prompt you can enter:
- `1` to pick by shape only
- `2` to pick by color only
- `3` to pick by color and shape
- `s` to rescan the shelf
- `q` to quit with the servos holding position
- `r` to quit and release the servos

The program needs a `camera_calibration_data.npz` file from your own camera calibration. It is not included because it only fits our camera.

How the code is organized:
- **Servo control:** per-servo center pulse, direction and pulse limits. Every command is clamped to the measured safe range, and moves are smooth stepped motions.
- **Kinematics:** a planar 3-link model (79, 76 and 147 mm links) with analytic two-link IK. When several solutions exist it picks the one with the most margin from the servo limits. The whole straight-line tip path is checked before anything moves.
- **Vision:** a background thread streams the camera the whole time. A scan merges 5 frames, so one bad frame cannot add or remove an object. Each object pixel becomes a ray from the camera that is intersected with the shelf plane, using the ArUco pose from `solvePnP`.
- **Saved state:** the last arm position is written to `arm_state.json`, so homing can be skipped after a clean stop.

## Results

Every pick attempt in our final testing succeeded (100%). The arm picked the requested colored object from the shelf and placed it in the matching bin, with reliable object detection and a repeatable sequence.

**Known limits**
- The link layout of the arm kit gives poor vertical range at a fixed horizontal distance, so the arm works on a shelf at a fixed distance from the base. The shelf is a narrow column and the arm reaches its center line.
- Only red and green circles and squares are picked. Triangles are detected but not picked.
- The suction-cup grabber from the original proposal was **not completed**. The pump and mounting worked and the kinematics were in place, but the cup would not seal. The cup rubber was too rigid, and the 3D-printed surfaces were too uneven. A softer cup, or smooth objects such as glass, would be the fix.
- The kit shipped with no documentation, so link lengths and servo offsets were measured by hand. The accumulated error was corrected with software offsets.

Ideas for next time: a semicircular shelf, more precise kinematics calibration, and the suction cup for irregular objects.

## Hardware

| Part | Notes |
|:--|:--|
| Arm | 6-DOF aluminum arm kit with TIANKONGRC TD-8120MG 20 kg digital servos (imported, no documentation) |
| Controller | Raspberry Pi 4 |
| Servo driver | PCA9685, I2C, 50 Hz PWM on channels 0 to 5 |
| Camera | Inno Maker U20CAM-1080P (USB) |
| Servo power | Mean Well LRS-200-5 (5 V, 40 A), 10 A inline fuses, 2200 µF capacitors, Wago connectors, 14 AWG wire |

The high-current servo supply is kept separate from the Pi's logic. Every ground (supply, PCA9685, Pi) is tied together so the PWM signals share a reference. The wiring diagram below shows two fused servo branches with a third reserved for a pump and valve, which was removed.

![Wiring diagram](images/01-power-and-control-wiring-diagram.jpg)

**Cost:** $328.86 including the Raspberry Pi 4 ($100, already owned), so $228.86 of new parts. The arm kit was $133.70, the camera $20, and the Mean Well supply $30.

## Calibration

Servos were calibrated by testing each one's minimum, center and maximum pulse width. Joint angles and link lengths were measured by hand with a level and a ruler, then corrected with software offsets.

> **If you build this arm:** the pulse limits, center pulses and home pose in `SERVOS` (in `shelf_picker.py`) are specific to **our** arm. They come from its physical joint travel, and each servo responds to pulses a little differently. Do not reuse them as-is. Test and calibrate every servo on your own arm first, starting from small moves near the center pulse, then update the values.

| | | |
|:--:|:--:|:--:|
| ![Level check A](images/04-joint-angle-check-with-level-a.jpg) | ![Level check B](images/05-joint-angle-check-with-level-b.jpg) | ![Arm pose](images/06-arm-pose-with-level.jpg) |

![Measuring link length](images/07-link-length-measurement.jpg)

## Who did what

- **Tris Giang:** assembled the arm from the shipped parts, researched the power requirements for six servos, installed and wired the electronics, calibrated each servo, and developed and tested the Python servo control through the Pi and PCA9685. Kinematics application, testing and coding were a joint effort.
- **Michail Yarovoy:** vision design and implementation, camera calibration, the shelf coordinate system, 3D designs of the shelf and objects, and kinematics research.

## Repository layout

```
src/      shelf_picker.py (vision, kinematics, pick-and-place)
docs/     project presentation
images/   wiring diagram, vision output, build and calibration photos
```
