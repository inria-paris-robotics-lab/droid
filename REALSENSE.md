# DROID with RealSense cameras

Use Intel RealSense cameras instead of ZEDs: one on the hand and two around the robot. Tested with three D435s on a NUC10 that also controls the robot.

## Setup

You need Docker on the computer the cameras are plugged into.

1. **Build and start the live view:**
   ```bash
   docker compose -f .docker/realsense/docker-compose.yaml up -d --build
   ```
2. **Open it** at <http://localhost:8080>. From another computer, first run `ssh -N -L 8080:localhost:8080 <user>@<nuc>`.
3. **Say which camera is which** in `droid/misc/parameters.py`, with the serial numbers shown in the live view. Use those, not the ones from `lsusb`, which are different.
   ```python
   hand_camera_id = "..."
   varied_camera_1_id = "..."
   varied_camera_2_id = "..."
   ```
4. **Restart the live view** to see the names, and check the cameras (only one program can use them at a time):
   ```bash
   docker compose -f .docker/realsense/docker-compose.yaml stop
   docker compose -f .docker/realsense/docker-compose.yaml run --rm cameras -m pytest -m hardware
   docker compose -f .docker/realsense/docker-compose.yaml up -d
   ```

To use the cameras outside Docker, run `pip install -e ".[realsense]"`. DROID then finds them by itself.

## Record a slow test motion

> **This moves the arm.** Keep 30 cm around it clear and the emergency stop within reach. The gripper opens and closes first.

Set `nuc_ip` and `robot_type` in `parameters.py`, start the robot server (for a FR3v2, see [FR3V2.md](FR3V2.md)), and unfold the arm first if it is parked: below -2.75 rad, the robot driver pushes joint 4 back by itself. Then run:

```bash
docker compose -f .docker/realsense/docker-compose.yaml stop
docker compose -f .docker/realsense/docker-compose.yaml run --rm --service-ports cameras \
    scripts/tests/record_slow_motion.py --host 0.0.0.0
```

The live view shows a countdown and stays on during the motion. The arm returns to where it started, and stops early if anything unexpected happens. Each recording is a normal DROID trajectory:

```
data/slow_motion/<date>/
├── trajectory.h5                  robot state, actions and timestamps
└── recordings/MP4/<serial>.mp4    one frame per robot step
```

## Good to know

| What | Why |
|---|---|
| Images are 424x240 at 15 fps | Larger video made robot commands arrive late on the NUC, which stops the robot. Change `STANDARD_MODE` in `realsense_camera.py` |
| The cameras only use some CPU cores | Same reason. Set `CAMERA_CPUS` if your computer is not a NUC10, for example `CAMERA_CPUS=0-3` |
| Nothing else heavy should run on the NUC | Same reason again |
| One image per camera, named `<serial>` | ZEDs give two, named `<serial>_left` and `<serial>_right` |

**If the robot stops** with `communication_constraints_violation`, its commands arrived late. Stop other programs on the NUC. If that is not enough, try connecting the robot to the NUC's built-in network port instead of a USB adapter (we have not tested this yet).

**If starting the robot times out** and a controller was already running, the robot server has restarted itself. Try again.

**Not supported:** depth images, and everything that needs stereo images or SVO files, such as `scripts/evaluation/evaluate_policy.py` and `scripts/postprocess.py`.

**Policies that use one image per camera**, such as π0.5-DROID from [openpi](https://github.com/Physical-Intelligence/openpi), do not need stereo. Their script has to look for images named `<serial>` instead of `<serial>_left`. We have not tested this yet.

## Code

| File | Purpose |
|---|---|
| `droid/camera_utils/camera_readers/realsense_camera.py` | Reads a camera, with the same interface as the ZED one |
| `droid/camera_utils/recording_writers/mp4_writer.py` | Writes the videos in the background |
| `droid/camera_utils/camera_stream_server.py` | Live view |
| `droid/controllers/slow_joint_motion.py` | The slow test motion and its safety checks |

Run the tests, which need no cameras or robot, with:

```bash
docker compose -f .docker/realsense/docker-compose.yaml run --rm cameras -m pytest
```
