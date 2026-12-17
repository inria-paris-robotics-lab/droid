# DROID on a Franka FR3v2

How to set up DROID with a Franka FR3v2 arm, a Franka Hand and three RealSense cameras.

**Tested with:** robot system image 5.9 or newer, libfranka 0.21.3, and a NUC10 (i7-10710U, 16 GB) with Ubuntu 22.04.

## 1. Robot

1. Connect the robot's control box to the NUC with an Ethernet cable, ideally to the NUC's built-in port.
2. In Franka Desk, set the robot's IP address to `172.16.0.2` and choose the Franka Hand as end effector.

## 2. Code

On the NUC:

```bash
git clone -b realsense-cameras https://github.com/inria-paris-robotics-lab/droid
cd droid
git update-index --skip-worktree droid/misc/parameters.py   # Git now ignores your private settings
```

Fill in `droid/misc/parameters.py`:

```python
nuc_ip = "172.16.0.5"          # Any free 172.16.0.x address
robot_ip = "172.16.0.2"
sudo_password = ""             # Leave empty: Docker does not need it
robot_type = "fr3v2"
robot_serial_number = "..."    # Saved with your recordings
gripper_type = "franka_hand"
```

If your robot has another IP address, also change it in `config/fr3v2/franka_hardware.yaml`.

## 3. Robot server

```bash
cd scripts/setup
sudo ./nuc_setup.sh
```

Answer `yes` to both questions and pick the network port of the robot. The script installs Docker and a realtime kernel (you need a free [Ubuntu Pro](https://ubuntu.com/pro) account), builds the robot server and starts it. Building takes 10 to 20 minutes.

Then **reboot** and check:

```bash
uname -r                  # Should contain "realtime"
docker ps                 # Should list nuc-setup_nuc-1
ss -ltn | grep 4242       # The robot server is listening
```

## 4. Cameras

Follow [REALSENSE.md](REALSENSE.md).

## 5. First motion

In Franka Desk, unlock the joints and activate FCI. Then record the [slow test motion](REALSENSE.md#record-a-slow-test-motion), which tests the arm, the hand and the cameras together.

## Good to know

- **`env.reset()` turns the wrist** to 0 rad, where the Franka Hand is 45° off. Check that the camera cable has enough slack, or change `reset_joints` in `droid/robot_env.py`.
- **Nothing stops the arm from hitting the table.** Keep the emergency stop within reach.
- **The Franka Hand cannot stop half-closed.** It closes until it holds something, with 20 N. Change this in `droid/franka/franka_hand.py`.
- **After changing code in `droid/franka`,** run `nuc_setup.sh` again and answer `no`, then `yes`, to rebuild the robot server.
