import numpy as np
import yaml


def load_joint_range(hardware_config_path):
    """Returns the lowest and highest joint positions at which the robot driver does not intervene.

    Within `margins.joint_pos` of its limits, the driver pushes the joints back by itself, so stay out of that region.
    """
    with open(hardware_config_path) as file:
        driver = yaml.safe_load(file)["robot_client"]["executable_cfg"]
    margin = driver["safety_controller"]["margins"]["joint_pos"]
    return np.array(driver["limits"]["joint_pos_lower"]) + margin, np.array(driver["limits"]["joint_pos_upper"]) - margin


class SlowJointMotion:
    """Controller that moves the arm gently around the pose it starts in, and brings it back there.

    The hand swings sideways while rising and coming down again. It stays level, and never goes below where it started,
    because nothing in the robot driver prevents it from hitting the table. The wrist does not turn, because the cable
    of the hand camera could get caught. The gripper does not move.

    Use with the "joint_position" action space. Motion advances by one step per call rather than with the clock, so a
    slow control loop makes the arm slower instead of making it jump.

    The arm holds still at first, because starting to record and loading the joint controller keep the computer busy,
    which can interrupt its connection to the robot.

    If the arm does not move as expected, the trajectory ends as a failure, `problem` says why, and the arm is told to
    stay where it is, so that it does not keep pushing against whatever is in its way.
    """

    swing = np.array([0.25, 0, 0, 0, 0, 0, 0])  # rad, to each side
    swing_cycles = 2
    rise = np.array([0, 0.10, 0, 0.30, 0, -0.20, 0])  # rad. The hand stays level when joint 6 = joint 2 - joint 4
    rise_cycles = 3
    hold_seconds = 5
    ramp_seconds = 4  # Time to reach the full amplitude, and to fade out at the end

    max_command_speed = 0.15  # rad/s. The limits of the robot are above 2 rad/s
    max_measured_speed = 0.5  # rad/s
    max_tracking_error = 0.15  # rad. Larger than the sag of the compliant controller, so means the arm is obstructed

    def __init__(self, num_steps, joint_range, control_hz=15):
        self._joint_range = joint_range
        num_hold_steps = int(self.hold_seconds * control_hz)
        motion = self._plan_offsets(num_steps - num_hold_steps, control_hz)
        self._offsets = np.concatenate([np.zeros((num_hold_steps, 7)), motion])
        self.reset_state()

        fastest = np.abs(np.diff(self._offsets, axis=0)).max() * control_hz
        if fastest > self.max_command_speed:
            raise ValueError(f"Joints would move at {fastest:.2f} rad/s, over {self.max_command_speed}: use more steps")

    def _plan_offsets(self, num_steps, control_hz):
        progress = np.linspace(0, 1, num_steps)
        seconds = progress * num_steps / control_hz
        ramp = np.clip(np.minimum(seconds, seconds[::-1]) / self.ramp_seconds, 0, 1)
        ramp = ramp**2 * (3 - 2 * ramp)  # Start and stop without a jolt
        swing = np.sin(2 * np.pi * self.swing_cycles * progress)
        rise = (1 - np.cos(2 * np.pi * self.rise_cycles * progress)) / 2
        return np.outer(ramp * swing, self.swing) + np.outer(ramp * rise, self.rise)

    def plan(self, start):
        """Returns every joint position the arm will be sent to when starting from `start`."""
        return start + self._offsets

    ### Controller Interface ###
    def reset_state(self):
        self.problem = None
        self._step = 0
        self._start = None
        self._target = None
        self._gripper_position = None
        self._state_time = None
        self._stopped = False

    def get_info(self):
        finished = self._step >= len(self._offsets)
        failed = self.problem is not None
        return {"success": finished and not failed, "failure": failed, "movement_enabled": True}

    def forward(self, observation, include_info=False):
        state = observation["robot_state"]
        joints = np.array(state["joint_positions"])
        if self._start is None:
            self._start, self._target = joints, joints
            self._gripper_position = state["gripper_position"]
            self.problem = self._find_range_problem(joints)
        if self.problem is None:
            self.problem = self._find_connection_problem(observation["timestamp"]["robot_state"])
        if self.problem is None:
            self.problem = self._find_motion_problem(joints, np.array(state["joint_velocities"]))

        if self.problem is None:
            self._target = self._start + self._offsets[min(self._step, len(self._offsets) - 1)]
            self._step += 1
        elif not self._stopped:
            self._target = joints
            self._stopped = True

        action = np.append(self._target, self._gripper_position)
        return (action, {}) if include_info else action

    ### Safety Checks ###
    def _find_range_problem(self, start):
        low, high = self._joint_range
        path = self.plan(start)
        outside = np.flatnonzero(((path < low) | (path > high)).any(axis=0))
        if len(outside):
            return f"Joints {(outside + 1).tolist()} would get too close to their limits from this pose"

    def _find_connection_problem(self, timestamps):
        """After an interruption the driver recovers by itself, but has forgotten the controller that follows targets."""
        previous = self._state_time
        self._state_time = (timestamps["robot_timestamp_seconds"], timestamps["robot_timestamp_nanos"])
        if self._state_time == previous:
            return "The connection between the robot and its computer was interrupted"

    def _find_motion_problem(self, joints, velocities):
        errors, speeds = np.abs(joints - self._target), np.abs(velocities)
        if errors.max() > self.max_tracking_error:
            return f"Joint {errors.argmax() + 1} is {errors.max():.2f} rad away from where it should be"
        if speeds.max() > self.max_measured_speed:
            return f"Joint {speeds.argmax() + 1} moves at {speeds.max():.2f} rad/s, faster than commanded"
