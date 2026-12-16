"""
MOVES THE ARM. Records all cameras and the robot state during a slow motion around the current pose, with a live view.

Before running this, make sure that the arm has at least 30 cm of free space around it and that you can reach the
emergency stop. The gripper opens and closes when the robot controller starts.

Writes `trajectory.h5` and `recordings/MP4/<camera>.mp4`, the format of every other DROID trajectory.
"""
import argparse
import os
import signal
import sys
import time

from droid.camera_utils.camera_stream_server import LiveView
from droid.camera_utils.wrappers.multi_camera_wrapper import MultiCameraWrapper
from droid.controllers.slow_joint_motion import SlowJointMotion, load_joint_range
from droid.misc.parameters import robot_type
from droid.robot_env import RobotEnv
from droid.trajectory_utils.misc import collect_trajectory

REPOSITORY = os.path.join(os.path.dirname(os.path.realpath(__file__)), "../..")


class ShownSlowJointMotion(SlowJointMotion):
    """Also passes the images it receives on to the live view, since the trajectory has the cameras to itself."""

    def __init__(self, live_view, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._live_view = live_view

    def forward(self, observation, include_info=False):
        self._live_view.publish(observation["image"])
        self._live_view.show_message(f"Recording, keep clear of the arm: {100 * self._step // len(self._offsets)}% done")
        return super().forward(observation, include_info)


def record(live_view, camera_reader, output_folder, duration, countdown):
    """Returns what went wrong, or None if the motion completed."""
    live_view.show_message("Starting the robot controller. The gripper will open and close.")
    env = RobotEnv(action_space="joint_position", do_reset=False, camera_reader=camera_reader)
    num_steps = int(duration * env.control_hz)
    joint_range = load_joint_range(os.path.join(REPOSITORY, "config", robot_type, "franka_hardware.yaml"))
    motion = ShownSlowJointMotion(live_view, num_steps, joint_range, env.control_hz)

    for seconds in range(countdown, 0, -1):
        live_view.show_message(f"The arm starts moving in {seconds} s. Keep clear.")
        time.sleep(1)

    os.makedirs(output_folder)
    live_view.stop_polling()
    try:
        collect_trajectory(
            env,
            controller=motion,
            save_filepath=os.path.join(output_folder, "trajectory.h5"),
            recording_folderpath=os.path.join(output_folder, "recordings"),
            reset_robot=False,
        )
    finally:
        live_view.start_polling()
    return motion.problem


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--duration", type=float, default=40, help="seconds to record")
    parser.add_argument("--countdown", type=int, default=10, help="seconds of warning before the arm moves")
    parser.add_argument("--output", default=os.path.join(REPOSITORY, "data", "slow_motion"))
    parser.add_argument("--host", default="127.0.0.1", help="address of the live view (default: this computer only)")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # Release the cameras when Docker stops the container

    output_folder = os.path.abspath(os.path.join(args.output, time.strftime("%Y-%m-%d_%H-%M-%S")))
    camera_reader = MultiCameraWrapper()
    try:
        with LiveView(camera_reader, args.host, args.port) as live_view:
            problem = record(live_view, camera_reader, output_folder, args.duration, args.countdown)
            outcome = f"Stopped early: {problem}." if problem else "Finished."
            outcome += f" The arm is holding still. Saved to {output_folder}"
            print(outcome, flush=True)
            live_view.show_message(outcome)
            signal.pause()  # Keep the live view open until the user stops it
    except KeyboardInterrupt:
        pass
    finally:
        camera_reader.disable_cameras()
