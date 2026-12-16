import itertools
import os

import mujoco
import numpy as np
import pytest

from droid.controllers.slow_joint_motion import SlowJointMotion, load_joint_range

REPOSITORY = os.path.join(os.path.dirname(__file__), "..")
CONFIG = os.path.join(REPOSITORY, "config", "fr3", "franka_hardware.yaml")
MODEL = os.path.join(REPOSITORY, "droid", "robot_ik", "franka", "fr3.xml")

NUM_STEPS = 600  # 40 s
START = np.array([0, -np.pi / 5, 0, -4 * np.pi / 5, 0, 3 * np.pi / 5, -2.365])
FOLDED = np.array([0, -1.088, 0, -2.953, 0, 1.822, -2.365])  # Where Franka's software parks the arm


def make_motion(num_steps=NUM_STEPS):
    return SlowJointMotion(num_steps, load_joint_range(CONFIG))


clock = itertools.count()


def observe(joints, velocities=None, gripper=0.3, time=None):
    velocities = np.zeros(7) if velocities is None else velocities
    time = next(clock) if time is None else time
    return {
        "robot_state": {"joint_positions": joints, "joint_velocities": velocities, "gripper_position": gripper},
        "timestamp": {"robot_state": {"robot_timestamp_seconds": 1000, "robot_timestamp_nanos": time}},
    }


def run_perfect_arm(motion, start, steps):
    """Runs the motion on an arm that is always exactly where it was told to be."""
    joints, actions = start, []
    for _ in range(steps):
        actions.append(motion.forward(observe(joints)))
        joints = actions[-1][:7]
    return np.array(actions)


def test_starts_and_ends_at_the_current_pose():
    actions = run_perfect_arm(make_motion(), START, NUM_STEPS)
    np.testing.assert_allclose(actions[0][:7], START, atol=1e-9)
    np.testing.assert_allclose(actions[-1][:7], START, atol=1e-9)
    assert np.abs(actions[:, 0] - START[0]).max() > 0.2, "the arm should visibly move"


def test_moves_slowly_and_without_jolts():
    path = make_motion().plan(START)
    speeds = np.diff(path, axis=0) * 15
    assert np.abs(speeds).max() <= SlowJointMotion.max_command_speed
    assert np.abs(speeds[0]).max() < 0.005 and np.abs(speeds[-1]).max() < 0.005
    assert np.abs(np.diff(speeds, axis=0) * 15).max() < 0.5, "accelerations should be far below the robot's 10 rad/s^2"


def test_gripper_and_wrist_stay_still():
    actions = run_perfect_arm(make_motion(), START, NUM_STEPS)
    assert np.all(actions[:, 7] == 0.3)
    assert np.all(actions[:, 6] == START[6])


def test_hand_never_goes_lower_stays_level_and_moves_little():
    model = mujoco.MjModel.from_xml_path(MODEL)
    data = mujoco.MjData(model)
    hand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "panda_hand")
    tips, tilts = [], []
    for joints in make_motion().plan(START):
        data.qpos[:7] = joints
        mujoco.mj_forward(model, data)
        axis = data.xmat[hand].reshape(3, 3)[:, 2]
        tips.append(data.xpos[hand] + 0.1034 * axis)
        tilts.append(np.degrees(np.arccos(min(1, -axis[2]))))
    tips = np.array(tips)
    assert tips[:, 2].min() > tips[0, 2] - 0.001
    assert max(tilts) < 1
    assert np.linalg.norm(tips - tips[0], axis=1).max() < 0.25
    assert np.linalg.norm(np.diff(tips, axis=0), axis=1).max() * 15 < 0.10, "the hand should stay under 10 cm/s"


def test_refuses_to_go_too_fast():
    with pytest.raises(ValueError, match="use more steps"):
        make_motion(num_steps=150)


def test_reports_success_once_the_whole_motion_is_done():
    motion = make_motion()
    run_perfect_arm(motion, START, NUM_STEPS - 1)
    assert motion.get_info() == {"success": False, "failure": False, "movement_enabled": True}
    motion.forward(observe(START))
    assert motion.get_info() == {"success": True, "failure": False, "movement_enabled": True}


def test_extra_steps_hold_the_final_pose():
    actions = run_perfect_arm(make_motion(), START, NUM_STEPS + 20)
    assert np.all(actions[NUM_STEPS:] == actions[NUM_STEPS - 1])


def test_does_not_move_when_next_to_a_joint_limit():
    motion = make_motion()
    actions = run_perfect_arm(motion, FOLDED, 50)
    assert np.all(actions[:, :7] == FOLDED)
    assert motion.get_info()["failure"] and "[4]" in motion.problem


def test_relaxes_and_fails_when_the_arm_is_blocked():
    """An obstacle holds the arm in place while the target keeps moving away."""
    motion = make_motion()
    actions = np.array([motion.forward(observe(START)) for _ in range(NUM_STEPS)])
    assert motion.get_info() == {"success": False, "failure": True, "movement_enabled": True}
    assert "away from where it should be" in motion.problem
    assert np.abs(actions[:, :7] - START).max() < SlowJointMotion.max_tracking_error + 0.02
    np.testing.assert_array_equal(actions[-1][:7], START)


def test_stays_put_after_the_arm_moves_unexpectedly_fast():
    motion = make_motion()
    motion.forward(observe(START))
    pushed = START + 0.1
    motion.forward(observe(pushed, velocities=np.array([0, 0, 0, -0.8, 0, 0, 0])))
    assert "Joint 4 moves at 0.80 rad/s" in motion.problem
    np.testing.assert_array_equal(motion.forward(observe(START))[:7], pushed)


def test_holds_still_while_the_controller_loads():
    actions = run_perfect_arm(make_motion(), START, NUM_STEPS)
    assert np.all(actions[: 5 * 15, :7] == START)
    assert np.any(actions[6 * 15, :7] != START)


def test_stops_when_the_robot_state_freezes():
    """As in a dropout of the real robot: the last state is repeated for a second, while targets would move on."""
    motion = make_motion()
    actions = run_perfect_arm(motion, START, 200)
    frozen = observe(actions[-1][:7], time=-1)
    motion.forward(frozen)
    assert motion.problem is None
    held = motion.forward(frozen)
    assert "interrupted" in motion.problem and motion.get_info()["failure"]
    np.testing.assert_array_equal(held[:7], actions[-1][:7])


def test_can_be_used_again_after_a_failure():
    motion = make_motion()
    motion.forward(observe(FOLDED))
    motion.reset_state()
    motion.forward(observe(START))
    assert motion.problem is None
