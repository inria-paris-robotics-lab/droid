from types import SimpleNamespace

import pytest

from droid.franka.franka_hand import FrankaHand

MAX_WIDTH = 0.08


class SimulatedHand:
    """Behaves like the hand and its Polymetis driver: only a grasp holds, and commands wait until the hand stops."""

    step = 0.05 / 15  # m that the fingers move between two commands at 15 Hz

    def __init__(self, width=MAX_WIDTH, object_width=0.0):
        self.width, self.object_width = width, object_width
        self.holding = False
        self.commands = []
        self._waiting = self._running = None

    def get_state(self):
        return SimpleNamespace(width=self.width)

    def goto(self, width, speed, force, blocking=True):
        self._receive(("goto", width), blocking)

    def grasp(self, speed, force, grasp_width=0.0, blocking=True):
        assert force >= 10, "too weak to hold anything"
        self._receive(("grasp", grasp_width), blocking)

    def _receive(self, command, blocking):
        self.commands.append(command)
        self._waiting = command
        while blocking and (self._waiting or self._running):
            self.advance()

    def advance(self):
        if self._running is None and self._waiting:
            self._running, self._waiting = self._waiting, None
            self.holding = False
        if self._running:
            kind, target = self._running
            target = max(target, self.object_width)
            self.width += max(-self.step, min(self.step, target - self.width))
            if abs(self.width - target) < 1e-9:
                self.holding = kind == "grasp" and self.object_width > 0
                self._running = None


def run(hand, gripper, closed, steps=60):
    """Sends the same DROID gripper position (0 is open, 1 is closed) at every control step."""
    for _ in range(steps):
        hand.move_to(MAX_WIDTH * (1 - closed))
        gripper.advance()


@pytest.fixture
def gripper():
    return SimulatedHand(object_width=0.04)


@pytest.fixture
def hand(gripper):
    return FrankaHand(gripper, MAX_WIDTH)


def test_closing_holds_the_object_with_a_single_command(hand, gripper):
    run(hand, gripper, closed=1)
    assert gripper.holding
    assert gripper.commands == [("grasp", 0)]


def test_opening_releases_the_object(hand, gripper):
    run(hand, gripper, closed=1)
    run(hand, gripper, closed=0)
    assert not gripper.holding
    assert gripper.width == pytest.approx(MAX_WIDTH)
    assert [kind for kind, _ in gripper.commands] == ["grasp", "goto"]


def test_asking_for_the_current_width_keeps_holding(hand, gripper):
    """Teleoperation does this whenever the operator does not touch the trigger."""
    run(hand, gripper, closed=1)
    for noise in [0, 0.005, -0.005] * 10:
        hand.move_to(gripper.width + noise)
        gripper.advance()
    assert gripper.holding


def test_small_changes_do_not_close_an_open_hand(hand, gripper):
    for closed in [0.0, 0.03, 0.08, 0.05, 0.01] * 5:
        run(hand, gripper, closed, steps=1)
    assert gripper.width == pytest.approx(MAX_WIDTH)
    assert gripper.commands == [("goto", MAX_WIDTH)]


def test_closing_in_small_steps_holds_the_object(hand, gripper):
    """Teleoperation asks for a width a bit smaller than the current one."""
    for _ in range(60):
        hand.move_to(gripper.width - 0.02)
        gripper.advance()
    assert gripper.holding


def test_opening_right_after_closing_still_opens(hand, gripper):
    hand.move_to(0)
    gripper.advance()
    hand.move_to(MAX_WIDTH, blocking=True)
    assert gripper.width == pytest.approx(MAX_WIDTH)


def test_blocking_waits_for_a_movement_that_already_started(gripper):
    gripper.width = gripper.object_width
    hand = FrankaHand(gripper, MAX_WIDTH)
    hand.move_to(MAX_WIDTH)
    hand.move_to(MAX_WIDTH, blocking=True)
    assert gripper.width == pytest.approx(MAX_WIDTH)


def test_hand_can_open_partway(gripper):
    gripper.width = gripper.object_width
    run(FrankaHand(gripper, MAX_WIDTH), gripper, closed=0.25)
    assert gripper.width == pytest.approx(0.06)


def test_moving_without_grasping_would_drop_the_object(gripper):
    """Guards the simulation itself: this is what DROID did with the Franka Hand before."""
    gripper.goto(width=0, speed=0.05, force=0.1)
    assert gripper.width == pytest.approx(gripper.object_width)
    assert not gripper.holding
