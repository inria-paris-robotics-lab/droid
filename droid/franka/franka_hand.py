class FrankaHand:
    """Opens and closes the Franka Hand so that it holds on to objects. Wraps the GripperInterface of Polymetis.

    The Robotiq gripper holds whatever stops its fingers. The Franka Hand only does so after a separate grasp command:
    when moved to a width, it ignores the force. It also finishes each command before it looks at the next one, so
    repeating them at every control step would delay it.

    Closing is therefore always a grasp, until the fingers meet an object or each other. They cannot stop halfway.
    """

    speed = 0.05  # m/s
    grasp_force = 20  # N. The hand can hold up to 70 N continuously

    # Policies and teleoperation rarely ask for exactly the current width, and that should not move the hand
    deadband = 0.01  # m, around the current width
    end_tolerance = 0.002  # m, within which a target counts as fully open or fully closed

    def __init__(self, gripper, max_width):
        self._gripper = gripper
        self._max_width = max_width
        self._last_target = None

    def move_to(self, width, blocking=False):
        current_width = self._gripper.get_state().width
        if width <= self.end_tolerance or width < current_width - self.deadband:
            target = 0.0
        elif width >= self._max_width - self.end_tolerance:
            target = self._max_width
        elif width > current_width + self.deadband:
            target = width
        else:
            return  # Already there, or holding an object

        if target == self._last_target and not blocking:
            return
        self._last_target = target

        if target == 0:
            self._gripper.grasp(speed=self.speed, force=self.grasp_force, blocking=blocking)
        else:
            self._gripper.goto(width=target, speed=self.speed, force=self.grasp_force, blocking=blocking)
