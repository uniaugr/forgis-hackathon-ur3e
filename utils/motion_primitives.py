"""Named, taught poses for a six-axis UR3 cell."""

from collections.abc import Mapping, Sequence
from math import cos, dist, hypot, isfinite, radians

from cell_api import Cell


HOME_JOINTS = (
    -1.4977582136737269,
    -1.6436947027789515,
    -1.190376106892721,
    -1.8033879438983362,
    1.577185034751892,
    -0.07400256792177373,
)

# Base-frame TCP [x, y, z, qx, qy, qz, qw], with the gripper pointing straight down.
GRASP_HOME_POSE = (
    0.3615,
    -0.2614,
    0.1649,
    -0.5982224547012637,
    0.8013300784890047,
    0.0,
    0.0,
)


def at_grasp_home(pose: Sequence[float]) -> bool:
    """Check the TCP against Grasp Home within 2 mm and 1 degree."""
    if len(pose) != 7 or not all(isfinite(value) for value in pose):
        return False
    orientation = pose[3:]
    target_orientation = GRASP_HOME_POSE[3:]
    magnitude = hypot(*orientation) * hypot(*target_orientation)
    dot = abs(sum(actual * target for actual, target in zip(orientation, target_orientation)))
    return (
        dist(pose[:3], GRASP_HOME_POSE[:3]) <= 0.002
        and magnitude > 0
        and dot >= magnitude * cos(radians(1) / 2)
    )


class MotionPrimitives:
    """Move to fixed joint targets using the cell gateway's move_j command.

    Uses the taught ``HOME_JOINTS`` by default. Supply additional named poses
    or an explicit ``home`` override as needed. Each pose is six
    joint angles in radians, in the order returned by ``cell.state()["position"]``.
    Construction stores the poses locally. Calling ``home`` or ``move_to``
    sends a motion command and waits for the gateway's reply.
    """

    def __init__(self, cell: Cell, poses: Mapping[str, Sequence[float]] | None = None) -> None:
        self._cell = cell
        self._poses: dict[str, tuple[float, ...]] = {"home": HOME_JOINTS}
        for name, joints in (poses or {}).items():
            target = tuple(float(angle) for angle in joints)
            if len(target) != 6 or not all(isfinite(angle) for angle in target):
                raise ValueError(f"Pose {name!r} must contain six finite joint angles in radians.")
            self._poses[name] = target

    def home(self, *, speed: float = 0.0, acceleration: float = 0.0) -> str:
        """Move to the taught home pose."""
        return self.move_to("home", speed=speed, acceleration=acceleration)

    def grasp_home(self, *, speed: float = 0.05) -> str:
        """Move the tool in a straight line to the taught Grasp Home TCP pose."""
        return self._cell.move_l(GRASP_HOME_POSE, speed=speed)

    def move_to(self, name: str, *, speed: float = 0.0, acceleration: float = 0.0) -> str:
        """Move to a named pose, using the cell's defaults for zero speed or acceleration."""
        try:
            target = self._poses[name]
        except KeyError:
            available = ", ".join(sorted(self._poses))
            raise ValueError(f"Unknown pose {name!r}. Available poses: {available}.") from None

        return self._cell.move_j(target, speed=speed, acceleration=acceleration)


GRASP_CLEAR_JOINTS = (
    -0.38229591051210576, -1.6758068243609827, -1.439965550099508,
    -1.5571296850787562, -4.677678887044088, -1.1421049276935022,
)
GRASP_CLEAR_POSE = (
    0.2731140978970241, -0.21759233250793747, 0.14448553329281288,
    -0.9200635040651518, 0.39075405227719145, -0.01899712908656776, 0.020821340081190347,
)
