"""Named, taught joint positions for a six-axis UR3 cell."""

from collections.abc import Mapping, Sequence
from math import isfinite

from cell_api import Cell


HOME_JOINTS = (
    -1.4977582136737269,
    -1.6436947027789515,
    -1.190376106892721,
    -1.8033879438983362,
    1.577185034751892,
    -0.07400256792177373,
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

    def move_to(self, name: str, *, speed: float = 0.0, acceleration: float = 0.0) -> str:
        """Move to a named pose, using the cell's defaults for zero speed or acceleration."""
        try:
            target = self._poses[name]
        except KeyError:
            available = ", ".join(sorted(self._poses))
            raise ValueError(f"Unknown pose {name!r}. Available poses: {available}.") from None

        return self._cell.move_j(target, speed=speed, acceleration=acceleration)
