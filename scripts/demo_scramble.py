"""Offline targeted scramble demo. Run with python scripts/demo_scramble.py.

Uses true piece positions, a flat pile, and ideal sticking contact. No live cell interface.
"""
from __future__ import annotations

import numpy as np

import demo_pipeline_video as demo
import kitting_pipeline as kp
import ur_ik as ik


class SimScramble:
    """Reset hook for the oracle world only. A drag changes XY, never inventory."""

    def __init__(self, arm, remaining, log):
        if type(arm.cell) is not demo.RecCell:
            raise TypeError("scrambling is restricted to the virtual demo cell")
        self.arm, self.world = arm, arm.cell.world
        self.remaining, self.log = remaining, log
        self.moves = []

    def plan(self, scene, color):
        if not scene.reliable or self.world.held is not None:
            return None
        arm, st = self.arm, self.arm.st
        centre = np.asarray(scene.source_xy)
        pile = self.world.pile()
        # Simulation assumptions: axis-aligned crate, circular footprints, one flat layer.
        half = np.array([0.118, 0.168])
        radius = 0.020
        contact_z = st.source_floor_z + 0.018
        approach_z = contact_z + 0.035
        hover = (*centre, st.hover_z)
        seed = ik.solve(ik.tool_down_T(hover, st.yaw), arm.offset, arm.q(), arm.jmin, arm.jmax)
        if self.remaining.get(color, 0) <= 0 or scene.counts.get(color, 0) <= 0:
            return None
        for p in pile:
            if p.color != color:
                continue
            delta = centre - p.xy
            distance = np.linalg.norm(delta)
            if distance < 0.02 or np.any(np.abs(delta) + radius >= half):
                continue
            shift = delta * min(1.0, 0.05 / distance)
            end = p.xy + shift
            # Reject a blocked sweep, including overlap at either endpoint.
            def blocks(other):
                rel = other.xy - p.xy
                t = np.clip(rel @ shift / (shift @ shift), 0, 1)
                return np.linalg.norm(rel - t * shift) <= 2 * radius

            if any(blocks(other) for other in pile if other is not p):
                continue
            path = [(*centre, approach_z), (*p.xy, approach_z), (*p.xy, contact_z),
                    (*end, contact_z), (*end, approach_z), (*centre, approach_z), hover]
            q = seed
            try:
                for xyz in path:
                    segment = ik.plan_line(q, ik.tool_down_T(xyz, st.yaw), arm.offset, arm.jmin, arm.jmax)
                    arm.check_path(segment, "scramble")
                    q = segment[-1]
                # The ordinary picker must be able to approach the new location.
                ik.solve(ik.tool_down_T([*end, st.hover_z], st.yaw), arm.offset, q, arm.jmin, arm.jmax)
            except (ik.IKError, kp.SafetyError):
                continue
            return p, path
        return None

    def scramble(self, scene, color):
        plan = self.plan(scene, color)
        if plan is None:
            self.log.event("scramble_skipped", reason="no visible needed piece with a clear reachable drag")
            return False
        piece, path = plan
        self.arm.require_grip(False)
        self.arm.go(path[-1], "scramble hover")
        closed = self.arm.gripper_close()
        self.arm.require_grip(False)
        if not 0 <= closed["width"] <= 0.002:
            raise kp.SafetyError("scramble requires closed empty jaws")
        self.log.event("scramble_closed", color=color)
        for label, xyz in zip(("lower", "extend", "contact", "drag", "lift", "centre", "hover"), path):
            self.arm.line_to(xyz, what=f"scramble {label}")
            if label == "drag":
                start = piece.xy.copy()
                # Ideal top contact with closed jaws. The piece stays on the floor.
                piece.xy = np.array(xyz[:2])
                segment = self.arm.cell.rec.segments[-1]
                self.arm.cell.rec.drags.append((piece.id, segment.t0, segment.t1, start, piece.xy.copy()))
                self.moves.append((piece.id, start, piece.xy.copy()))
                self.log.event("scramble", color=piece.color, piece=piece.id,
                               start=start.tolist(), end=piece.xy.tolist())
        self.arm.gripper_open()
        return True  # KittingRun reobserves before choosing again.


def scenario(echo=True):
    st = demo.demo_stations()
    world, rec = demo.World(st, seed=3, defects=()), demo.Recorder()
    world.pieces = [demo.Piece(0, "beige", False, world.crate + [0.05, -0.04], 0),
                    demo.Piece(1, "blue", False, world.crate + [-0.05, 0.07], 0)]
    cell = demo.RecCell(demo.HOME, crate_xy=world.crate, rec=rec, world=world)
    arm = kp.Arm(cell, st, kp.SafetyLimits())
    log = kp.EventLog(None, clock=rec.clock, echo=echo)
    run = kp.KittingRun(arm, demo.OraclePicker(arm, world, rec), demo.OracleInspector(world, []),
                        {"beige": 1}, log=log, clock=rec.clock, scenes=demo.OracleScenes(world, rec))
    run.scrambler = SimScramble(arm, run.remaining, log)
    return run, world


if __name__ == "__main__":
    run, world = scenario()
    result = run.run()
    print(result)
    raise SystemExit(0 if result.success and run.scrambler.moves else 1)
