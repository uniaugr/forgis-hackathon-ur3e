from cell_api import Cell
import os

cell = Cell("192.168.252.40", os.environ["CELL_TOKEN"])   # the cell's address, your team's token

print("before:", cell.gripper_state())   # width (m), busy, grip_detected, ...
print(cell.gripper_close())              # closes on a part, or fully; returns once stopped
print("after: ", cell.gripper_state())
print(cell.gripper_open())               # opens fully; returns once stopped

caps = cell.capabilities()          # what this robot is and can do: doesn't change
print("robot:   ", caps["robot"])
print("joints:  ", caps["joint_names"])
print("commands:", caps["commands"])

state = cell.state()                # where the robot is now: a fresh sample at each call
print("mode:    ", state["mode"])
print("position:", state["position"])        # one angle per joint, in radians
print("tool at: ", state["tcp_pose"][:3])    # x, y, z of the tool, in metres