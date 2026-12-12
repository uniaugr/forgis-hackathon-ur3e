"""NVIDIA Isaac-GR00T (N1.6 / N1.7) modality config for our UR3 + Damiao gripper cell.

Passed to Isaac-GR00T's fine-tuning entrypoint on Brev via:
    --embodiment-tag NEW_EMBODIMENT \
    --modality-config-path config/gr00t_ur3_modality.py

Keys here match `meta/modality.json` emitted by `scripts/lerobot_export.py`:
  - video:    overhead (cam2), wrist (cam1)
  - state:    arm [0:6] (rad), gripper [6:7] (0 open .. 1 closed)
  - action:   arm [0:6] (RELATIVE joint delta), gripper [6:7] (ABSOLUTE 0..1)
  - language: annotation.human.task_description -> task_index
"""

import os

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)

# Override with GROOT_ACTION_HORIZON=32 if you want longer (~2s at 15 Hz) action chunks
ACTION_HORIZON = int(os.environ.get("GROOT_ACTION_HORIZON", "16"))

ur3_damiao_config = {
    "video": ModalityConfig(
        delta_indices=[0],
        modality_keys=["overhead", "wrist"],
    ),
    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=["arm", "gripper"],
    ),
    "action": ModalityConfig(
        delta_indices=list(range(0, ACTION_HORIZON)),
        modality_keys=["arm", "gripper"],
        action_configs=[
            # 6 UR3 arm joints in radians: predict relative deltas from current state
            ActionConfig(
                rep=ActionRepresentation.RELATIVE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            # Damiao gripper in [0.0 open .. 1.0 closed]: predict absolute target
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
        ],
    ),
    "language": ModalityConfig(
        delta_indices=[0],
        modality_keys=["annotation.human.task_description"],
    ),
}

register_modality_config(ur3_damiao_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
