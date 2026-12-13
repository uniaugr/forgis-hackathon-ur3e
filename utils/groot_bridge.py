"""Remote half of inference_episode.py. Runs inside the deployed Isaac-GR00T environment."""
import base64
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from gr00t.policy.server_client import PolicyClient


def main(port):
    token = (Path.home() / ".groot_server_token").read_text().strip()
    with PolicyClient(host="127.0.0.1", port=port, api_token=token, timeout_ms=15000) as client:
        config = client.get_modality_config()
        for group, keys in {
            "video": {"overhead", "wrist"}, "state": {"arm", "gripper"},
            "action": {"arm", "gripper"}, "language": {"annotation.human.task_description"},
        }.items():
            indices = list(range(16)) if group == "action" else [0]
            if set(config[group].modality_keys) != keys or list(config[group].delta_indices) != indices:
                raise ValueError(f"Incompatible UR3 {group} configuration")
        print(json.dumps({"ready": True}), flush=True)
        for line in sys.stdin:
            sample = json.loads(line)
            if sample.get("reset"):
                client.reset()
                print('{"reset": true}', flush=True)
                continue
            video = {}
            for name, encoded in sample["images"].items():
                buf = np.frombuffer(base64.b64decode(encoded), dtype=np.uint8)
                bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                video[name] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)[None, None]
            obs = {
                "video": video,
                "state": {
                    "arm": np.array([[sample["joints"]]], dtype=np.float32),
                    "gripper": np.array([[[sample["closure"]]]], dtype=np.float32),
                },
                "language": {"annotation.human.task_description": [[sample["prompt"]]]},
            }
            action, _ = client.get_action(obs)
            print(json.dumps({k: action[k].tolist() for k in ("arm", "gripper")}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
