#!/usr/bin/env python3
"""GR00T policy server with an API token: the official run_gr00t_server.py has no --api-token flag.

Run inside the Isaac-GR00T uv env (scripts/serve_groot_policy.sh does). Same classes as the official script:
Gr00tPolicy (the fine-tuned checkpoint, NEW_EMBODIMENT) behind PolicyServer (ZMQ REP).
"""
import argparse
import os

from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.policy.gr00t_policy import Gr00tPolicy
from gr00t.policy.server_client import PolicyServer

ap = argparse.ArgumentParser()
ap.add_argument("--model-path", required=True)
ap.add_argument("--embodiment-tag", default="new_embodiment")
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=5555)
ap.add_argument("--device", default="cuda")
args = ap.parse_args()

policy = Gr00tPolicy(
    embodiment_tag=EmbodimentTag.resolve(args.embodiment_tag),
    model_path=args.model_path,
    device=args.device,
    strict=True,
)
token = os.environ.get("GROOT_API_TOKEN") or None  # from the environment, never argv (ps shows argv)
print(f"model {args.model_path}; listening on {args.host}:{args.port}; token {'ON' if token else 'OFF'}")
with PolicyServer(policy=policy, host=args.host, port=args.port, api_token=token) as server:
    server.run()
