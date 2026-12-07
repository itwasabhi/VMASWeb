"""Example: export a (random-weight) policy as a VMASWeb artifact.

Replace `policy` with your trained network; everything else stays the same.
    uv run --project python python python/policy_demo/make_demo.py
"""

from pathlib import Path

import torch
from torch import nn

from vmasweb import prepare_artifact

OUT = Path(__file__).resolve().parents[2] / "web" / "policies"

for scenario, obs_dim in [("navigation", 18), ("transport", 11)]:
    torch.manual_seed(0)
    policy = nn.Sequential(nn.Linear(obs_dim, 64), nn.Tanh(), nn.Linear(64, 2), nn.Tanh())
    path = prepare_artifact(
        policy, scenario, OUT / f"{scenario}_random.json",
        name=f"{scenario} (random weights)",
        description="Untrained MLP, shows the artifact format.",
    )
    print("wrote", path)
