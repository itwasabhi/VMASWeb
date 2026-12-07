"""Dev tool: record real VMAS transitions so the JS port can be checked against them.

    uv run --project python python -m vmasweb.fixtures navigation transport
"""

import json
import sys
from pathlib import Path

import torch
import vmas

OUT = Path(__file__).resolve().parents[2] / "web" / "test" / "fixtures"


def entity_state(world):
    return [
        {
            "pos": e.state.pos[0].tolist(),
            "vel": e.state.vel[0].tolist(),
            "rot": e.state.rot[0, 0].item(),
            "angVel": e.state.ang_vel[0, 0].item(),
        }
        for e in world.entities
    ]


def record(scenario, n_agents=4, steps=100, seed=0):
    env = vmas.make_env(scenario, num_envs=1, device="cpu", seed=seed, n_agents=n_agents)
    env.reset()
    world = env.world
    # Steer agents to the origin (navigation) or into the package (transport)
    # so that collisions actually happen.
    out = []
    for _ in range(steps):
        state = entity_state(world)
        actions = []
        for a in world.agents:
            if scenario == "transport":
                u = 10 * (world.landmarks[1].state.pos - a.state.pos)
            else:
                u = -3 * a.state.pos
            u = u + 0.5 * torch.randn_like(u)
            actions.append(u.clamp(-a.u_range, a.u_range))
        obs, rews, dones, _ = env.step(actions)
        out.append(
            {
                "state": state,
                "actions": [u[0].tolist() for u in actions],
                "next": entity_state(world),
                "obs": [o[0].tolist() for o in obs],
                "rew": [r[0].item() for r in rews],
                "done": bool(dones[0]),
            }
        )
    path = OUT / f"{scenario}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"scenario": scenario, "n_agents": n_agents, "steps": out}))
    print("wrote", path)


if __name__ == "__main__":
    for name in sys.argv[1:] or ["navigation", "transport"]:
        record(name)
