"""Dev tool: record real VMAS transitions so the JS port can be checked against them.

    uv run --project python python -m vmasweb.fixtures navigation transport rendezvous multi_agent_push
"""

import json
import sys
from pathlib import Path

import torch
import vmas

from vmasweb import SCENARIOS, scenario_kwargs

OUT = Path(__file__).resolve().parents[2] / "web" / "test" / "fixtures"
# Fixtures use layouts with walls/obstacles, so contacts with them get checked too.
LAYOUTS = {"rendezvous": "square_walled", "multi_agent_push": "single_obs_tr"}
N_AGENTS = {"rendezvous": 3, "multi_agent_push": 2}
STEPS = {"multi_agent_push": 300}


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


def overlap_obstacle(world):
    """Teleport the package and agents to overlap the first obstacle."""
    center = world.landmarks[2].state.pos
    for e in [world.landmarks[1], *world.agents]:
        e.set_pos(center + 0.3 * (torch.rand_like(center) - 0.5), batch_index=0)
    world.landmarks[1].set_rot(torch.rand(1, 1) * 3.14, batch_index=0)


def record(scenario, seed=0):
    n_agents, steps, layout = N_AGENTS.get(scenario, 4), STEPS.get(scenario, 100), LAYOUTS.get(scenario)
    kwargs = scenario_kwargs(scenario, n_agents, layout)
    env = vmas.make_env(scenario, num_envs=1, device="cpu", seed=seed, **kwargs)
    env.reset()
    world = env.world
    # Steer agents to the origin (navigation, rendezvous: into each other and the
    # walls) or into the package (transport, multi_agent_push: into the obstacle)
    # so that collisions actually happen.
    out = []
    for t in range(steps):
        if scenario == "multi_agent_push" and t >= steps - 10:
            overlap_obstacle(world)  # exercises the scenario's post_step push-out
        state = entity_state(world)
        actions = []
        for a in world.agents:
            if scenario == "transport":
                u = 10 * (world.landmarks[1].state.pos - a.state.pos)
            elif scenario == "multi_agent_push":  # push it east, into the obstacle
                behind = world.landmarks[1].state.pos - torch.tensor([0.15, 0.0])
                u = 10 * (behind - a.state.pos) + torch.tensor([1.0, 0.0])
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
    path.write_text(json.dumps({"scenario": scenario, "n_agents": n_agents, "layout": layout, "steps": out}))
    print("wrote", path)


if __name__ == "__main__":
    for name in sys.argv[1:] or list(SCENARIOS):
        record(name)
