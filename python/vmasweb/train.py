"""Train a VMAS policy with TorchRL's trainer and export it as a VMASWeb artifact.

    uv run --project python --extra train python -m vmasweb.train scenario=navigation
    uv run --project python --extra train python -m vmasweb.train scenario=transport out=my_policy.json
    uv run --project python --extra train python -m vmasweb.train scenario=rendezvous n_agents=2 layout=square_walled

Any value in configs/mappo.yaml can be overridden the same way (Hydra syntax).
"""

from pathlib import Path

import hydra
import torch
import vmas
from hydra.utils import to_absolute_path
from omegaconf import open_dict
from torch import nn
from torchrl.trainers.algorithms.configs import *  # noqa: F401, F403  (registers config groups)
from torchrl.trainers.algorithms.configs import instantiate_trainer

from vmasweb import prepare_artifact, scenario_kwargs

POLICIES = Path(__file__).resolve().parents[2] / "web" / "policies"  # bundled into the site


class DeterministicActor(nn.Module):
    """obs [n_agents, obs_dim] -> TanhNormal's deterministic action [n_agents, act_dim]."""

    def __init__(self, net, low, high):
        super().__init__()
        self.net, self.mid, self.half = net, (high + low) / 2, (high - low) / 2

    def forward(self, obs):
        loc, _scale = self.net(obs)
        return self.mid + self.half * torch.tanh(loc)


@hydra.main(config_path="configs", config_name="mappo", version_base="1.3")
def main(cfg):
    kwargs = scenario_kwargs(cfg.scenario, cfg.n_agents, cfg.layout)
    env = vmas.make_env(cfg.scenario, num_envs=1, device="cpu", **kwargs)
    obs_dim = env.observation_space[0].shape[0]
    act_dim = env.get_agent_action_size(env.agents[0])
    u_range = float(env.agents[0].u_range)
    with open_dict(cfg):
        cfg.networks.policy_network.n_agent_inputs = obs_dim
        cfg.networks.policy_network.n_agent_outputs = 2 * act_dim
        cfg.networks.value_network.n_agent_inputs = obs_dim
        cfg.models.policy_model.low, cfg.models.policy_model.high = -u_range, u_range
        cfg.training_env.base_env.scenario_kwargs = kwargs

    trainer = instantiate_trainer(cfg)
    with trainer.stop_on_signal():
        trainer.train()

    # actor = TensorDictModule(Sequential(MultiAgentMLP, NormalParamExtractor)) + TanhNormal
    net = trainer.loss_module.actor_network[0].module
    tag = cfg.scenario + (f"_{cfg.layout}" if cfg.layout else "")
    out = to_absolute_path(cfg.out) if cfg.out else POLICIES / f"{tag}_mappo.json"
    prepare_artifact(
        DeterministicActor(net, -u_range, u_range), cfg.scenario, out, n_agents=cfg.n_agents, layout=cfg.layout,
        name=f"{tag} (MAPPO, {trainer.collected_frames} frames)",
        description="Trained with TorchRL's MAPPO trainer.",
    )
    print("wrote", out)


if __name__ == "__main__":
    main()
