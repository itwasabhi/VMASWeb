"""Turn a torch policy into a VMASWeb artifact (a single .json you can upload to the site)."""

import base64
import json
import tempfile
from pathlib import Path

import torch
import vmas

SCENARIOS = ("navigation", "transport")


def prepare_artifact(policy, scenario, out_path, n_agents=4, name=None, description=""):
    """Export `policy` to `out_path` (a VMASWeb artifact .json).

    `policy` is any torch.nn.Module mapping observations of all agents,
    shape [n_agents, obs_dim], to continuous actions, shape [n_agents, act_dim].
    Use the deterministic part of your actor, e.g. for TorchRL the network that
    outputs the action mean ("loc"), not the TensorDict/ProbabilisticActor wrapper.
    The scenario must use VMAS default kwargs (except n_agents).
    """
    assert scenario in SCENARIOS, f"scenario must be one of {SCENARIOS}"
    env = vmas.make_env(scenario, num_envs=1, device="cpu", n_agents=n_agents)
    obs = torch.cat(env.reset(), dim=0)  # [n_agents, obs_dim]
    act_dim = env.get_agent_action_size(env.agents[0])

    policy = policy.eval().cpu()
    with torch.no_grad():
        out = policy(obs)
    assert tuple(out.shape) == (n_agents, act_dim), (
        f"policy output shape {tuple(out.shape)}, expected {(n_agents, act_dim)}"
    )

    with tempfile.TemporaryDirectory() as tmp:
        onnx_path = Path(tmp) / "policy.onnx"
        torch.onnx.export(
            policy, (obs,), onnx_path, input_names=["obs"], output_names=["action"],
            dynamo=True, external_data=False, verbose=False,
        )
        onnx_bytes = onnx_path.read_bytes()
    _check_onnx(onnx_bytes, obs, out)

    artifact = {
        "format": "vmasweb-1",
        "name": name or Path(out_path).stem,
        "description": description,
        "scenario": scenario,
        "n_agents": n_agents,
        "obs_dim": obs.shape[1],
        "act_dim": act_dim,
        "u_range": float(env.agents[0].u_range),
        "onnx": base64.b64encode(onnx_bytes).decode(),
    }
    Path(out_path).write_text(json.dumps(artifact))
    return out_path


def _check_onnx(onnx_bytes, obs, expected):
    """Compare onnxruntime output with torch, if onnxruntime is installed."""
    try:
        import onnxruntime as ort
    except ImportError:
        return
    sess = ort.InferenceSession(onnx_bytes)
    got = sess.run(None, {"obs": obs.numpy()})[0]
    assert abs(got - expected.numpy()).max() < 1e-4, "ONNX output differs from torch"
