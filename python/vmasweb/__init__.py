"""Turn a torch policy into a VMASWeb artifact (a single .json you can upload to the site)."""

import base64
import json
import tempfile
from pathlib import Path

import torch
import vmas

# Scenario -> the VMAS kwarg that picks its layout (None: no layouts).
SCENARIOS = {"navigation": None, "transport": None, "rendezvous": "layout", "multi_agent_push": "layouts"}


def scenario_kwargs(scenario, n_agents, layout=None):
    """VMAS kwargs for `scenario` as the web sim builds it: defaults, except n_agents and layout."""
    assert scenario in SCENARIOS, f"scenario must be one of {list(SCENARIOS)}"
    assert layout is None or SCENARIOS[scenario], f"{scenario} has no layouts"
    return {"n_agents": n_agents, **({SCENARIOS[scenario]: layout} if layout else {})}


def prepare_artifact(policy, scenario, out_path, n_agents=4, name=None, description="", state=None, layout=None):
    """Export `policy` to `out_path` (a VMASWeb artifact .json).

    `policy` is any torch.nn.Module mapping observations of all agents,
    shape [n_agents, obs_dim], to continuous actions, shape [n_agents, act_dim].
    Use the deterministic part of your actor, e.g. for TorchRL the network that
    outputs the action mean ("loc"), not the TensorDict/ProbabilisticActor wrapper.
    The scenario must use VMAS default kwargs, except n_agents and, for scenarios
    with layouts (rendezvous, multi_agent_push), `layout`: a layout name (None for
    the VMAS default).

    Recurrent policies: pass `state={"h": shape, ...}`, any number of tensors of any
    shape. Then `policy(obs, *states)` must return `(action, *next_states)` in the same
    order. The page starts each episode from zeros and feeds each step's next state back in.
    """
    env = vmas.make_env(scenario, num_envs=1, device="cpu", **scenario_kwargs(scenario, n_agents, layout))
    act_dim = env.get_agent_action_size(env.agents[0])
    state = {k: tuple(v) for k, v in (state or {}).items()}

    def run(obs, h):  # one step of the torch policy: (action, next_state)
        out = policy(obs, *h.values())
        if not state:
            return out, {}
        assert isinstance(out, tuple) and len(out) == 1 + len(state), (
            f"recurrent policy must return (action, {', '.join(state)})"
        )
        nxt = dict(zip(state, out[1:]))
        for k, v in nxt.items():
            assert tuple(v.shape) == state[k], f"next state {k} has shape {tuple(v.shape)}, expected {state[k]}"
        return out[0], nxt

    # a few steps of real observations, for checking the export
    policy = policy.eval().cpu()
    steps, h = [], {k: torch.zeros(s) for k, s in state.items()}
    with torch.no_grad():
        for _ in range(3):
            obs = torch.cat(env.reset() if not steps else env.step(list(act.split(1)))[0], dim=0)
            act, nxt = run(obs, h)
            assert tuple(act.shape) == (n_agents, act_dim), (
                f"policy output shape {tuple(act.shape)}, expected {(n_agents, act_dim)}"
            )
            steps.append((obs, h, act))
            h = nxt
    obs, h0 = steps[0][0], steps[0][1]

    with tempfile.TemporaryDirectory() as tmp:
        onnx_path = Path(tmp) / "policy.onnx"
        torch.onnx.export(
            policy, (obs, *h0.values()), onnx_path,
            input_names=["obs", *state], output_names=["action", *(f"next_{k}" for k in state)],
            dynamo=True, external_data=False, verbose=False,
        )
        onnx_bytes = onnx_path.read_bytes()
    _check_onnx(onnx_bytes, steps, list(state))

    artifact = {
        "format": "vmasweb-1",
        "name": name or Path(out_path).stem,
        "description": description,
        "scenario": scenario,
        "n_agents": n_agents,
        **({"layout": layout} if layout else {}),
        "obs_dim": obs.shape[1],
        "act_dim": act_dim,
        "u_range": float(env.agents[0].u_range),
        **({"state": [{"name": k, "shape": list(s)} for k, s in state.items()]} if state else {}),
        "onnx": base64.b64encode(onnx_bytes).decode(),
    }
    Path(out_path).write_text(json.dumps(artifact))
    return out_path


def _check_onnx(onnx_bytes, steps, state_names):
    """Compare onnxruntime output with torch over a few steps, if onnxruntime is installed."""
    try:
        import onnxruntime as ort
    except ImportError:
        return
    sess = ort.InferenceSession(onnx_bytes)
    h = {k: v.numpy() for k, v in steps[0][1].items()}
    for obs, _, expected in steps:
        action, *nxt = sess.run(None, {"obs": obs.numpy(), **h})
        assert abs(action - expected.numpy()).max() < 1e-4, "ONNX output differs from torch"
        h = dict(zip(state_names, nxt))
