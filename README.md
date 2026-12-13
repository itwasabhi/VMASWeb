# VMASWeb

Play [VMAS](https://github.com/proroklab/VectorizedMultiAgentSimulator) scenarios in the browser: watch ONNX policies roll out, play with two people on one keyboard (WASD and the arrow keys), or upload your own policy. Fully static, hosted on GitHub Pages: **https://itwasabhi.github.io/VMASWeb/**

- `web/`: the site. The VMAS physics is ported to plain JS (`sim.js`, `scenarios/`), and policies run with onnxruntime-web.
- `python/`: `vmasweb.prepare_artifact()`, which turns a torch policy into an uploadable `.json`, and `vmasweb.train`, which trains one with TorchRL. Python commands run through [uv](https://docs.astral.sh/uv/).

**2P mode** (the default): player 1 drives agent 0 with WASD and player 2 drives agent 1 with the arrow keys. Each takes over on their first key press; until then, and for any other agents, the selected policy drives.

**AHT mode** (ad hoc teamwork; select it, or open the site at `#aht`): you play agent 0 for episode after episode, and each episode draws the partner that controls the other agents from a population: every policy for the selected scenario, plus Random and Idle. Set each partner's sampling weight in the panel (default: uniform). The partner stays hidden unless you tick "Show the current partner", and the episode log lists each episode's partner and return.

## Run locally

```sh
node web/policies/build_index.mjs                         # list web/policies/*.json for the page
uv run --project python python -m http.server -d web     # open http://localhost:8000
```

## Train a policy

```sh
uv run --project python --extra train python -m vmasweb.train scenario=navigation
```

This trains MAPPO with TorchRL's trainer (config: `python/vmasweb/configs/mappo.yaml`; override any value Hydra-style, e.g. `scenario=transport collector.total_frames=5000000`) and writes `web/policies/navigation_mappo.json`. Logs and checkpoints go to `outputs/`. For `rendezvous` and `multi_agent_push`, pick a layout with e.g. `layout=square_walled` (default: VMAS's own).

## Export your own policy

```python
from vmasweb import prepare_artifact
prepare_artifact(policy, "navigation", "my_policy.json", n_agents=4)
```

For `rendezvous` / `multi_agent_push`, pass `layout="..."` (a layout name from the VMAS scenario; omit for its default). The page lists a policy only under the scenario entry with the same scenario, layout and `n_agents`. The entries are the `presets` list in `web/scenarios/index.js`; edit it to offer other combinations. An uploaded policy for a combination not in the list gets its own entry.

`policy` is any `nn.Module` mapping observations of shape `[n_agents, obs_dim]` to actions of shape `[n_agents, act_dim]`. For a recurrent policy, declare its state tensors (any number, any shapes): `prepare_artifact(policy, ..., state={"h": (n_agents, 64)})`, where `policy(obs, h)` returns `(action, next_h)`. The page starts each episode from zeros and feeds the state back in every step.

See `python/policy_demo/make_demo.py` (`uv run --project python python python/policy_demo/make_demo.py`). Drop the `.json` on the page to load it.

## Bundled policies

Every `.json` in `web/policies/` is listed on the site: on push to `main`, CI runs `web/policies/build_index.mjs` to regenerate `index.json` (gitignored) before deploying. So to ship a policy, commit it there; training writes there by default (pass `out=...` to write elsewhere).

## Add a scenario

Port the Python scenario to `web/scenarios/<name>.js` (see `navigation.js`; `rendezvous.js` shows layouts), register it in `scenarios/index.js` (and add entries to `presets` there), and add it to `SCENARIOS` in `python/vmasweb/__init__.py`. Then check it against real VMAS:

```sh
uv run --project python python -m vmasweb.fixtures <name>   # records transitions to web/test/fixtures/
node --test web/test/*.test.js
```

Scenarios use VMAS's default kwargs, except `n_agents` and the layout. Only spheres and boxes, holonomic agents and continuous actions are supported.

VMAS comes from the `pmr_mapush` branch of [itwasabhi/VectorizedMultiAgentSimulator](https://github.com/itwasabhi/VectorizedMultiAgentSimulator/tree/pmr_mapush), which adds `rendezvous` and `multi_agent_push` (see `[tool.uv.sources]` in `python/pyproject.toml`).
