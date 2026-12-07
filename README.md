# VMASWeb

Play [VMAS](https://github.com/proroklab/VectorizedMultiAgentSimulator) scenarios in the browser: watch ONNX policies roll out, drive agents with the keyboard, or upload your own policy. Fully static, so it can be hosted on GitHub Pages.

- `web/`: the site. The VMAS physics is ported to plain JS (`sim.js`, `scenarios/`), and policies run with onnxruntime-web.
- `python/`: `vmasweb.prepare_artifact()`, which turns a torch policy into an uploadable `.json`.

## Run locally

```sh
python -m http.server -d web     # open http://localhost:8000
```

## Export a policy

```sh
pip install -e python/
```

```python
from vmasweb import prepare_artifact
prepare_artifact(policy, "navigation", "my_policy.json", n_agents=4)
```

`policy` is any `nn.Module` mapping observations of shape `[n_agents, obs_dim]` to actions of shape `[n_agents, act_dim]`. See `python/policy_demo/make_demo.py`. Drop the `.json` on the page to load it. To pre-load it for everyone, put it in `web/policies/` and add it to `web/policies/index.json`.

## Add a scenario

Port the Python scenario to `web/scenarios/<name>.js` (see `navigation.js`), register it in `scenarios/index.js`, and add it to `SCENARIOS` in `python/vmasweb/__init__.py`. Then check it against real VMAS:

```sh
python -m vmasweb.fixtures <name>   # records transitions to web/test/fixtures/
node --test web/test/*.test.js
```

Scenarios use VMAS's default kwargs. Only spheres and boxes, holonomic agents and continuous actions are supported.
