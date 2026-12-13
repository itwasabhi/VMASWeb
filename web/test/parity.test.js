// Checks the JS port against transitions recorded from real VMAS
// (python -m vmasweb.fixtures). Run: node --test web/test
import { test } from "node:test";
import assert from "node:assert";
import { readFileSync } from "node:fs";
import { scenarios, presets } from "../scenarios/index.js";
import { rng } from "../sim.js";

const TOL = 1e-4;
const close = (a, b, what) =>
  a.flat().forEach((x, i) =>
    assert.ok(Math.abs(x - b.flat()[i]) < TOL, `${what}[${i}]: js=${x} vmas=${b.flat()[i]}`),
  );

for (const name of Object.keys(scenarios)) {
  test(name, () => {
    const fx = JSON.parse(readFileSync(new URL(`fixtures/${name}.json`, import.meta.url)));
    const sc = scenarios[name].make({ nAgents: fx.n_agents, layout: fx.layout ?? undefined });
    const { world } = sc;
    sc.reset(rng(0)); // initialise scenario state that isn't in the entities (e.g. active obstacles)
    world.setState(fx.steps[0].state);
    sc.rewards(); // prime reward shaping from the initial state

    fx.steps.forEach((s, t) => {
      world.setState(s.state); // one-step check from the recorded state
      world.agents.forEach((a, i) => world.setAction(a, s.actions[i]));
      world.step();
      sc.postStep?.();
      const next = world.getState();
      for (const k of ["pos", "vel", "rot", "angVel"]) {
        close(next.map((e) => [e[k]].flat()), s.next.map((e) => [e[k]].flat()), `step ${t} ${k}`);
      }
      close(sc.rewards(), s.rew, `step ${t} rew`);
      close(world.agents.map((a) => sc.observe(a)), s.obs, `step ${t} obs`);
      assert.strictEqual(sc.done(), s.done, `step ${t} done`);
    });
  });
}

test("presets build", () => {
  for (const { scenario, layout, nAgents } of presets) {
    const sc = scenarios[scenario].make({ nAgents, layout });
    sc.reset(rng(0));
    assert.ok(sc.observe(sc.world.agents[0]).every(Number.isFinite), `${scenario} ${layout}`);
  }
});
