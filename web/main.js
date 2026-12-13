import { scenarios } from "./scenarios/index.js";
import { rng } from "./sim.js";
import { loadPolicy, keyboardAction, randomAction } from "./controllers.js";

const MAX_STEPS = 200;
const VIEW = 1.3; // default half-width of the visible world
const $ = (id) => document.getElementById(id);
const canvas = $("canvas");
const ctx = canvas.getContext("2d");

const manifest = await (await fetch("policies/index.json")).json();
const policies = new Map(); // option value -> {artifact, act}
let sc, t, ret, human = -1, playing = true, busy = false;

// ---------- setup ----------
for (const name of Object.keys(scenarios)) $("scenario").add(new Option(name, name));
const mod = () => scenarios[$("scenario").value];
const layout = () => (mod().layouts ? $("layout").value : undefined);

// Scenario changed: default agent count and layout list.
function scenarioDefaults() {
  const { layouts, defaults = {} } = mod();
  $("nAgents").value = defaults.nAgents ?? 4;
  $("layoutLabel").hidden = !layouts;
  $("layout").length = 0;
  for (const name of Object.keys(layouts ?? {}).sort((a, b) => (b === defaults.layout) - (a === defaults.layout))) {
    $("layout").add(new Option(name, name));
  }
}

// Rebuild the scenario from the controls; on a bad combination keep the current one.
let built = {}; // controls of the current scenario
function build() {
  try {
    sc = mod().make({ nAgents: +$("nAgents").value, layout: layout() });
  } catch (e) {
    status("Scenario error: " + e.message);
    if (built.scenario) {
      if (built.scenario !== $("scenario").value) ($("scenario").value = built.scenario), scenarioDefaults();
      $("layout").value = built.layout;
      $("nAgents").value = built.nAgents;
    }
    return false;
  }
  built = { scenario: $("scenario").value, layout: $("layout").value, nAgents: $("nAgents").value };
  status("");
  human = -1;
  reset();
  return true;
}

function reset() {
  sc.reset(rng());
  for (const p of policies.values()) p.reset(); // recurrent policies start each episode fresh
  t = 0;
  ret = 0;
}

function policyOptions() {
  const sel = $("policy");
  sel.length = 0;
  const fits = (p) => p.scenario === $("scenario").value && (p.layout ?? mod().defaults?.layout) === layout();
  for (const p of manifest.filter(fits)) sel.add(new Option(p.name, "policies/" + p.file));
  for (const [key, p] of policies) {
    if (key.startsWith("upload:") && fits(p.artifact)) sel.add(new Option(p.artifact.name, key));
  }
  sel.add(new Option("Random", "random"));
  sel.add(new Option("Idle", "idle"));
}

// Load (if needed) and validate the selected policy; match the agent count to it.
async function selectPolicy() {
  const key = $("policy").value;
  status("");
  if (key === "random" || key === "idle") return;
  try {
    if (!policies.has(key)) policies.set(key, await loadPolicy(key));
    const { artifact, reset } = policies.get(key);
    reset();
    if (artifact.n_agents !== sc.world.agents.length) {
      $("nAgents").value = artifact.n_agents;
      if (!build()) throw new Error(`can't build the scenario with ${artifact.n_agents} agents`);
    }
    const obsDim = sc.observe(sc.world.agents[0]).length;
    if (artifact.obs_dim !== obsDim) throw new Error(`policy expects obs_dim ${artifact.obs_dim}, scenario gives ${obsDim}`);
  } catch (e) {
    status("Policy error: " + e.message);
    $("policy").value = "idle";
  }
}

async function upload(file) {
  try {
    const p = await loadPolicy(file);
    if (!scenarios[p.artifact.scenario]) throw new Error(`unknown scenario "${p.artifact.scenario}"`);
    const key = "upload:" + file.name;
    policies.set(key, p);
    $("scenario").value = p.artifact.scenario;
    scenarioDefaults();
    if (p.artifact.layout) $("layout").value = p.artifact.layout;
    if (layout() !== (p.artifact.layout ?? mod().defaults?.layout)) throw new Error(`unknown layout "${p.artifact.layout}"`);
    $("nAgents").value = p.artifact.n_agents;
    build();
    policyOptions();
    $("policy").value = key;
    await selectPolicy();
  } catch (e) {
    status("Upload error: " + e.message);
  }
}

const status = (msg) => ($("status").textContent = msg);

// ---------- simulation ----------
async function step() {
  const cur = sc;
  const agents = cur.world.agents;
  const mode = $("policy").value;
  const policy = policies.get(mode);
  const acts = policy ? await policy.act(agents.map((a) => cur.observe(a))) : null;
  if (cur !== sc) return; // scenario changed while waiting
  agents.forEach((a, i) => {
    const u =
      i === human ? keyboardAction(a.uRange)
      : acts ? acts[i]
      : mode === "random" ? randomAction(a.uRange)
      : [0, 0];
    cur.world.setAction(a, u);
  });
  cur.world.step();
  cur.postStep?.();
  const r = cur.rewards();
  ret += r.reduce((x, y) => x + y, 0) / r.length;
  t++;
  if (cur.done() || t >= MAX_STEPS) reset();
}

function safeStep() {
  busy = true;
  step()
    .catch((e) => status("Step error: " + e.message))
    .finally(() => (busy = false));
}

// ---------- rendering ----------
const view = () => sc.view ?? VIEW;
const px = (p) => [((p[0] + view()) / (2 * view())) * canvas.width, ((view() - p[1]) / (2 * view())) * canvas.height];
const len = (d) => (d / (2 * view())) * canvas.width;
const rgba = (c, a) => `rgba(${c.map((x) => Math.round(x * 255)).join(",")},${a})`;

function draw() {
  const { world } = sc;
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  if (world.xSemidim !== null) {
    const [x0, y0] = px([-world.xSemidim, world.ySemidim]);
    ctx.strokeStyle = "#bbb";
    ctx.strokeRect(x0, y0, len(2 * world.xSemidim), len(2 * world.ySemidim));
  }
  for (const e of world.entities) {
    const [x, y] = px(e.pos);
    ctx.fillStyle = rgba(e.color, e.isAgent ? 0.8 : e.collide ? 1 : 0.4);
    ctx.beginPath();
    if (e.shape.type === "box") {
      ctx.save();
      ctx.translate(x, y);
      ctx.rotate(-e.rot);
      ctx.fillRect(-len(e.shape.length) / 2, -len(e.shape.width) / 2, len(e.shape.length), len(e.shape.width));
      ctx.restore();
    } else {
      ctx.arc(x, y, len(e.shape.radius), 0, 2 * Math.PI);
      ctx.fill();
    }
  }
  world.agents.forEach((a, i) => {
    const [x, y] = px(a.pos);
    if (a.lidar) {
      ctx.strokeStyle = "rgba(0,0,0,0.15)";
      world.lidar(a).forEach((d, k) => {
        const ang = (2 * Math.PI * k) / a.lidar.nRays + a.rot;
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.lineTo(...px([a.pos[0] + d * Math.cos(ang), a.pos[1] + d * Math.sin(ang)]));
        ctx.stroke();
      });
    }
    if (i === human) {
      ctx.strokeStyle = "#000";
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.arc(x, y, len(a.shape.radius) + 3, 0, 2 * Math.PI);
      ctx.stroke();
      ctx.lineWidth = 1;
    }
  });
  $("stats").textContent = `step ${t} / ${MAX_STEPS} · return ${ret.toFixed(2)}`;
}

// ---------- events ----------
$("scenario").onchange = async () => {
  scenarioDefaults();
  if (!build()) return;
  policyOptions();
  await selectPolicy();
};
$("layout").onchange = async () => {
  if (!build()) return;
  policyOptions();
  await selectPolicy();
};
$("nAgents").onchange = async () => {
  if (build()) await selectPolicy();
};
$("policy").onchange = selectPolicy;
$("upload").onchange = (e) => e.target.files[0] && upload(e.target.files[0]);
$("play").onclick = () => ($("play").textContent = (playing = !playing) ? "Pause" : "Play");
$("step").onclick = () => !busy && safeStep();
$("reset").onclick = reset;
addEventListener("dragover", (e) => e.preventDefault());
addEventListener("drop", (e) => {
  e.preventDefault();
  if (e.dataTransfer.files[0]) upload(e.dataTransfer.files[0]);
});
addEventListener("keydown", (e) => {
  if (e.key === "Tab") {
    e.preventDefault();
    human = human + 1 < sc.world.agents.length ? human + 1 : -1;
  }
  if (e.key.startsWith("Arrow")) e.preventDefault();
});
canvas.onclick = (e) => {
  const r = canvas.getBoundingClientRect();
  const x = ((e.clientX - r.left) / r.width) * canvas.width;
  const y = ((e.clientY - r.top) / r.height) * canvas.height;
  human = sc.world.agents.findIndex((a) => {
    const [ax, ay] = px(a.pos);
    return Math.hypot(ax - x, ay - y) < len(a.shape.radius) + 8;
  });
};

// ---------- main loop: one sim step every dt / speed seconds ----------
let acc = 0;
let last = performance.now();
function frame(now) {
  acc = Math.min(acc + ((now - last) / 1000) * +$("speed").value, 0.5);
  last = now;
  if (playing && !busy && acc >= sc.world.dt) {
    acc -= sc.world.dt;
    safeStep();
  }
  draw();
  requestAnimationFrame(frame);
}

scenarioDefaults();
build();
policyOptions();
await selectPolicy();
requestAnimationFrame(frame);
