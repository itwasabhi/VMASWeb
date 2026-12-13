import { scenarios, presets } from "./scenarios/index.js";
import { rng } from "./sim.js";
import { loadPolicy, keyboardAction, randomAction, inScheme } from "./controllers.js";

const MAX_STEPS = 200;
const VIEW = 1.3; // default half-width of the visible world
const $ = (id) => document.getElementById(id);
const canvas = $("canvas");
const ctx = canvas.getContext("2d");

const manifest = await (await fetch("policies/index.json")).json();
const policies = new Map(); // option value -> {artifact, act}
let sc, t, ret, playing = true, busy = false;

// Human players: [{agent, schemes, label, joined}]. In 2P mode, P1 (WASD) and P2 (arrows)
// take over agents 0 and 1 on their first key press; until then the selected policy drives.
let players = [];
function seatPlayers() {
  players = aht
    ? [{ agent: 0, schemes: ["wasd", "arrows"], label: "You", joined: true }]
    : [
        { agent: 0, schemes: ["wasd"], label: "P1 · WASD", joined: false },
        { agent: 1, schemes: ["arrows"], label: "P2 · arrows", joined: false },
      ];
}

// AHT (ad hoc teamwork) mode: the human plays agent 0; each episode samples the partner
// policy that controls every other agent from a weighted population.
let aht = false;
let partner = "idle"; // key of this episode's partner
let waiting = false; // episode starts on the human's first move
let episodes = 0; // completed episodes (the log)
const weights = new Map(); // partner key -> sampling weight (default 1)
let population = []; // [{key, name}] usable partners for the current scenario

// ---------- setup ----------
// A preset (scenarios/index.js) fixes scenario, layout and agent count; a policy fits the
// preset with the same three. `layout` is undefined for scenarios without layouts.
const presetKey = (scenario, layout, n) =>
  [scenario, layout ?? scenarios[scenario]?.defaults?.layout ?? "", n].join("/");
const keyOf = (p) => presetKey(p.scenario, p.layout, p.nAgents);
const artifactKey = (a) => presetKey(a.scenario, a.layout, a.n_agents);

function presetOptions() {
  $("preset").replaceChildren(...presets.map((p) => new Option(`${p.group} · ${p.name}`, keyOf(p))));
}
const preset = () => presets.find((p) => keyOf(p) === $("preset").value);

function build() {
  const { scenario, layout, nAgents } = preset();
  sc = scenarios[scenario].make({ nAgents, layout });
  status("");
  seatPlayers();
  reset();
}

function reset() {
  sc.reset(rng());
  for (const p of policies.values()) p.reset(); // recurrent policies start each episode fresh
  t = 0;
  ret = 0;
  if (aht) {
    partner = samplePartner();
    waiting = true;
  }
}

// Policies made for the current preset: [{key, name}].
function scenarioPolicies() {
  const fits = (a) => artifactKey(a) === $("preset").value;
  return [
    ...manifest.filter(fits).map((p) => ({ key: "policies/" + p.file, name: p.name })),
    ...[...policies].filter(([k, p]) => k.startsWith("upload:") && fits(p.artifact)).map(([key, p]) => ({ key, name: p.artifact.name })),
  ];
}
const BUILTIN = [{ key: "random", name: "Random" }, { key: "idle", name: "Idle" }];

function policyOptions() {
  const sel = $("policy");
  sel.length = 0;
  for (const p of [...scenarioPolicies(), ...BUILTIN]) sel.add(new Option(p.name, p.key));
}

// ---------- AHT partners ----------
// Load the policies that fit the current preset, then redraw the weights.
async function refreshPopulation() {
  const obsDim = sc.observe(sc.world.agents[0]).length;
  population = [...BUILTIN];
  for (const p of scenarioPolicies()) {
    try {
      if (!policies.has(p.key)) policies.set(p.key, await loadPolicy(p.key));
      if (policies.get(p.key).artifact.obs_dim === obsDim) population.unshift(p);
    } catch (e) {
      status(`Couldn't load partner ${p.name}: ${e.message}`);
    }
  }
  drawPartners();
}

const weight = (key) => weights.get(key) ?? 1;

function samplePartner() {
  const total = population.reduce((s, p) => s + weight(p.key), 0);
  let x = Math.random() * total;
  for (const p of population) if ((x -= weight(p.key)) < 0) return p.key;
  return "idle";
}

function drawPartners() {
  const total = population.reduce((s, p) => s + weight(p.key), 0);
  $("partners").replaceChildren(
    ...population.map((p) => {
      const row = document.createElement("label");
      row.className = "partner";
      const input = Object.assign(document.createElement("input"), { type: "number", min: 0, step: 1, value: weight(p.key) });
      input.onchange = () => {
        weights.set(p.key, Math.max(0, +input.value || 0));
        drawPartners();
      };
      const pct = total ? Math.round((100 * weight(p.key)) / total) + "%" : "–";
      row.append(Object.assign(document.createElement("span"), { textContent: p.name }), input,
        Object.assign(document.createElement("span"), { className: "pct", textContent: pct }));
      return row;
    }),
  );
}

const partnerName = (key) => population.find((p) => p.key === key)?.name ?? key;

function logEpisode() {
  const li = document.createElement("li");
  li.textContent = `${partnerName(partner)} · return ${ret.toFixed(2)}`;
  $("log").prepend(li);
  episodes++;
}

async function setMode(isAht) {
  aht = isAht;
  document.querySelector(`input[name=mode][value=${aht ? "aht" : "2p"}]`).checked = true;
  history.replaceState(null, "", aht ? "#aht" : location.pathname + location.search);
  $("policyLabel").hidden = aht;
  $("ahtPanel").hidden = !aht;
  if (aht) {
    episodes = 0;
    $("log").replaceChildren();
    await refreshPopulation();
  }
  seatPlayers();
  waiting = false;
  reset();
}

// Load (if needed) and validate the selected policy.
async function selectPolicy() {
  const key = $("policy").value;
  status("");
  if (key === "random" || key === "idle") return;
  try {
    if (!policies.has(key)) policies.set(key, await loadPolicy(key));
    const { artifact, reset } = policies.get(key);
    reset();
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
    const a = p.artifact;
    const key = "upload:" + file.name;
    // A policy for a combination the list doesn't offer gets its own preset.
    if (!presets.some((q) => keyOf(q) === artifactKey(a))) {
      const layout = a.layout ?? scenarios[a.scenario].defaults?.layout;
      const extra = { group: "Uploaded", name: `${a.scenario}${layout ? " · " + layout : ""} · ${a.n_agents} agents`, scenario: a.scenario, layout, nAgents: a.n_agents };
      scenarios[a.scenario].make({ nAgents: extra.nAgents, layout }); // throws if VMAS wouldn't build it either
      presets.push(extra);
      presetOptions();
    }
    policies.set(key, p);
    $("preset").value = artifactKey(a);
    build();
    policyOptions();
    $("policy").value = key;
    if (aht) await rebuilt();
    else await selectPolicy();
  } catch (e) {
    status("Upload error: " + e.message);
  }
}

const status = (msg) => ($("status").textContent = msg);

// ---------- simulation ----------
async function step() {
  const cur = sc;
  const agents = cur.world.agents;
  const mode = aht ? partner : $("policy").value;
  const policy = policies.get(mode);
  const acts = policy ? await policy.act(agents.map((a) => cur.observe(a))) : null;
  if (cur !== sc) return; // scenario changed while waiting
  agents.forEach((a, i) => {
    const player = players.find((p) => p.agent === i && p.joined);
    const u =
      player ? keyboardAction(a.uRange, player.schemes)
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
  if (cur.done() || t >= MAX_STEPS) {
    if (aht) logEpisode();
    reset();
  }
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
  });
  // Player rings: dashed until the player joins.
  for (const p of players) {
    const a = world.agents[p.agent];
    if (!a) continue;
    const [x, y] = px(a.pos);
    const r = len(a.shape.radius) + 4;
    ctx.strokeStyle = "#111";
    ctx.lineWidth = p.joined ? 3 : 1.5;
    ctx.setLineDash(p.joined ? [] : [4, 4]);
    ctx.beginPath();
    ctx.arc(x, y, r, 0, 2 * Math.PI);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.lineWidth = 1;
    ctx.font = "600 12px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillStyle = p.joined ? "#111" : "#777";
    ctx.fillText(p.label, x, y - r - 6);
  }
  let stats = `step ${t} / ${MAX_STEPS} · return ${ret.toFixed(2)}`;
  if (aht) {
    stats = `Episode ${episodes + 1}` + ($("reveal").checked ? ` · partner: ${partnerName(partner)}` : "") + ` · ${stats}`;
    if (waiting) stats += " · press an arrow key / WASD to start";
  }
  $("stats").textContent = stats;
  $("stats").classList.toggle("waiting", aht && waiting);
}

// ---------- events ----------
// After the scenario is rebuilt: pick a policy (2P) or a new partner population (AHT).
async function rebuilt() {
  if (!aht) return selectPolicy();
  await refreshPopulation();
  reset();
}
$("preset").onchange = async () => {
  $("preset").blur(); // so the arrow keys drive the agent
  build();
  policyOptions();
  await rebuilt();
};
$("mode").onchange = (e) => {
  e.target.blur(); // so the arrow keys drive the agent, not the mode switch
  setMode(e.target.value === "aht");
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
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  if (e.code.startsWith("Arrow")) e.preventDefault(); // don't scroll the page
  for (const p of players) {
    if (p.schemes.some((s) => inScheme(e.code, s))) {
      p.joined = true;
      waiting = false;
    }
  }
});

// ---------- main loop: one sim step every dt / speed seconds ----------
let acc = 0;
let last = performance.now();
function frame(now) {
  acc = Math.min(acc + ((now - last) / 1000) * +$("speed").value, 0.5);
  last = now;
  if (waiting) acc = 0;
  if (playing && !waiting && !busy && acc >= sc.world.dt) {
    acc -= sc.world.dt;
    safeStep();
  }
  draw();
  requestAnimationFrame(frame);
}

presetOptions();
build();
policyOptions();
await selectPolicy();
if (location.hash === "#aht") await setMode(true);
requestAnimationFrame(frame);
