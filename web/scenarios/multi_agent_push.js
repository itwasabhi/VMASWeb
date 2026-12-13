// Port of vmas/scenarios/multi_agent_push.py (default kwargs except `layouts`).
import { World, agent, landmark, sphere, box, norm, sub, add, scale, dot, closestBoxBox, LINE_MIN_DIST } from "../sim.js";

const PKG_L = 0.6;
const PKG_W = 0.2;
const PKG_HALF = [PKG_L / 2, PKG_W / 2];
const AGENT_RADIUS = 0.03;
const DEFAULT_OBSTACLE_SIZE = 0.3;
const SPAWN_MARGIN = 0.02;
const MAX_SPAWN_RESAMPLES = 100;
const ARENA = 1;
const PLAY_SEMIDIM = ARENA + 2 * AGENT_RADIUS + Math.max(PKG_L, PKG_W);
const TRANS_SHAPING = 100;
const ROT_SHAPING = 30;
const APPROACH_SHAPING = 0.25;
const ON_GOAL_REWARD = 10;
const POS_TOL = 0.1;
const ROT_TOL = (5 * Math.PI) / 180;
const RED = [0.75, 0.25, 0.25];
const GREEN = [0.25, 0.75, 0.25];

// ---------- layouts (LAYOUTS in multi_agent_push.py) ----------
// A region is {x: [lo, hi], y: [lo, hi]}, a pose region adds rot: [lo, hi].
const around = (c, h) => {
  const [hx, hy] = typeof h === "number" ? [h, h] : h;
  return { x: [c[0] - hx, c[0] + hx], y: [c[1] - hy, c[1] + hy] };
};
const poseAround = (c, h, rot = [0, 0]) => ({ ...around(c, h), rot });
const FREE = { x: [-ARENA, ARENA], y: [-ARENA, ARENA] };
const S = Math.sqrt(0.5);
const DIRECTIONS = { e: [1, 0], w: [-1, 0], n: [0, 1], s: [0, -1], ne: [S, S], nw: [-S, S], se: [S, -S], sw: [-S, -S] };
const rad = (deg) => (deg * Math.PI) / 180;

function translation([dx, dy], { packageOffset = 0.4, agentOffset = 0.75, goalRot = 0, freeAgents = false } = {}) {
  const PJ = 0.05, AJ = 0.1, AC = 0.05;
  const extent = Math.abs(dx) * PKG_HALF[0] + Math.abs(dy) * PKG_HALF[1];
  agentOffset = Math.min(Math.max(agentOffset, packageOffset + PJ + extent + AC + AJ), ARENA - AJ);
  packageOffset = Math.min(packageOffset, agentOffset - AJ - AC - PJ - extent);
  return {
    packageStart: poseAround([-packageOffset * dx, -packageOffset * dy], PJ),
    packageGoal: poseAround([packageOffset * dx, packageOffset * dy], PJ, [goalRot, goalRot]),
    agentStart: [freeAgents ? FREE : around([-agentOffset * dx, -agentOffset * dy], AJ)],
  };
}

function rotation(degrees, ccw, freeAgents = false) {
  const target = rad(degrees) * (ccw ? 1 : -1);
  const side = ccw ? -1 : 1;
  const ax = PKG_HALF[0] - 0.05;
  const ay = PKG_HALF[1] + AGENT_RADIUS + 0.07;
  const pkg = poseAround([0, 0], 0.05);
  return {
    packageStart: pkg,
    packageGoal: { ...pkg, rot: [target, target] },
    agentStart: freeAgents
      ? [around([0, 0], 0.6)]
      : [around([ax, side * ay], 0.04), around([-ax, -side * ay], 0.04)],
  };
}

function obstacles([dx, dy], centers, o = {}) {
  const {
    packageRot = 0, goalRot = null, packageOffset = 0.5, goalOffset = 0.5, lateral = 0, startHalf = null,
    startRotHalf = 0, obstacleSize = DEFAULT_OBSTACLE_SIZE, obstacleJitter = 0.02, agentOffset = 0.93,
    agentHalf = [0.04, 0.04],
  } = o;
  const [sx, sy] = [-dy * lateral, dx * lateral];
  const goalYaw = goalRot ?? packageRot;
  return {
    packageStart: poseAround([-packageOffset * dx + sx, -packageOffset * dy + sy], startHalf ?? 0.03, [
      packageRot - startRotHalf, packageRot + startRotHalf,
    ]),
    packageGoal: poseAround([goalOffset * dx + sx, goalOffset * dy + sy], 0.03, [goalYaw, goalYaw]),
    agentStart: [around([-agentOffset * dx + sx, -agentOffset * dy + sy], agentHalf)],
    obstacles: centers.map((c) => around(c, obstacleJitter)),
    obstacleSize,
    agentsFollowPackage: startHalf !== null,
  };
}

const CARDINALS = ["e", "w", "n", "s"];
const PAIR_E = [[0, 0.45], [0, -0.45]];
const entries = (f) => Object.fromEntries(f());
export const layouts = {
  free: { packageStart: { ...FREE, rot: [0, 0] }, packageGoal: poseAround([0.5, 0], 0.03, [0, Math.PI]), agentStart: [FREE] },
  free_trans_only: { packageStart: { ...FREE, rot: [0, 0] }, packageGoal: { ...FREE, rot: [0, 0] }, agentStart: [FREE] },
  free_near: {
    packageStart: poseAround([0, 0], 0.4),
    packageGoal: poseAround([0, 0], 0.4, [0, Math.PI]),
    agentStart: [around([0, 0], 0.4)],
  },
  ...entries(() => Object.entries(DIRECTIONS).map(([n, d]) => [`translate_${n}`, translation(d)])),
  ...entries(() => CARDINALS.map((n) => [`translate_far_${n}`, translation(DIRECTIONS[n], { packageOffset: 0.6, agentOffset: 0.9 })])),
  ...entries(() => CARDINALS.map((n) => [`approach_${n}`, translation(DIRECTIONS[n], { freeAgents: true })])),
  ...entries(() => CARDINALS.flatMap((n) => [45, 90].flatMap((deg) => [true, false].map((ccw) => [
    `transrot_${n}_${ccw ? "ccw" : "cw"}_${deg}`, translation(DIRECTIONS[n], { goalRot: rad(deg) * (ccw ? 1 : -1) }),
  ])))),
  ...entries(() => [45, 90, 135].flatMap((deg) => [true, false].map((ccw) => [`rotate_${ccw ? "ccw" : "cw"}_${deg}`, rotation(deg, ccw)]))),
  ...entries(() => [45, 90, 135].flatMap((deg) => [true, false].map((ccw) => [
    `rotate_free_agents_${ccw ? "ccw" : "cw"}_${deg}`, rotation(deg, ccw, true),
  ]))),
  obstacles_two_e: obstacles([1, 0], PAIR_E),
  obstacles_two_e_wide: obstacles([1, 0], PAIR_E, {
    packageOffset: 0.625, startHalf: [0.075, 0.2], startRotHalf: Math.PI / 4, agentOffset: 0.93 + 0.125,
  }),
  obstacles_two_e_rot_90: obstacles([1, 0], PAIR_E, { goalRot: Math.PI / 2, goalOffset: 0.62 }),
  obstacles_two_n: obstacles([0, 1], [[0.45, 0], [-0.45, 0]], { packageRot: Math.PI / 2 }),
  single_obs_t: obstacles([1, 0], [[0, 0]], { packageOffset: 0.7, goalOffset: 0.7, startHalf: [0.03, 0.05] }),
  single_obs_tr: obstacles([1, 0], [[0, 0]], {
    packageRot: Math.PI / 2, goalRot: 0, packageOffset: 0.65, goalOffset: 0.65, startHalf: [0.03, 0.3], startRotHalf: Math.PI / 8,
  }),
  free_t: obstacles([1, 0], [], {
    packageRot: Math.PI / 2, goalOffset: 0.4, startHalf: [0.03, 0.3], startRotHalf: 0.15, agentOffset: 0.93 - 0.18, agentHalf: [0.04, 0.2],
  }),
  free_tr: obstacles([1, 0], [], { goalOffset: 0.3, startHalf: [0.03, 0.05], startRotHalf: Math.PI / 4 }),
  obstacles_gap_turn_n: obstacles([0, 1], [[-0.55, 0], [0.25, 0]], {
    goalRot: Math.PI / 2, packageOffset: 0.66, goalOffset: 0.66, lateral: 0.1, startHalf: [0.75, 0.15], startRotHalf: 0.6,
    obstacleSize: 0.1, obstacleJitter: 0.01,
  }),
  obstacles_gap_choice_n: obstacles([0, 1], [[-0.64, 0], [0.24, 0]], {
    goalRot: Math.PI / 2, packageOffset: 0.66, goalOffset: 0.66, lateral: -0.24, startHalf: [0.42, 0.1],
    obstacleSize: 0.1, obstacleJitter: 0.01,
  }),
};
// "default" is VMAS's default: each episode draws one of DEFAULT_LAYOUTS.
const DEFAULT_LAYOUTS = [
  "free", "translate_e", "translate_n", "translate_ne", "approach_w", "approach_s", "translate_far_e", "translate_far_w",
  "translate_far_n", "translate_far_s", "transrot_e_cw_45", "transrot_w_ccw_45", "transrot_n_cw_90", "transrot_s_ccw_90",
  "rotate_cw_45", "rotate_cw_90", "rotate_free_agents_cw_135",
];
layouts.default = DEFAULT_LAYOUTS;
export const defaults = { nAgents: 2, layout: "default" };

// ---------- geometry helpers ----------
const toFrame = (v, rot) => [Math.cos(rot) * v[0] + Math.sin(rot) * v[1], -Math.sin(rot) * v[0] + Math.cos(rot) * v[1]];
const sampleIn = (r, rand) => [r.x[0] + (r.x[1] - r.x[0]) * rand(), r.y[0] + (r.y[1] - r.y[0]) * rand()];
const outsideDist = (local, half) => Math.hypot(Math.max(local[0] - half[0], 0), Math.max(local[1] - half[1], 0));
const argmin = (xs) => xs.indexOf(Math.min(...xs));

// Moves `e` by `push`, cancelling velocity into it (Scenario._apply_push).
function applyPush(e, push) {
  const n = norm(push);
  if (n === 0) return;
  e.pos = add(e.pos, push);
  const normal = scale(push, 1 / Math.max(n, 1e-8));
  e.vel = sub(e.vel, scale(normal, Math.min(dot(e.vel, normal), 0)));
}

export function make({ nAgents = defaults.nAgents, layout = defaults.layout } = {}) {
  const names = layout === "default" ? DEFAULT_LAYOUTS : [layout];
  const set = names.map((n) => layouts[n]);
  if (set.some((l) => !l)) throw new Error(`unknown layout "${layout}"`);
  for (const l of set) {
    if (l.agentStart.length !== 1 && l.agentStart.length !== nAgents) {
      throw new Error(`layout "${layout}" needs ${l.agentStart.length} agents`);
    }
  }
  const nObstacles = Math.max(...set.map((l) => (l.obstacles ?? []).length));
  const obstacleSize = set.find((l) => l.obstacles?.length)?.obstacleSize ?? DEFAULT_OBSTACLE_SIZE;
  const obHalf = [obstacleSize / 2, obstacleSize / 2];

  const world = new World({
    substeps: 5, collisionForce: 500, linearFriction: 0.01, xSemidim: PLAY_SEMIDIM, ySemidim: PLAY_SEMIDIM,
  });
  for (let i = 0; i < nAgents; i++) {
    world.agents.push(agent(`agent_${i}`, { shape: sphere(AGENT_RADIUS), uMultiplier: 0.75 }));
  }
  const goal = landmark("goal", { collide: false, shape: box(PKG_L, PKG_W), color: [0.45, 0.95, 0.45] });
  const pkg = landmark("package", {
    movable: true, rotatable: true, mass: 15, angularFriction: 0.2, shape: box(PKG_L, PKG_W), color: RED,
  });
  const obs = [...Array(nObstacles)].map((_, i) =>
    landmark(`obstacle_${i}`, { shape: box(obstacleSize, obstacleSize), color: [0.25, 0.25, 0.25] }),
  );
  world.landmarks.push(goal, pkg, ...obs);

  const rotDist = () => {
    const d = pkg.rot - goal.rot;
    const w = Math.abs(Math.atan2(Math.sin(d), Math.cos(d)));
    return Math.min(w, Math.PI - w);
  };
  const onGoal = () => norm(sub(pkg.pos, goal.pos)) <= POS_TOL && rotDist() <= ROT_TOL;
  const potential = () => {
    const [pa, pb] = closestBoxBox(pkg, goal);
    const gap = Math.max(norm(sub(pa, pb)) - LINE_MIN_DIST, 0);
    const surf = world.agents.reduce((s, a) => s + outsideDist(toFrame(sub(a.pos, pkg.pos), pkg.rot).map(Math.abs), PKG_HALF), 0);
    return gap * TRANS_SHAPING + rotDist() * ROT_SHAPING + (surf / nAgents) * APPROACH_SHAPING;
  };

  // Minimum translation separating the package from an axis-aligned square obstacle (SAT).
  function packagePush(center) {
    const pAxes = [[Math.cos(pkg.rot), Math.sin(pkg.rot)], [-Math.sin(pkg.rot), Math.cos(pkg.rot)]];
    const axes = [[1, 0], [0, 1], ...pAxes];
    const offset = sub(pkg.pos, center);
    const cd = axes.map((ax) => dot(ax, offset));
    const overlap = axes.map((ax, k) =>
      pAxes.reduce((s, pa, j) => s + Math.abs(dot(ax, pa)) * PKG_HALF[j], 0) +
      Math.abs(ax[0]) * obHalf[0] + Math.abs(ax[1]) * obHalf[1] - Math.abs(cd[k]),
    );
    if (!overlap.every((o) => o > 0)) return [0, 0];
    const k = argmin(overlap);
    return scale(axes[k], (cd[k] >= 0 ? 1 : -1) * overlap[k]);
  }

  function spherePush(pos, r, center) {
    const o = sub(pos, center);
    const depth = [0, 1].map((k) => obHalf[k] - Math.abs(o[k]));
    if (depth.every((d) => d > 0)) {
      const k = argmin(depth);
      const p = [0, 0];
      p[k] = (o[k] >= 0 ? 1 : -1) * (depth[k] + r);
      return p;
    }
    const out = [0, 1].map((k) => Math.max(Math.abs(o[k]) - obHalf[k], 0) * Math.sign(o[k]));
    const od = norm(out);
    return od < r ? scale(out, Math.max(r - od, 0) / Math.max(od, 1e-8)) : [0, 0];
  }

  let active = obs.map(() => false);
  let shaping = 0;

  const samplePose = (e, r, rand) => {
    e.pos = sampleIn(r, rand);
    e.rot = r.rot[0] + (r.rot[1] - r.rot[0]) * rand();
    e.vel = [0, 0];
    e.angVel = 0;
  };

  // Whether an agent at p overlaps the package, an active obstacle or an earlier agent.
  const clearance = AGENT_RADIUS + SPAWN_MARGIN;
  const overlaps = (p, earlier) =>
    outsideDist(toFrame(sub(p, pkg.pos), pkg.rot).map(Math.abs), PKG_HALF) < clearance ||
    earlier.some((q) => norm(sub(p, q)) < 2 * clearance) ||
    obs.some((o, i) => active[i] && outsideDist(sub(p, o.pos).map(Math.abs), obHalf) < clearance);

  return {
    world,
    view: PLAY_SEMIDIM + 0.05,

    reset(rand) {
      const L = set[Math.floor(rand() * set.length)];
      samplePose(goal, L.packageGoal, rand);
      samplePose(pkg, L.packageStart, rand);
      const lobs = L.obstacles ?? [];
      active = obs.map((_, i) => i < lobs.length);
      obs.forEach((o, i) => (o.pos = active[i] ? sampleIn(lobs[i], rand) : [3 * PLAY_SEMIDIM, 3 * PLAY_SEMIDIM]));

      const start = L.packageStart;
      const follow = L.agentsFollowPackage
        ? sub(pkg.pos, [(start.x[0] + start.x[1]) / 2, (start.y[0] + start.y[1]) / 2])
        : [0, 0];
      const sample = (i) => add(sampleIn(L.agentStart[L.agentStart.length === 1 ? 0 : i], rand), follow);
      let ps = world.agents.map((_, i) => sample(i));
      // Best effort, as in VMAS: resample overlapping agents, keep the last sample.
      for (let k = 0; k < MAX_SPAWN_RESAMPLES; k++) {
        const bad = ps.map((p, i) => overlaps(p, ps.slice(0, i)));
        if (!bad.some(Boolean)) break;
        ps = ps.map((p, i) => (bad[i] ? sample(i) : p));
      }
      world.agents.forEach((a, i) => Object.assign(a, { pos: ps[i], vel: [0, 0], rot: 0, angVel: 0 }));

      pkg.onGoal = onGoal();
      shaping = potential();
    },

    // Pushes the package and agents out of obstacles, as VMAS's box contacts can let them tunnel in.
    postStep() {
      obs.forEach((o, i) => {
        if (!active[i]) return;
        applyPush(pkg, packagePush(o.pos));
        for (const a of world.agents) applyPush(a, spherePush(a.pos, AGENT_RADIUS, o.pos));
      });
    },

    rewards() {
      pkg.onGoal = onGoal();
      pkg.color = pkg.onGoal ? GREEN : RED;
      const s = potential();
      const rew = pkg.onGoal ? ON_GOAL_REWARD : shaping - s;
      shaping = s;
      return world.agents.map(() => rew);
    },

    observe(a) {
      const partners = world.agents.filter((b) => b !== a);
      const dr = pkg.rot - goal.rot;
      return [
        ...a.pos, ...a.vel,
        ...partners.flatMap((b) => sub(b.pos, a.pos)),
        ...sub(pkg.pos, goal.pos), ...sub(pkg.pos, a.pos), ...pkg.vel,
        Math.cos(dr), Math.sin(dr), pkg.angVel, pkg.onGoal ? 1 : 0, Math.cos(goal.rot), Math.sin(goal.rot),
        ...[a.pos, goal.pos, ...partners.map((b) => b.pos)].flatMap((p) => toFrame(sub(p, pkg.pos), pkg.rot)),
        Math.cos(pkg.rot), Math.sin(pkg.rot), Math.cos(2 * dr), Math.sin(2 * dr),
        ...obs.flatMap((o, i) => (active[i] ? [...sub(o.pos, a.pos), 1] : [0, 0, 0])),
      ];
    },

    done: () => false,
  };
}
