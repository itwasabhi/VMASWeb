// Port of vmas/scenarios/rendezvous.py (default kwargs except `layout`).
import { World, agent, landmark, sphere, box, norm, sub } from "../sim.js";

const AGENT_RADIUS = 0.08;
const LANDMARK_RADIUS = 0.25;
const MIN_SPAWN_DIST = 2 * AGENT_RADIUS + 0.02;
const COHESION_OFFSET = 0.1;
const MAX_SPAWN_RESAMPLES = 10;
const COLORS = [
  [0.25, 0.25, 0.75], [0.75, 0.25, 0.25], [0.25, 0.75, 0.25],
  [1, 0.5, 0], [0.97, 0.51, 0.75], [0.6, 0.31, 0.64],
];

// ---------- layouts (LAYOUTS in rendezvous.py) ----------
const region = (x, y) => ({ x, y });
const wall = (pos, length, orientation = 0, width = 0.1) => ({ pos, length, width, orientation });
const ring = (n, r) => [...Array(n)].map((_, i) => [r * Math.sin((2 * Math.PI * i) / n), r * Math.cos((2 * Math.PI * i) / n)]);
const square = (h) => [[h, h], [h, -h], [-h, -h], [-h, h]];
const line = (x, n) => [...Array(n)].map((_, i) => [x, -1 + (2 * i) / (n - 1)]);
const enclosure = (h) => [
  wall([-h, 0], 2 * h, Math.PI / 2), wall([h, 0], 2 * h, Math.PI / 2), wall([0, -h], 2 * h), wall([0, h], 2 * h),
];
const CENTER = region([-0.65, 0.65], [-0.65, 0.65]);
const TRI = Math.sqrt(3) / 4;
const BOTTOM = region([-0.65, 0.65], [-0.9, -0.15]);

// spawn: one entry shared by all agents, or one per agent; an entry is a list of candidate regions.
export const layouts = {
  square: { landmarks: square(0.75), spawn: [[CENTER]] },
  double_square: { landmarks: [...square(0.75), ...square(1.5)], spawn: [[region([-0.55, 0.55], [-0.55, 0.55])]] },
  triangle: { landmarks: [[0, TRI], [-0.5, -TRI], [0.5, -TRI]], spawn: [[CENTER]] },
  hexagon: { landmarks: ring(6, 1.25 * Math.SQRT2), spawn: [[CENTER]] },
  circle: { landmarks: ring(8, 1), spawn: [[CENTER]] },
  line: { landmarks: line(0.5, 4), spawn: [[region([-0.2, -0.2], [0, 0])], [region([0.2, 0.2], [0, 0])]] },
  square_walled: { landmarks: square(0.75), walls: [...enclosure(1), wall([0, 0], 1.2)], spawn: [[BOTTOM]] },
  line_walled: { landmarks: line(0.5, 4), walls: [...enclosure(1), wall([0, 0], 1.2)], spawn: [[BOTTOM]] },
  square_chamber: {
    landmarks: [[0.7, -0.2], [-0.7, -0.2], [0.7, -0.75], [-0.7, -0.75]],
    walls: [...enclosure(1), wall([-0.65, 0.1], 0.7), wall([0.65, 0.1], 0.7)],
    spawn: [[region([-0.85, 0.85], [0.25, 0.85])]],
  },
  box_scatter: {
    landmarks: [[0.9, 0.9], [-0.9, 0.9], [0.9, -0.9], [-0.9, -0.9], [1.8, 0], [-1.8, 0], [0, 1.8], [0, -1.8], [1.8, 1.8]],
    walls: [
      wall([-1.2, 0.7], 1, Math.PI / 2), wall([-1.2, -0.7], 1, Math.PI / 2),
      wall([1.2, 0.7], 1, Math.PI / 2), wall([1.2, -0.7], 1, Math.PI / 2),
      wall([0.7, 1.2], 1), wall([-0.7, 1.2], 1), wall([0.7, -1.2], 1), wall([-0.7, -1.2], 1),
      wall([0.9, 0.6], 0.6), wall([0, -1.5], 0.6),
    ],
    spawn: [[region([-2, 2], [-2, 2])]],
  },
};
export const defaults = { nAgents: 2, layout: "square" };

// Mean squashed distance of agents to their centroid.
function cohesionCost(ps, centroid) {
  return ps.reduce((s, p) => s + Math.tanh(Math.abs(norm(sub(p, centroid)) - COHESION_OFFSET)), 0) / ps.length;
}

export function make({ nAgents = defaults.nAgents, layout = defaults.layout } = {}) {
  const L = layouts[layout];
  if (!L) throw new Error(`unknown layout "${layout}"`);
  if (nAgents < 2) throw new Error("rendezvous needs at least 2 agents");
  if (L.spawn.length !== 1 && L.spawn.length !== nAgents) {
    throw new Error(`layout "${layout}" needs ${L.spawn.length} agents`);
  }
  const world = new World({ collisionForce: 25 });
  for (let i = 0; i < nAgents; i++) {
    world.agents.push(
      agent(`agent_${i}`, { shape: sphere(AGENT_RADIUS), color: COLORS[i % COLORS.length], mass: 0.5, fRange: 1 }),
    );
  }
  const marks = L.landmarks.map((p, i) => {
    const lm = landmark(`landmark_${i}`, { collide: false, shape: sphere(LANDMARK_RADIUS), color: [0.45, 0.95, 0.45] });
    lm.pos = [...p];
    return lm;
  });
  const walls = (L.walls ?? []).map((w, i) => {
    const e = landmark(`wall_${i}`, { shape: box(w.length, w.width), color: [0.15, 0.15, 0.15] });
    e.pos = [...w.pos];
    e.rot = w.orientation;
    return e;
  });
  world.landmarks.push(...marks, ...walls);

  // Visible extent: landmarks, walls and spawn regions, plus a margin.
  const extent = Math.max(
    ...L.landmarks.map((p) => Math.max(...p.map(Math.abs)) + LANDMARK_RADIUS),
    ...(L.walls ?? []).map((w) => Math.max(...w.pos.map(Math.abs)) + w.length / 2),
    ...L.spawn.flat().map((r) => Math.max(...r.x.map(Math.abs), ...r.y.map(Math.abs)) + AGENT_RADIUS),
  );

  return {
    world,
    view: Math.max(1.3, extent + 0.1),

    reset(rand) {
      const entries = L.spawn.length === 1 ? Array(nAgents).fill(L.spawn[0]) : L.spawn;
      const shared = Math.floor(rand() * entries[0].length);
      const placed = [];
      for (const regions of entries) {
        const r = regions[L.spawn.length === 1 ? shared : Math.floor(rand() * regions.length)];
        const sample = () => [r.x[0] + (r.x[1] - r.x[0]) * rand(), r.y[0] + (r.y[1] - r.y[0]) * rand()];
        const nearest = (p) => placed.reduce((b, q) => (norm(sub(p, q)) < b[0] ? [norm(sub(p, q)), q] : b), [Infinity, null]);
        let p = sample();
        for (let k = 0; k < MAX_SPAWN_RESAMPLES && nearest(p)[0] < MIN_SPAWN_DIST; k++) p = sample();
        const [d, q] = nearest(p);
        if (d < MIN_SPAWN_DIST) {
          const dir = d < 1e-6 ? [1, 0] : sub(p, q).map((x) => x / d);
          p = [q[0] + dir[0] * MIN_SPAWN_DIST, q[1] + dir[1] * MIN_SPAWN_DIST];
        }
        placed.push(p);
      }
      world.agents.forEach((a, i) => Object.assign(a, { pos: placed[i], vel: [0, 0], rot: 0, angVel: 0 }));
    },

    // reward_to_share_landmark: agents close together, their centroid close to a landmark.
    rewards() {
      const ps = world.agents.map((a) => a.pos);
      const c = [0, 1].map((k) => ps.reduce((s, p) => s + p[k], 0) / ps.length);
      const toLandmark = Math.min(...marks.map((m) => norm(sub(m.pos, c))));
      const rew = -cohesionCost(ps, c) - Math.tanh(toLandmark);
      return world.agents.map(() => rew);
    },

    observe(a) {
      const partners = world.agents.filter((b) => b !== a);
      return [
        ...a.pos, ...a.vel,
        ...marks.flatMap((m) => sub(m.pos, a.pos)),
        ...partners.flatMap((b) => sub(b.pos, a.pos)),
      ];
    },

    done: () => false,
  };
}
