// Single-environment JS port of the VMAS physics (vmas/simulator/core.py).
// Supports sphere and box shapes, holonomic agents, and lidar against spheres.

export const DRAG = 0.25;
export const COLLISION_FORCE = 100;
export const LINE_MIN_DIST = 4 / 6e2;
const CONTACT_MARGIN = 1e-3;

// ---------- small 2D vector helpers ----------
export const add = (a, b) => [a[0] + b[0], a[1] + b[1]];
export const sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
export const scale = (a, s) => [a[0] * s, a[1] * s];
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1];
export const norm = (a) => Math.hypot(a[0], a[1]);
const cross = (a, b) => a[0] * b[1] - a[1] * b[0];
const clamp = (x, lo, hi) => Math.min(Math.max(x, lo), hi);

// ---------- shapes ----------
export const sphere = (radius = 0.05) => ({
  type: "sphere",
  radius,
  circumRadius: radius,
  inertia: (m) => 0.5 * m * radius ** 2,
});
export const box = (length = 0.3, width = 0.1) => ({
  type: "box",
  length,
  width,
  circumRadius: Math.hypot(length / 2, width / 2),
  inertia: (m) => (m * (length ** 2 + width ** 2)) / 12,
});

// ---------- entities ----------
function entity(name, opts, defaults) {
  const e = {
    name,
    shape: sphere(),
    movable: false,
    rotatable: false,
    collide: true,
    mass: 1,
    maxSpeed: null,
    color: [0.25, 0.25, 0.25],
    collisionFilter: () => true,
    ...defaults,
    ...opts,
    pos: [0, 0],
    vel: [0, 0],
    rot: 0,
    angVel: 0,
  };
  e.collides = (other) => e.collide && e.collisionFilter(other);
  return e;
}

export const landmark = (name, opts = {}) => entity(name, opts, {});

export const agent = (name, opts = {}) =>
  entity(name, opts, {
    isAgent: true,
    movable: true,
    rotatable: true,
    color: [0.25, 0.25, 0.75],
    uRange: 1,
    uMultiplier: 1,
    lidar: null, // {nRays, maxRange, filter}
    u: [0, 0], // last action (after range/multiplier)
  });

// ---------- geometry (vmas/simulator/physics.py) ----------
function closestPointLine(linePos, lineRot, lineLength, p, limit = true) {
  const dir = [Math.cos(lineRot), Math.sin(lineRot)];
  const d = dot(sub(linePos, p), dir);
  const dist = limit ? Math.min(Math.abs(d), lineLength / 2) : Math.abs(d);
  return sub(linePos, scale(dir, Math.sign(d) * dist));
}

export function closestPointBox(b, p) {
  const v1 = [Math.cos(b.rot), Math.sin(b.rot)];
  const v2 = [Math.cos(b.rot + Math.PI / 2), Math.sin(b.rot + Math.PI / 2)];
  const { length: L, width: W } = b.shape;
  const sides = [
    [add(b.pos, scale(v1, L / 2)), b.rot + Math.PI / 2, W],
    [sub(b.pos, scale(v1, L / 2)), b.rot + Math.PI / 2, W],
    [add(b.pos, scale(v2, W / 2)), b.rot, L],
    [sub(b.pos, scale(v2, W / 2)), b.rot, L],
  ];
  let best = null;
  let bestD = Infinity;
  for (const [pos, rot, len] of sides) {
    const c = closestPointLine(pos, rot, len, p);
    const d = norm(sub(p, c));
    if (d < bestD) [best, bestD] = [c, d];
  }
  return best;
}

function innerPointBox(outside, surface, boxPos) {
  const v = sub(surface, outside);
  const vn = norm(v);
  if (vn === 0) return [surface, 0];
  const mag = dot(v, sub(boxPos, surface)) / vn;
  return [add(surface, scale(v, mag / vn)), Math.abs(mag)];
}

// ---------- world ----------
export class World {
  constructor({ dt = 0.1, substeps = 1, xSemidim = null, ySemidim = null } = {}) {
    Object.assign(this, { dt, substeps, xSemidim, ySemidim });
    this.agents = [];
    this.landmarks = [];
  }

  get entities() {
    return [...this.landmarks, ...this.agents];
  }

  // Same rules as World.collides in core.py.
  collides(a, b) {
    if (a === b || !a.collides(b) || !b.collides(a)) return false;
    if (!a.movable && !a.rotatable && !b.movable && !b.rotatable) return false;
    return norm(sub(a.pos, b.pos)) <= a.shape.circumRadius + b.shape.circumRadius;
  }

  // Soft penetration force; returns force on a (b gets the negative).
  constraintForce(posA, posB, distMin) {
    const delta = sub(posA, posB);
    const dist = norm(delta);
    if (dist < 1e-6 || dist > distMin) return [0, 0];
    const x = (distMin - dist) / CONTACT_MARGIN;
    const penetration = (Math.max(x, 0) + Math.log1p(Math.exp(-Math.abs(x)))) * CONTACT_MARGIN;
    return scale(delta, (COLLISION_FORCE * penetration) / dist);
  }

  step() {
    const ents = this.entities;
    const subDt = this.dt / this.substeps;
    for (let s = 0; s < this.substeps; s++) {
      const F = new Map(ents.map((e) => [e, [0, 0]]));
      const T = new Map(ents.map((e) => [e, 0]));
      const addF = (e, f, t = 0) => {
        if (e.movable) F.set(e, add(F.get(e), f));
        if (e.rotatable) T.set(e, T.get(e) + t);
      };
      for (const a of this.agents) addF(a, a.u);

      for (let i = 0; i < ents.length; i++) {
        for (let j = i + 1; j < ents.length; j++) {
          const [a, b] = [ents[i], ents[j]];
          if (!this.collides(a, b)) continue;
          const types = a.shape.type + "-" + b.shape.type;
          if (types === "sphere-sphere") {
            const f = this.constraintForce(a.pos, b.pos, a.shape.radius + b.shape.radius);
            addF(a, f);
            addF(b, scale(f, -1));
          } else if (types === "box-sphere" || types === "sphere-box") {
            const [bx, sp] = a.shape.type === "box" ? [a, b] : [b, a];
            const closest = closestPointBox(bx, sp.pos);
            const [inner, d] = innerPointBox(sp.pos, closest, bx.pos);
            const f = this.constraintForce(sp.pos, inner, sp.shape.radius + LINE_MIN_DIST + d);
            addF(sp, f);
            const fb = scale(f, -1);
            addF(bx, fb, cross(sub(closest, bx.pos), fb));
          }
        }
      }

      for (const e of ents) this.integrate(e, F.get(e), T.get(e), s === 0, subDt);
    }
  }

  // Semi-implicit Euler, as in World._integrate_state.
  integrate(e, force, torque, firstSubstep, subDt) {
    if (e.movable) {
      if (firstSubstep) e.vel = scale(e.vel, 1 - DRAG);
      e.vel = add(e.vel, scale(force, subDt / e.mass));
      if (e.maxSpeed !== null) {
        const n = norm(e.vel);
        if (n > e.maxSpeed) e.vel = scale(e.vel, e.maxSpeed / n);
      }
      const p = add(e.pos, scale(e.vel, subDt));
      if (this.xSemidim !== null) p[0] = clamp(p[0], -this.xSemidim, this.xSemidim);
      if (this.ySemidim !== null) p[1] = clamp(p[1], -this.ySemidim, this.ySemidim);
      e.pos = p;
    }
    if (e.rotatable) {
      if (firstSubstep) e.angVel *= 1 - DRAG;
      e.angVel += (torque / e.shape.inertia(e.mass)) * subDt;
      e.rot += e.angVel * subDt;
    }
  }

  // Set an agent's action as VMAS's env does: clamp to u_range, scale by u_multiplier.
  setAction(a, u) {
    a.u = u.map((x) => clamp(x, -a.uRange, a.uRange) * a.uMultiplier);
  }

  // Lidar distances (spheres only), angles linspace(0, 2pi, n+1)[:n] + rot.
  lidar(a) {
    const { nRays, maxRange, filter } = a.lidar;
    const out = [];
    for (let k = 0; k < nRays; k++) {
      const ang = (2 * Math.PI * k) / nRays + a.rot;
      const dir = [Math.cos(ang), Math.sin(ang)];
      let best = maxRange;
      for (const e of this.entities) {
        if (e === a || !filter(e)) continue;
        best = Math.min(best, raySphere(a.pos, dir, ang, maxRange, e));
      }
      out.push(best);
    }
    return out;
  }

  // Distance helpers used by scenarios.
  distance(a, b) {
    return norm(sub(a.pos, b.pos)) - a.shape.radius - b.shape.radius;
  }

  isOverlappingBoxSphere(bx, sp) {
    const c = closestPointBox(bx, sp.pos);
    return (
      norm(sub(sp.pos, bx.pos)) < norm(sub(bx.pos, c)) ||
      norm(sub(sp.pos, c)) < sp.shape.radius + LINE_MIN_DIST
    );
  }

  getState() {
    return this.entities.map((e) => ({ pos: e.pos, vel: e.vel, rot: e.rot, angVel: e.angVel }));
  }

  setState(state) {
    this.entities.forEach((e, i) => Object.assign(e, structuredClone(state[i])));
  }
}

function raySphere(origin, dir, ang, maxRange, s) {
  const linePos = add(origin, scale(dir, maxRange / 2));
  const closest = closestPointLine(linePos, ang, maxRange, s.pos, false);
  const dn = norm(sub(s.pos, closest));
  const a = s.shape.radius ** 2 - dn ** 2;
  const m = Math.sqrt(a > 0 ? a : 1e-8);
  const inFront = dot(sub(s.pos, origin), dir) > 0;
  if (!(dn < s.shape.radius && inFront)) return maxRange;
  return norm(sub(closest, origin)) - m;
}

// ---------- seeded RNG + random spawning (like ScenarioUtils.spawn_entities_randomly) ----------
export function rng(seed = Date.now()) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Returns a random point in bounds at least minDist from every point in `occupied` (mutated).
export function randomPos(rand, occupied, minDist, xb, yb) {
  for (let tries = 0; ; tries++) {
    const p = [xb[0] + rand() * (xb[1] - xb[0]), yb[0] + rand() * (yb[1] - yb[0])];
    if (tries > 1000 || occupied.every((q) => norm(sub(p, q)) > minDist)) {
      occupied.push(p);
      return p;
    }
  }
}

export function spawnRandomly(entities, rand, occupied, minDist, xb, yb) {
  for (const e of entities) {
    e.pos = randomPos(rand, occupied, minDist, xb, yb);
    e.vel = [0, 0];
    e.rot = 0;
    e.angVel = 0;
  }
}
