// Port of vmas/scenarios/navigation.py (default kwargs).
import { World, agent, landmark, sphere, norm, sub, spawnRandomly, randomPos } from "../sim.js";

const COLORS = [
  [0.22, 0.49, 0.72], [1.0, 0.5, 0], [0.3, 0.69, 0.29], [0.97, 0.51, 0.75],
  [0.6, 0.31, 0.64], [0.89, 0.1, 0.11], [0.87, 0.87, 0],
];
const AGENT_RADIUS = 0.1;
const LIDAR_RANGE = 0.35;
const N_RAYS = 12;
const FINAL_REWARD = 0.01;
const COLLISION_PENALTY = -1;
const MIN_COLLISION_DIST = 0.005;

export function make({ nAgents = 4 } = {}) {
  const world = new World({ substeps: 2 });
  for (let i = 0; i < nAgents; i++) {
    const color = COLORS[i % COLORS.length];
    const a = agent(`agent_${i}`, {
      shape: sphere(AGENT_RADIUS),
      color,
      lidar: { nRays: N_RAYS, maxRange: LIDAR_RANGE, filter: (e) => e.isAgent },
    });
    a.goal = landmark(`goal ${i}`, { collide: false, color });
    world.agents.push(a);
    world.landmarks.push(a.goal);
  }
  const dist = (a) => norm(sub(a.pos, a.goal.pos));

  return {
    world,

    reset(rand) {
      const b = [-1, 1];
      const minDist = AGENT_RADIUS * 2 + 0.05;
      const occupied = [];
      spawnRandomly(world.agents, rand, occupied, minDist, b, b);
      for (const a of world.agents) {
        a.goal.pos = randomPos(rand, occupied, minDist, b, b);
        a.posShaping = dist(a);
      }
    },

    // Rewards for all agents (shared positional reward).
    rewards() {
      let posRew = 0;
      for (const a of world.agents) {
        const d = dist(a);
        a.onGoal = d < a.goal.shape.radius;
        posRew += a.posShaping - d;
        a.posShaping = d;
      }
      const final = world.agents.every((a) => a.onGoal) ? FINAL_REWARD : 0;
      const coll = world.agents.map(() => 0);
      world.agents.forEach((a, i) =>
        world.agents.forEach((b, j) => {
          if (i <= j || !world.collides(a, b)) return;
          if (world.distance(a, b) <= MIN_COLLISION_DIST) {
            coll[i] += COLLISION_PENALTY;
            coll[j] += COLLISION_PENALTY;
          }
        }),
      );
      return coll.map((c) => posRew + final + c);
    },

    observe(a) {
      const lidar = world.lidar(a).map((d) => LIDAR_RANGE - d);
      return [...a.pos, ...a.vel, ...sub(a.pos, a.goal.pos), ...lidar];
    },

    done() {
      return world.agents.every((a) => dist(a) < a.shape.radius);
    },
  };
}
