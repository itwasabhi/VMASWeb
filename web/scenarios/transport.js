// Port of vmas/scenarios/transport.py (default kwargs, one package).
import { World, agent, landmark, sphere, box, norm, sub, spawnRandomly } from "../sim.js";

const AGENT_RADIUS = 0.03;
const SEMIDIM = 1;
const SHAPING = 100;
const PKG = 0.15;
const RED = [0.75, 0.25, 0.25];
const GREEN = [0.25, 0.75, 0.25];

export function make({ nAgents = 4 } = {}) {
  const bound = SEMIDIM + 2 * AGENT_RADIUS + PKG;
  const world = new World({ xSemidim: bound, ySemidim: bound });
  for (let i = 0; i < nAgents; i++) {
    world.agents.push(agent(`agent_${i}`, { shape: sphere(AGENT_RADIUS), uMultiplier: 0.6 }));
  }
  const goal = landmark("goal", { collide: false, shape: sphere(0.15), color: [0.45, 0.95, 0.45] });
  const pkg = landmark("package 0", { movable: true, mass: 50, shape: box(PKG, PKG), color: RED });
  world.landmarks.push(goal, pkg);

  const updateOnGoal = () => {
    pkg.onGoal = world.isOverlappingBoxSphere(pkg, goal);
    pkg.color = pkg.onGoal ? GREEN : RED;
  };

  return {
    world,

    reset(rand) {
      const b = [-SEMIDIM, SEMIDIM];
      const occupied = [];
      spawnRandomly(world.agents, rand, occupied, AGENT_RADIUS * 2, b, b);
      const minDist = pkg.shape.circumRadius + goal.shape.radius + 0.01;
      spawnRandomly([goal, pkg], rand, occupied, minDist, b, b);
      updateOnGoal();
      pkg.shaping = norm(sub(pkg.pos, goal.pos)) * SHAPING;
    },

    rewards() {
      updateOnGoal();
      const shaping = norm(sub(pkg.pos, goal.pos)) * SHAPING;
      const rew = pkg.onGoal ? 0 : pkg.shaping - shaping;
      pkg.shaping = shaping;
      return world.agents.map(() => rew);
    },

    observe(a) {
      return [
        ...a.pos, ...a.vel,
        ...sub(pkg.pos, goal.pos), ...sub(pkg.pos, a.pos), ...pkg.vel, pkg.onGoal ? 1 : 0,
      ];
    },

    done() {
      return pkg.onGoal;
    },
  };
}
