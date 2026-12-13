// Scenario registry. A scenario's make({nAgents, layout}) returns
// {world, reset(rand), rewards() -> number[], observe(agent) -> number[], done() -> bool,
//  postStep?(), view?}. Scenarios with layouts export `layouts` (name -> spec) and `defaults`.
import * as navigation from "./navigation.js";
import * as transport from "./transport.js";
import * as rendezvous from "./rendezvous.js";
import * as multi_agent_push from "./multi_agent_push.js";

export const scenarios = { navigation, transport, rendezvous, multi_agent_push };

// What the page offers: each preset fixes the scenario, its layout and the number of agents.
// Policies are listed under the preset they were trained on (same scenario, layout, n_agents).
const rendezvous2 = (layout, name) => ({ group: "Rendezvous", name, scenario: "rendezvous", layout, nAgents: 2 });
const push2 = (layout, name) => ({ group: "Multi-agent push", name, scenario: "multi_agent_push", layout, nAgents: 2 });
export const presets = [
  { group: "Navigation", name: "4 agents", scenario: "navigation", nAgents: 4 },
  { group: "Transport", name: "4 agents", scenario: "transport", nAgents: 4 },
  rendezvous2("square", "Square"),
  rendezvous2("triangle", "Triangle"),
  rendezvous2("circle", "Circle"),
  rendezvous2("hexagon", "Hexagon"),
  rendezvous2("double_square", "Double square"),
  rendezvous2("line", "Line"),
  rendezvous2("square_walled", "Square, walled"),
  rendezvous2("line_walled", "Line, walled"),
  rendezvous2("square_chamber", "Chamber"),
  rendezvous2("box_scatter", "Box scatter"),
  push2("default", "Mixed (VMAS default)"),
  push2("translate_e", "Translate east"),
  push2("rotate_cw_90", "Rotate 90° clockwise"),
  push2("transrot_n_cw_90", "Translate north + rotate"),
  push2("obstacles_two_e", "Two obstacles"),
  push2("single_obs_tr", "Single obstacle"),
  push2("obstacles_gap_turn_n", "Gap, turn to fit"),
];
