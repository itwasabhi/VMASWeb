// Scenario registry. A scenario's make({nAgents, layout}) returns
// {world, reset(rand), rewards() -> number[], observe(agent) -> number[], done() -> bool,
//  postStep?(), view?}. Scenarios with layouts export `layouts` (name -> spec) and `defaults`.
import * as navigation from "./navigation.js";
import * as transport from "./transport.js";
import * as rendezvous from "./rendezvous.js";
import * as multi_agent_push from "./multi_agent_push.js";

export const scenarios = { navigation, transport, rendezvous, multi_agent_push };
