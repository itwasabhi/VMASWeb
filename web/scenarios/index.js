// Scenario registry. A scenario's make({nAgents}) returns
// {world, reset(rand), rewards() -> number[], observe(agent) -> number[], done() -> bool}.
import * as navigation from "./navigation.js";
import * as transport from "./transport.js";

export const scenarios = { navigation, transport };
