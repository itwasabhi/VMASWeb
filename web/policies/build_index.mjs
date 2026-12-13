// Writes index.json listing every policy artifact in this folder (run before serving/deploying).
import { readdirSync, readFileSync, writeFileSync } from "node:fs";

const dir = new URL(".", import.meta.url);
const index = readdirSync(dir)
  .filter((f) => f.endsWith(".json") && f !== "index.json")
  .map((file) => {
    const { scenario, name, layout, n_agents } = JSON.parse(readFileSync(new URL(file, dir)));
    return { file, scenario, name, n_agents, ...(layout && { layout }) };
  })
  .sort((a, b) => a.name.localeCompare(b.name));
writeFileSync(new URL("index.json", dir), JSON.stringify(index, null, 2) + "\n");
console.log(`index.json: ${index.length} policies`);
