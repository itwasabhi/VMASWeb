// Ways to produce agent actions: an ONNX policy artifact, the keyboard, or random.
/* global ort */ // onnxruntime-web, loaded from CDN in index.html

// Load an artifact from a URL or an uploaded File and return {artifact, act(obs)}.
export async function loadPolicy(src) {
  const text = typeof src === "string" ? await (await fetch(src)).text() : await src.text();
  const artifact = JSON.parse(text);
  if (artifact.format !== "vmasweb-1") throw new Error("Not a VMASWeb artifact (format != vmasweb-1)");
  const bytes = Uint8Array.from(atob(artifact.onnx), (c) => c.charCodeAt(0));
  const session = await ort.InferenceSession.create(bytes);

  // obs: number[n_agents][obs_dim] -> actions: number[n_agents][act_dim]
  async function act(obs) {
    const input = new ort.Tensor("float32", Float32Array.from(obs.flat()), [obs.length, artifact.obs_dim]);
    const { action } = await session.run({ obs: input });
    const out = Array.from(action.data);
    return obs.map((_, i) => out.slice(i * artifact.act_dim, (i + 1) * artifact.act_dim));
  }
  return { artifact, act };
}

// Arrow keys / WASD -> action in [-uRange, uRange]^2.
const keys = new Set();
addEventListener("keydown", (e) => keys.add(e.key));
addEventListener("keyup", (e) => keys.delete(e.key));
const held = (...ks) => (ks.some((k) => keys.has(k)) ? 1 : 0);

export function keyboardAction(uRange) {
  const x = held("ArrowRight", "d") - held("ArrowLeft", "a");
  const y = held("ArrowUp", "w") - held("ArrowDown", "s");
  return [x * uRange, y * uRange];
}

export const randomAction = (uRange) => [0, 0].map(() => (Math.random() * 2 - 1) * uRange);
