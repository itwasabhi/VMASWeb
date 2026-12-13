// Ways to produce agent actions: an ONNX policy artifact, the keyboard, or random.
/* global ort */ // onnxruntime-web, loaded from CDN in index.html

// Load an artifact from a URL or an uploaded File and return {artifact, act(obs), reset()}.
// Recurrent artifacts list their state tensors in `artifact.state` ([{name, shape}]): they start
// at zeros, each step's `next_<name>` output is fed back in, and reset() zeroes them again.
export async function loadPolicy(src) {
  const text = typeof src === "string" ? await (await fetch(src)).text() : await src.text();
  const artifact = JSON.parse(text);
  if (artifact.format !== "vmasweb-1") throw new Error("Not a VMASWeb artifact (format != vmasweb-1)");
  const bytes = Uint8Array.from(atob(artifact.onnx), (c) => c.charCodeAt(0));
  const session = await ort.InferenceSession.create(bytes);

  const specs = artifact.state ?? [];
  const zeros = ({ shape }) => new ort.Tensor("float32", new Float32Array(shape.reduce((a, b) => a * b, 1)), shape);
  let state, epoch = 0;
  function reset() {
    state = Object.fromEntries(specs.map((s) => [s.name, zeros(s)]));
    epoch++; // drop the result of a step still running when reset was called
  }
  reset();

  // obs: number[n_agents][obs_dim] -> actions: number[n_agents][act_dim]
  async function act(obs) {
    const input = new ort.Tensor("float32", Float32Array.from(obs.flat()), [obs.length, artifact.obs_dim]);
    const e = epoch;
    const out = await session.run({ obs: input, ...state });
    if (e === epoch) state = Object.fromEntries(specs.map((s) => [s.name, out["next_" + s.name]]));
    const action = Array.from(out.action.data);
    return obs.map((_, i) => action.slice(i * artifact.act_dim, (i + 1) * artifact.act_dim));
  }
  return { artifact, act, reset };
}

// Key schemes by physical key (KeyboardEvent.code), so Caps Lock and non-QWERTY layouts work.
export const SCHEMES = {
  wasd: { up: "KeyW", down: "KeyS", left: "KeyA", right: "KeyD" },
  arrows: { up: "ArrowUp", down: "ArrowDown", left: "ArrowLeft", right: "ArrowRight" },
};
export const inScheme = (code, scheme) => Object.values(SCHEMES[scheme]).includes(code);

const keys = new Set();
addEventListener("keydown", (e) => keys.add(e.code));
addEventListener("keyup", (e) => keys.delete(e.code));
addEventListener("blur", () => keys.clear()); // no stuck keys after switching windows

// Held keys of the given schemes -> action in [-uRange, uRange]^2.
export function keyboardAction(uRange, schemes) {
  const held = (dir) => (schemes.some((s) => keys.has(SCHEMES[s][dir])) ? 1 : 0);
  return [(held("right") - held("left")) * uRange, (held("up") - held("down")) * uRange];
}

export const randomAction = (uRange) => [0, 0].map(() => (Math.random() * 2 - 1) * uRange);
