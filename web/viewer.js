// Simple DOM helper
const $ = (id) => document.getElementById(id);

// Elements
const img = $("img");
const stepSlider = $("step");
const stepLabel = $("stepLabel");
const metricsEl = $("metrics");
const runMeta = $("runMeta");
const promptEl = $("prompt");
const tokensEl = $("tokens");
const imgCaption = $("imgCaption");
const statusEl = $("status");

const jsonInput = $("jsonInput");
const folderInput = $("folderInput");
const urlInput = $("urlInput");
const loadUrlBtn = $("loadUrlBtn");

// State
let trace = null;
let resolveImage = (relPath) => null; // resolver set by loader mode
let currentBlobUrl = null;

// Status helper
function setStatus(msg, kind = "info") {
  statusEl.textContent = msg || "";
  statusEl.className = `mono tiny statusline ${kind}`;
}

// ========== Loaders ==========

// 1) JSON-only (metadata without images)
jsonInput.addEventListener("change", async (e) => {
  const f = e.target.files?.[0];
  if (!f) return;
  try {
    const txt = await f.text();
    const t = JSON.parse(txt);
    resolveImage = (_) => null; // no way to resolve local sibling images from a single file
    setupTrace(t);
    setStatus("Loaded JSON. Images not available from file upload. Use “Load Folder” (pick out/runX) or “Load via URL”.", "warn");
  } catch (err) {
    console.error(err);
    setStatus("Failed to parse JSON file.", "error");
  }
});

// 2) Folder loader (best for offline local viewing)
folderInput.addEventListener("change", async (e) => {
  const files = Array.from(e.target.files || []);
  if (!files.length) return;

  // Build a map of relativePath -> File and also keep a list of keys
  const fileMap = new Map();
  const keys = [];
  for (const f of files) {
    const rel = f.webkitRelativePath || f.name;
    fileMap.set(rel, f);
    keys.push(rel);
    if (rel.startsWith("./")) {
      const trimmed = rel.slice(2);
      if (!fileMap.has(trimmed)) {
        fileMap.set(trimmed, f);
        keys.push(trimmed);
      }
    }
  }

  // Find trace.json to anchor relative paths
  const traces = files.filter((f) => f.name.toLowerCase() === "trace.json");
  if (!traces.length) {
    setStatus("No trace.json found in the selected folder. Select the run folder (e.g., out/run_cpu).", "error");
    return;
  }
  if (traces.length > 1) {
    setStatus(
      `Found ${traces.length} trace.json files; using the first one: ${traces[0].webkitRelativePath || traces[0].name}`,
      "warn"
    );
  }
  const tf = traces[0];

  try {
    const txt = await tf.text();
    const t = JSON.parse(txt);

    // Base directory that contains trace.json inside the selection
    // Examples:
    // - If you selected out/run_cpu, tf.webkitRelativePath ~ "trace.json" -> baseDir ""
    // - If you selected out, tf.webkitRelativePath ~ "run_cpu/trace.json" -> baseDir "run_cpu/"
    const traceRel = tf.webkitRelativePath || tf.name;
    const baseDir = traceRel.includes("/") ? traceRel.slice(0, traceRel.lastIndexOf("/") + 1) : "";

    // Resolver attempts:
    // 1) baseDir + relPath
    // 2) relPath as-is
    // 3) filename fallback (search by tail name)
    resolveImage = (relPath) => {
      const normalized = relPath.replace(/^\.?\//, "");
      const candidates = [baseDir + normalized, normalized];
      for (const c of candidates) {
        const hit = fileMap.get(c);
        if (hit) return URL.createObjectURL(hit);
      }
      const fname = normalized.split("/").pop();
      for (const k of keys) {
        if (k.endsWith("/" + fname) || k === fname) {
          const f = fileMap.get(k);
          if (f) return URL.createObjectURL(f);
        }
      }
      return null;
    };

    setupTrace(t);

    // Probe first image to confirm resolution works
    const first = t.per_step?.[0]?.image;
    const probe = first ? resolveImage(first) : null;
    if (!probe) {
      setStatus(
        `Loaded from folder, but couldn’t resolve image path "${first}". Try selecting the run folder itself (e.g., out/run_cpu) instead of its parent.`,
        "warn"
      );
    } else {
      setStatus("Loaded from folder. Images resolved locally.", "ok");
      try {
        URL.revokeObjectURL(probe);
      } catch {}
    }
  } catch (err) {
    console.error(err);
    setStatus("Failed to read trace.json from the selected folder.", "error");
  }
});

// 3) URL loader (works when served over HTTP)
loadUrlBtn.addEventListener("click", async () => {
  const url = urlInput.value.trim();
  if (!url) {
    setStatus('Enter a URL to trace.json (example: /out/run_cpu/trace.json) and click Load.', "warn");
    return;
  }
  try {
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const t = await resp.json();

    // Base URL for relative images (folder of the trace.json)
    const base = new URL(".", new URL(url, window.location.href)).toString();
    resolveImage = (relPath) => new URL(relPath.replace(/^\.?\//, ""), base).href;

    setupTrace(t);
    setStatus(`Loaded via URL. Base: ${base}`, "ok");
  } catch (err) {
    console.error(err);
    setStatus("Failed to fetch trace.json. Are you serving files over HTTP? Try: python3 -m http.server -d . 8000", "error");
  }
});

// ========== Trace/UI ==========

function setupTrace(t) {
  trace = t;
  stepSlider.max = String(t.per_step.length - 1);
  stepSlider.value = "0";
  stepLabel.textContent = "0";
  runMeta.innerHTML = [
    `model: ${t.model}`,
    t.sampler ? `sampler: ${t.sampler}` : null,
    `device: ${t.device}`,
    `size: ${t.width}x${t.height}`,
    `steps: ${t.steps}`,
    `cfg: ${t.cfg}`,
    `seed: ${t.seed}`,
    `elapsed: ${t.elapsed_sec}s`,
  ]
    .filter(Boolean)
    .join("<br>");
  promptEl.textContent = `prompt: "${t.prompt}"\nnegative: "${t.negative_prompt || ""}"`;
  const toks = (t.tokenization?.tokens || []).join(" | ");
  tokensEl.textContent = `tokens: [${toks}]`;
  renderStep(0);
}

stepSlider.addEventListener("input", (e) => {
  const i = Number(e.target.value);
  stepLabel.textContent = String(i);
  renderStep(i);
});

function renderStep(i) {
  if (!trace || !trace.per_step?.length) return;
  const s = trace.per_step[i];

  // Revoke previous blob URL to avoid memory leaks
  if (currentBlobUrl && currentBlobUrl.startsWith("blob:")) {
    try {
      URL.revokeObjectURL(currentBlobUrl);
    } catch {}
    currentBlobUrl = null;
  }

  const url = resolveImage(s.image);
  if (!url) {
    img.removeAttribute("src");
    imgCaption.textContent = `step ${s.index}/${trace.per_step.length - 1}  |  t=${s.timestep}  |  (image unavailable; check folder selection)`;
  } else {
    img.src = url;
    currentBlobUrl = url;
    imgCaption.textContent = `step ${s.index}/${trace.per_step.length - 1}  |  t=${s.timestep}`;
  }

  // Metrics
  metricsEl.innerHTML = "";
  const lines = [
    ["timestep", s.timestep],
    ["latents_norm", fmt(s.latents_norm)],
    ["noise_uncond_norm", fmt(s.noise_uncond_norm)],
    ["noise_text_norm", fmt(s.noise_text_norm)],
    ["noise_guided_norm", fmt(s.noise_guided_norm)],
    ["delta(|eps_text - eps_uncond|)_L1", fmt(s.delta_ut_l1)],
  ];

  if (s.image_mean != null) lines.push(["image_mean", fmt(s.image_mean)]);
  if (s.image_min != null) lines.push(["image_min", fmt(s.image_min)]);
  if (s.image_max != null) lines.push(["image_max", fmt(s.image_max)]);

  for (const [k, v] of lines) {
    const li = document.createElement("li");
    li.textContent = `${k}: ${v}`;
    metricsEl.appendChild(li);
  }
}

// Helpers
function fmt(x) {
  return typeof x === "number" ? x.toFixed(4) : String(x);
}