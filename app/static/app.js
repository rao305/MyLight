// MyLight offline replay viewer (no build step).
const $ = (id) => document.getElementById(id);
let rows = [];
let current = 0;
let timer = null;
let replay = null;
let lastObservedGreen = false;

async function getJSON(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(url + " -> " + res.status);
  return res.json();
}

function label(ans) {
  return ans.abstained ? "UNKNOWN (abstain)" : ans.color;
}

function colourClass(ans) {
  return ans.abstained ? "unknown" : ans.color.toLowerCase();
}

function chime() {
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  const osc = ctx.createOscillator();
  osc.frequency.value = 880;
  osc.connect(ctx.destination);
  osc.start();
  osc.stop(ctx.currentTime + 0.15);
}

function renderFrame(i) {
  const r = rows[i];
  if (!r) return;
  current = i;
  $("slider").value = i;
  $("frame-label").textContent = `frame ${i + 1}/${rows.length}  t=${r.timestamp.toFixed(1)}s  movement ${r.movement}`;
  $("frame").src = `/api/replays/${replay}/frames/${r.index}/image`;
  for (const [key, ans] of [["a", r.baseline_a], ["b", r.baseline_b], ["m", r.mylight]]) {
    const el = $(key + "-answer");
    el.textContent = label(ans);
    el.className = "answer " + colourClass(ans);
    let reason = ans.reason || "";
    if (key === "m" && ans.temporal_state) reason = ans.temporal_state + " | " + reason;
    $(key + "-reason").textContent = reason;
  }
  const ego = r.ego_lane;
  if (ego) {
    $("ego-movement").textContent = "auto -> " + ego.inferred_movement;
    const b = ego.lane_bounds;
    const bounds = b ? "left " + b.left.length + " pts, right " + b.right.length + " pts" : "no lane bounds";
    const why = ego.abstention_reason ? " | abstained: " + ego.abstention_reason : "";
    $("ego-detail").textContent =
      "confidence " + ego.confidence.toFixed(2) + " | " + ego.lane_position_hint + " | " + bounds + why;
  } else {
    $("ego-movement").textContent = "manual: " + r.movement;
    $("ego-detail").textContent = "movement set by the user";
  }
  const lat = r.latency_ms;
  const max = Math.max(...Object.values(lat), 1);
  $("latency").innerHTML = Object.entries(lat)
    .map(([k, v]) => `<div class="bar"><span>${k}</span><i style="width:${(100 * v) / max}%"></i><b>${v.toFixed(1)}</b></div>`)
    .join("");
  $("signals").querySelector("tbody").innerHTML = r.signals
    .map((s) => `<tr class="${s.governing ? "gov" : ""}"><td>${s.track_id}</td><td class="${s.color.toLowerCase()}">${s.color}</td><td>${s.shape} / ${s.direction}</td><td>${s.temporal_state}</td><td>${s.association_score ?? "-"}</td><td>${s.governing ? "yes" : ""}</td></tr>`)
    .join("");
  const observedGreen = r.mylight.observed_green === true;
  if ($("chime").checked && observedGreen && !lastObservedGreen) chime();
  lastObservedGreen = observedGreen;
}

async function loadReplay(name) {
  replay = name;
  const data = await getJSON(`/api/replays/${name}/frames?limit=1000`);
  rows = data.frames;
  $("slider").max = Math.max(rows.length - 1, 0);
  const tl = await getJSON(`/api/replays/${name}/timeline`);
  $("timeline").innerHTML = tl.answers
    .map((a) => `<li data-i="${a.index}">t=${a.timestamp.toFixed(1)}s: MyLight ${a.mylight} (Baseline A ${a.baseline_a}) - ${a.reason}</li>`)
    .join("");
  $("timeline").querySelectorAll("li").forEach((li) => li.addEventListener("click", () => renderFrame(Number(li.dataset.i))));
  lastObservedGreen = false;
  renderFrame(0);
}

async function runReplay() {
  const input = $("replay-input").value.trim();
  if (!input) return;
  const movement = $("movement").value;
  const name = "replay_" + movement + "_" + Date.now();
  const res = await fetch("/api/replays", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ input, movement, name }),
  });
  if (!res.ok) {
    $("ego-detail").textContent = "replay failed (" + res.status + ")";
    return;
  }
  await init();
  $("replay").value = name;
  await loadReplay(name);
}

async function init() {
  $("disclaimer").textContent = (await getJSON("/api/disclaimer")).text;
  const choices = await getJSON("/api/movements");
  $("movement").innerHTML = choices.movements
    .map((m) => '<option value="' + m + '"' + (m === "unknown" ? " selected" : "") + '>' + (m === "auto" ? "auto (infer ego lane)" : m) + "</option>")
    .join("");
  $("run-replay").onclick = () => runReplay().catch((err) => { $("ego-detail").textContent = err.message; });
  const list = await getJSON("/api/replays");
  $("replay").innerHTML = list.map((r) => `<option value="${r.name}">${r.name} (${r.frames} frames)</option>`).join("");
  $("replay").addEventListener("change", (e) => loadReplay(e.target.value));
  $("slider").addEventListener("input", (e) => renderFrame(Number(e.target.value)));
  $("play").addEventListener("click", () => {
    if (timer) {
      clearInterval(timer);
      timer = null;
      $("play").textContent = "Play";
      return;
    }
    $("play").textContent = "Pause";
    timer = setInterval(() => renderFrame((current + 1) % Math.max(rows.length, 1)), 500);
  });
  if (list.length) await loadReplay(list[0].name);
}

init().catch((err) => {
  document.body.insertAdjacentHTML("beforeend", `<p class="error">${err.message}</p>`);
});
