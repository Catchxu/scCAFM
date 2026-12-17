// Fifth screen, second half: the benchmark scores of the paper as lights on the far shore. The axes are those of the paper (Fig. 5a, S5a, 5e, S1a); Fig. 4a has none, so each of its axes frames the scores it shows.
import * as THREE from "three";
import { annotation, perturb, chip } from "../data/paper.json";
import { still } from "./theme.js";
import { loop } from "./pace.js";
import { riverUnit } from "./river.js";
import { COLUMNS, shoreVertex, shoreFragment } from "./shore.glsl.js";

const $ = (id) => document.getElementById(id);
const quay = $("quay"), river = $("water"), canvas = $("shore-canvas"), marks = $("shore-marks"), tabs = [...document.querySelectorAll(".score-tabs button")], measures = $("measures"), what = $("score-what"), key = $("methods");

// ---------- scores ----------
const COLOURS = { // one colour per method on all tasks
  scCAFM: "#ffc45a", scGPT: "#5fb8ff", Geneformer: "#62e0a4", GeneCompass: "#b68bff", scFoundation: "#ff86b4", Seurat: "#ff7a55", GEARS: "#dfe2f5",
  CeSpGRN: "#b4e85c", LocCSN: "#f2f0e4", DeepSEM: "#f07fe0", GENIE3: "#45d6d2",
};
const first = (list) => ["scCAFM", ...[...new Set(list)].filter((m) => m !== "scCAFM").sort((a, b) => a.localeCompare(b))];
const sets = { Fig5a: ["Human blood", [0.5, 0.8, 0.1]], FigS5a: ["Human pancreas", [0.4, 1, 0.2]], Fig5e: ["Tumor myeloid cells, held-out cancers", [0, 0.8, 0.2]] }; // name; axis from, to, step
const TASKS = [
  { says: "How well the links each method finds agree with ChIP-seq.", measures: [["AUPRC", "AUPRC"], ["Precision", "EP"]], digits: 2, methods: first(chip.map((r) => r.method)),
    groups: [["hESC", "Human embryonic stem cells"], ["mESC", "Mouse embryonic stem cells"], ["mDC", "Mouse dendritic cells"]].map(([k, name]) => ({ name, axis: () => [0, 0.5, 0.1], score: (m, e) => chip.find((r) => r.method === m && r.metric === e)[k] })) },
  { says: "Predicted against measured change in expression, as Pearson correlation, for perturbations left out of training. The axes are zoomed in to the range of the scores.", measures: [["Top 20 genes", 0], ["Top 50", 1], ["Top 100", 2]], digits: 3, methods: first(perturb.map((r) => r.model)),
    groups: [["Norman", "Norman, K562 cells", [[0.6, 0.75, 0.05], [0.6, 0.75, 0.05], [0.6, 0.75, 0.05]]], ["Replogle", "Replogle, RPE1 cells", [[0.47, 0.53, 0.02], [0.53, 0.59, 0.02], [0.58, 0.64, 0.02]]]].map(([k, name, axes]) => ({ name, axis: (e) => axes[e], score: (m, e) => perturb.find((r) => r.model === m && r.metric === "Pearson Delta" && r.data === k).v[e] })) },
  { says: "How well each method names cell types. The tumor comparison has no Seurat result. Each axis has its own range.", measures: [["Accuracy", "acc"], ["Macro F1", "f1"]], digits: 2, methods: first(annotation.flatMap((s) => s.rows.map((r) => r.method))),
    groups: annotation.map((s) => ({ name: sets[s.sheet][0], axis: () => sets[s.sheet][1], score: (m, e) => s.rows.find((r) => r.method === m)?.[e] })) },
];

// ---------- light ----------
const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, alpha: true }); renderer.outputColorSpace = THREE.LinearSRGBColorSpace; renderer.setClearColor(0, 0);
let sharpness = Math.min(devicePixelRatio, 2);
const speck = new THREE.DataTexture(Uint8Array.from({ length: 256 * 256 * 4 }, () => Math.random() * 256), 256, 256); speck.wrapS = speck.wrapT = THREE.RepeatWrapping; speck.minFilter = speck.magFilter = THREE.LinearFilter; speck.needsUpdate = true;
const vectors = () => ({ value: Array.from({ length: COLUMNS }, () => new THREE.Vector4()) });
const U = { uSize: { value: new THREE.Vector2() }, uRatio: { value: 1 }, uT: { value: 0 }, uRow: { value: 1 }, uLine: { value: 1 }, uTop: { value: 0 }, uNear: { value: 0 }, uUnit: { value: 30 }, uCol: vectors(), uTint: vectors(), uNoise: { value: speck } };
const scene = new THREE.Scene(), camera = new THREE.Camera(), sheet = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({ uniforms: U, vertexShader: shoreVertex, fragmentShader: shoreFragment, blending: THREE.NoBlending, depthTest: false })); sheet.frustumCulled = false; scene.add(sheet);

// ---------- columns ----------
const SCALE = 36; // room for the numbers of an axis
let task = 0, measure = 0, columns = [], scales = [], W = 0, H = 0, high = 1, held = null, risen = false, sinking = 0;
const spell = (s) => s.toFixed(Math.max(TASKS[task].digits, (String(s).split(".")[1] ?? "").length)); // as many digits as the paper gives
const size = (c) => { const [lo, hi] = c.group.axis(TASKS[task].measures[measure][1]); return Math.max(1.5, ((c.s - lo) / (hi - lo)) * high); };
function build() { // places, names and numbers of one task
  const T = TASKS[task], small = matchMedia("(max-width: 1100px)").matches, gutter = parseFloat(getComputedStyle(quay).getPropertyValue("--edge")), g = T.groups.length, share = (W - 2 * gutter) / (small ? 1 : g), row = small ? H / g : H, line = small ? row - 74 : H - Math.max(150, H * 0.24);
  high = small ? line - 46 : Math.min(line - 300, 420); U.uRow.value = row; U.uLine.value = line;
  const pitch = Math.min(small ? Math.max(64, W * 0.105) : 76, (share - SCALE - (small ? 0 : 30)) / T.methods.length); columns = []; scales = []; marks.replaceChildren();
  T.groups.forEach((group, i) => {
    const methods = T.methods.filter((m) => group.score(m, T.measures[0][1]) !== undefined), centre = gutter + share * (small ? 0.5 : i + 0.5) + SCALE / 2, base = small ? i * row + line : line;
    const scale = document.createElement("div"); scale.className = "scale"; scale.style.cssText = `left:${centre - (methods.length * pitch) / 2 - 4}px;top:${base - high}px;width:${methods.length * pitch + 4}px;height:${high}px`; marks.append(scale); scales.push([group, scale]);
    methods.forEach((m, k) => { const n = document.createElement("span"); if (m === "scCAFM") n.className = "ours"; marks.append(n); columns.push({ m, group, n, x: centre + (k - (methods.length - 1) / 2) * pitch, base, row: small ? i : 0, half: pitch * 0.17, h: 0, v: 0, late: k * 0.05 + i * 0.12, tint: new THREE.Color(COLOURS[m]).convertLinearToSRGB(), strength: 1 }); });
    const p = document.createElement("p"); p.textContent = group.name; p.style.cssText = `left:${centre}px;top:${base + (small ? 30 : 92)}px;max-width:${share - 20}px`; marks.append(p);
  });
  score();
}
function score() {
  const T = TASKS[task], e = T.measures[measure][1];
  columns.forEach((c) => { c.s = c.group.score(c.m, e); c.n.textContent = spell(c.s); });
  scales.forEach(([group, el]) => {
    const [lo, hi, step] = group.axis(e), n = Math.round((hi - lo) / step), places = step < 0.1 ? 2 : 1;
    el.replaceChildren(...Array.from({ length: n + 1 }, (_, i) => { const t = document.createElement("i"); t.style.bottom = `${(i / n) * 100}%`; t.textContent = (lo + i * step).toFixed(places); return t; }));
  });
  canvas.setAttribute("aria-label", `${tabs[task].textContent}, ${T.measures[measure][0]}. ` + T.groups.map((g) => `${g.name}: ${columns.filter((c) => c.group === g).map((c) => `${c.m} ${spell(c.s)}`).join(", ")}.`).join(" "));
}
// A measure chosen while the old lights go down is applied when the new task is built.
function words() {
  const T = TASKS[task]; what.textContent = T.says; tabs.forEach((b, i) => b.setAttribute("aria-pressed", String(i === task)));
  measures.replaceChildren(...T.measures.map(([name], i) => { const b = document.createElement("button"); b.type = "button"; b.textContent = name; b.setAttribute("aria-pressed", String(i === measure)); b.addEventListener("click", () => { measure = i; [...measures.children].forEach((x, k) => x.setAttribute("aria-pressed", String(k === i))); if (sinking <= 0) score(); wake(); }); return b; }));
  key.replaceChildren(...T.methods.map((m) => { const li = document.createElement("li"), b = document.createElement("button"); b.type = "button"; b.style.setProperty("--c", COLOURS[m]); b.append(document.createElement("i"), m); b.setAttribute("aria-pressed", "false");
    b.addEventListener("pointerenter", (e) => e.pointerType === "mouse" && hold(m)); b.addEventListener("pointerleave", (e) => e.pointerType === "mouse" && hold(null));
    b.addEventListener("focus", () => b.matches(":focus-visible") && hold(m)); b.addEventListener("blur", () => hold(null)); b.addEventListener("pointerup", (e) => e.pointerType !== "mouse" && hold(held === m ? null : m)); li.append(b); return li; }));
}
function hold(m) { held = m; [...key.children].forEach((li, i) => li.firstChild.setAttribute("aria-pressed", String(TASKS[task].methods[i] === m))); wake(); }
function choose(t) { if (t === task) return; task = t; measure = 0; held = null; words(); sinking = still ? 0.001 : 0.38; wake(); } // the old lights go down before the new ones rise

// ---------- time ----------
let visible = false;
function frame(dt) {
  U.uT.value += dt; U.uUnit.value = riverUnit() * 1.25; // a little nearer than the river's near edge
  if (sinking > 0 && (sinking -= dt) <= 0) build();
  for (let i = 0; i < COLUMNS; i++) {
    const c = columns[i]; if (!c) { U.uCol.value[i].set(0, 0, 0, 0); continue; }
    const to = sinking > 0 || !risen ? 0 : size(c);
    if (still) c.h = to;
    else if (sinking > 0) c.h *= Math.exp(-dt * 13);
    else if (risen && (c.late -= dt) <= 0) { c.v += ((to - c.h) * 46 - c.v * 11.5) * dt; c.h = Math.max(0, c.h + c.v * dt); }
    c.strength += ((held && held !== c.m ? 0.16 : 1) - c.strength) * (still ? 1 : 1 - Math.exp(-dt * 9));
    U.uCol.value[i].set(c.x, c.h, c.half, c.row); U.uTint.value[i].set(c.tint.r, c.tint.g, c.tint.b, c.strength);
    c.n.style.transform = `translate(${c.x.toFixed(1)}px, ${(c.base - c.h - 9).toFixed(1)}px) translate(-50%, -100%)`; c.n.style.opacity = (to ? Math.min(1, c.h / to) : 0) * (0.25 + 0.75 * c.strength);
  }
  renderer.render(scene, camera); if (still && sinking <= 0) run.stop();
}
const run = loop(frame, () => { sharpness = Math.max(0.75, sharpness * 0.75); resize(); });
function wake() { if (visible) run.start(); }
// The canvas reaches up to the river and comes in over the river's last stretch, so that the two are one water.
function reach() {
  const narrow = matchMedia("(max-width: 1240px)").matches, ramp = narrow ? 56 : river.clientHeight * 0.16, up = Math.round(quay.getBoundingClientRect().top - river.getBoundingClientRect().bottom + ramp);
  if (up === U.uTop.value && U.uSize.value.x === W && U.uSize.value.y === H + up) return;
  canvas.style.top = `${-up}px`; canvas.style.height = `${H + up}px`; canvas.style.setProperty("--ramp", `${ramp}px`);
  renderer.setSize(W, H + up, false); U.uSize.value.set(W, H + up); U.uTop.value = up; U.uNear.value = narrow ? 0.15 : 0;
  renderer.render(scene, camera); wake(); // resizing empties the canvas, so it is drawn again at once
}
function resize() {
  W = quay.clientWidth; H = quay.clientHeight; renderer.setPixelRatio(sharpness); U.uRatio.value = renderer.getPixelRatio(); U.uSize.value.set(0, 0); reach();
  build(); if (risen) columns.forEach((c) => { c.h = size(c); c.late = 0; }); wake();
}
tabs.forEach((b, i) => b.addEventListener("click", () => choose(i)));
document.fonts.ready.then(() => {
  words(); resize(); new ResizeObserver(resize).observe(quay); renderer.compileAsync(scene, camera);
  const moved = new ResizeObserver(reach); moved.observe(river); moved.observe(document.querySelector(".score-text")); // the words above the rows can take more or fewer lines
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; visible ? wake() : run.stop(); }).observe(canvas);
  const arrive = new IntersectionObserver(([e]) => { if (e.isIntersecting) { arrive.disconnect(); risen = true; wake(); } }, { threshold: 0.4 }); arrive.observe(quay);
});
