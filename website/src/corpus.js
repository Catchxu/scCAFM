// Fourth screen: the pretraining cells as sand in glass jars. One grain is 2,000 cells; jars share one depth, so the area of sand is the count.
import * as THREE from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { corpus } from "../data/paper.json";
import { still } from "./theme.js";
import { loop } from "./pace.js";
import { JARS, wallVertex, wallFragment, shelfVertex, shelfFragment, grainVertex, grainFragment, faceVertex, faceFragment } from "./sand.glsl.js";

const $ = (id) => document.getElementById(id);
const section = $("corpus"), room = $("room"), canvas = $("sand"), tags = $("jar-tags"), told = $("jar-told"), tabs = [...section.querySelectorAll(".corpus-tabs button")];
const GRAIN = 2000, DEPTH = 0.55, WALL = 0.10, HEAD = 0.28, SHELF = 0.15;
const mix = (a, b, t) => a + (b - a) * t, clamp = (t, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, t)), ease = (t) => ((t = clamp(t)), t * t * (3 - 2 * t));
const noise = (x, k) => Math.sin(x * 2.1 + k) * 0.5 + Math.sin(x * 4.7 + k * 2.3) * 0.3 + Math.sin(x * 9.1 + k * 3.1) * 0.2;

// ---------- counts ----------
const NAMES = { normal: "Normal", "10x 3' transcription profiling": "10x 3′, version not given", "10x 5' transcription profiling": "10x 5′, version not given" };
const nice = (s) => NAMES[s] ?? (s[0].match(/[a-z]/) && !/^(sci|in)[-D]/.test(s) ? s[0].toUpperCase() + s.slice(1) : s).replaceAll("'", "′");
const VIEWS = ["tissue", "disease", "platform"].map((key) => {
  const { human, mouse } = corpus[key], all = [...new Set([...Object.keys(human), ...Object.keys(mouse)])].map((k) => ({ name: nice(k), human: human[k] ?? 0, mouse: mouse[k] ?? 0 }));
  all.forEach((c) => (c.total = c.human + c.mouse)); all.sort((a, b) => b.total - a.total);
  const sum = all.reduce((s, c) => s + c.total, 0);
  return { key, sum, big: all.filter((c) => c.total > sum * 0.01), small: all.filter((c) => c.total <= sum * 0.01), word: { tissue: "tissues", disease: "diseases", platform: "platforms" }[key] };
});
const TOTAL = VIEWS[0].sum, grains = (n) => (n ? Math.max(1, Math.round(n / GRAIN)) : 0);
const spell = (n) => (n >= 1e6 ? `${(n / 1e6).toFixed(1)} million` : n.toLocaleString("en-US"));

// ---------- where the jars stand ----------
const WIDE = { area: 28.5, high: 4.6, width: 17.3, gap: 0.36, pitch: 1.22, vial: [0.19, 1.42, 0.275], rows: [0], up: 5.1, down: 0.95, size: 1.85, cap: 3.3, sun: [-3.2, -0.3, 1.5], roomy: 1.75 };
const TALL = { area: 12.6, high: 2.9, width: 4.9, gap: 0.1, pitch: 1.12, vial: [0.155, 0.86, 0.252], rows: [0, -2.62, -4.42], up: 3.4, down: 5.3, size: 1.95, cap: 99, sun: [-2.6, -1.4, 0.85], roomy: 2.1 };
let S = null;
function arrange(view) { // jars of one view, and the place of every grain in them
  const step = Math.sqrt((S.area / (TOTAL / GRAIN)) * 0.98), jars = [], top = view.big[0].total, W1 = (S.area * top) / TOTAL / S.high;
  const jar = (c, w, inner, h, row) => ({ c, w, inner, h, row, x: 0 });
  const big = view.big.map((c) => { const k = Math.sqrt(c.total / top), w = W1 * k; return jar(c, w + WALL, w, S.high * k + HEAD, 0); });
  const small = view.small.map((c) => jar(c, S.vial[0] + 0.04, S.vial[0], S.vial[1], S.rows.length - 1)); small.forEach((j) => (j.vial = true));
  const place = (list, pitchOf, centre) => { const total = list.reduce((s, j) => s + pitchOf(j), 0); let x = centre - total / 2; for (const j of list) { const p = pitchOf(j); j.x = x + p / 2; x += p; } return total; };
  const least = view.big.length < 4 ? S.roomy : S.pitch, pitch = (j) => (j.vial ? S.vial[2] : Math.max(j.w + S.gap, least));
  if (S.rows.length === 1) { // rising from left to right, which leaves the upper left to the words
    const line = [...small.reverse(), ...big.reverse()], extra = 0.35, total = line.reduce((s, j) => s + pitch(j), 0) + extra; let x = -total / 2;
    line.forEach((j, i) => { if (i === small.length) x += extra; const p = pitch(j); j.x = x + p / 2; x += p; }); jars.push(...line);
  } else {
    const first = [], second = []; let used = 0;
    for (const j of big) { if (!second.length && used + pitch(j) <= S.width) { first.push(j); used += pitch(j); } else { second.push(j); j.row = 1; } }
    for (const row of [first, second, small]) { place(row, pitch, 0); jars.push(...row); }
  }
  const places = { human: [], mouse: [] };
  jars.forEach((j, id) => {
    j.y = S.rows[j.row]; j.id = id;
    const nh = grains(j.c.human), nm = grains(j.c.mouse), n = nh + nm, cols = Math.max(1, Math.floor(j.inner / step)), dx = j.inner / cols, dy = (step * step) / dx, spots = [];
    const heap = j.vial ? 0.25 : 1, wave = Math.min(0.16, j.h * 0.06) * heap;
    for (let r = 0; r < n / cols + 20; r++) for (let c = 0; c < cols; c++) {
      const x = (c + 0.5 + (r % 2 ? 0.25 : -0.25)) * dx - j.inner / 2 + (Math.random() - 0.5) * dx * 0.5, y = (r + 0.5) * dy + (Math.random() - 0.5) * dy * 0.5;
      spots.push([x, y, y - wave * (Math.cos((x / j.inner) * Math.PI * 1.15) * 0.9 + 0.35 * noise(x, id)), y - wave * 1.5 * noise(x * 0.8, id + 4)]);
    }
    spots.sort((a, b) => a[2] - b[2]); spots.length = n;
    spots.sort((a, b) => a[3] - b[3]); // human below, mouse above
    const tall = spots.reduce((m, s) => Math.max(m, s[1]), 0.01);
    spots.forEach(([x, y], i) => {
      const mouse = i >= nh, layer = 0.5 + 0.5 * Math.sin(y * 11 + 2.2 * noise(x * 0.9, id + 1) + (mouse ? 1.5 : 0)), skin = y > tall - 4 * step;
      (mouse ? places.mouse : places.human).push({ x: j.x + x, y: j.y + y + 0.03, z: skin ? mix(0.1, DEPTH, Math.random()) : DEPTH + 0.02 - Math.random() * 0.1, tone: clamp(0.18 + 0.64 * layer + (Math.random() - 0.5) * 0.3), up: y / S.high, id, jx: j.x, jt: j.y + j.h });
    });
  });
  return { jars, places };
}

// ---------- glass ----------
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true }); renderer.toneMapping = THREE.NoToneMapping;
let sharpness = Math.min(devicePixelRatio, 2);
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(16, 1, 1, 200);
const J = { uJar: { value: Array.from({ length: JARS }, () => new THREE.Vector4()) }, uFloors: { value: new THREE.Vector3() }, uRows: { value: 1 }, uSun: { value: new THREE.Vector3() } };
const G = { uT: { value: 0 }, uPour: { value: 1 }, uScale: { value: 1 }, uSize: { value: 0.06 }, uPeak: { value: 3 }, uFocus: { value: -1 }, uCap: { value: 99 } };
scene.add(new THREE.Mesh(new THREE.PlaneGeometry(90, 60), new THREE.ShaderMaterial({ uniforms: J, vertexShader: wallVertex, fragmentShader: wallFragment })));
{ // what the glass reflects
  const box = new THREE.Scene(), add = (w, h, d, x, y, z, c, k) => { const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), new THREE.MeshBasicMaterial({ color: new THREE.Color(c).multiplyScalar(k), side: THREE.DoubleSide })); m.position.set(x, y, z); box.add(m); };
  box.add(new THREE.Mesh(new THREE.SphereGeometry(40, 32, 24), new THREE.MeshBasicMaterial({ color: "#b9aede", side: THREE.BackSide })));
  add(1, 12, 8, -18, 8, 12, "#fff0d4", 8); add(1, 12, 8, -18, 8, 1, "#fff0d4", 6); add(14, 1, 6, 4, 20, 12, "#e9e6ff", 4); add(60, 1, 60, 0, -16, 0, "#8b76b8", 1);
  scene.environment = new THREE.PMREMGenerator(renderer).fromScene(box, 0.015).texture;
}
const glass = new THREE.MeshPhysicalMaterial({ color: "#ffffff", transmission: 1, roughness: 0.02, ior: 1.3, thickness: 0.25, dispersion: 2, envMapIntensity: 0.9, attenuationColor: new THREE.Color("#e8e4ff"), attenuationDistance: 8, depthWrite: false });
const line = new THREE.MeshBasicMaterial({ color: "#ffffff", transparent: true, opacity: 0.9, depthWrite: false }), faint = new THREE.MeshBasicMaterial({ color: "#ffffff", transparent: true, opacity: 0.4, depthWrite: false });
const face = new THREE.ShaderMaterial({ uniforms: J, vertexShader: faceVertex, fragmentShader: faceFragment, transparent: true, depthWrite: false });
const shelves = new THREE.Group(); scene.add(shelves);

function ring(w, h) { const r = 0.07, p = []; [[1, 1, 0], [-1, 1, 1], [-1, -1, 2], [1, -1, 3]].forEach(([x, y, q]) => { for (let k = 0; k <= 4; k++) { const a = (q + k / 4) * Math.PI / 2; p.push(new THREE.Vector2(x * (w / 2 - r) + r * Math.cos(a), h / 2 + y * (h / 2 - r) + r * Math.sin(a))); } }); return p; }
function glassware(set) { // all jars of a view in four draws, one group per shelf so that each grows from its own floor
  const group = new THREE.Group();
  S.rows.forEach((y, row) => {
    const jars = set.jars.filter((j) => j.row === row); if (!jars.length) return;
    const solid = [], front = [], back = [], faces = [];
    for (const j of jars) {
      const p = ring(j.w, j.h), g = new THREE.ExtrudeGeometry(new THREE.Shape(p), { depth: DEPTH - 0.06, bevelEnabled: true, bevelThickness: 0.03, bevelSize: 0.03, bevelOffset: -0.03, bevelSegments: 3, curveSegments: 1 });
      g.translate(j.x, 0, 0.13); solid.push(g);
      for (const [z, r, to] of [[DEPTH + 0.10, j.vial ? 0.008 : 0.011, front], [0.12, 0.007, back]]) {
        const path = new THREE.CurvePath(), q = p.map((v) => new THREE.Vector3(v.x + j.x, v.y, z)); q.forEach((v, i) => path.add(new THREE.LineCurve3(v, q[(i + 1) % q.length])));
        to.push(new THREE.TubeGeometry(path, 180, r, 5, true));
      }
      const f = new THREE.PlaneGeometry(j.w, j.h), n = f.attributes.position.count, at = new Float32Array(n * 2), half = new Float32Array(n * 2);
      for (let i = 0; i < n; i++) { at[i * 2] = f.attributes.position.getX(i); at[i * 2 + 1] = f.attributes.position.getY(i); half[i * 2] = j.w / 2; half[i * 2 + 1] = j.h / 2; }
      f.setAttribute("aFace", new THREE.BufferAttribute(at, 2)); f.setAttribute("aHalf", new THREE.BufferAttribute(half, 2)); f.translate(j.x, j.h / 2, DEPTH + 0.105); faces.push(f);
    }
    const shelf = new THREE.Group(); shelf.position.y = y + 0.002;
    [[solid, glass, 0], [back, faint, 1], [faces, face, 4], [front, line, 5]].forEach(([list, material, order]) => { const m = new THREE.Mesh(mergeGeometries(list), material); m.renderOrder = order; shelf.add(m); list.forEach((g) => g.dispose()); });
    group.add(shelf);
  });
  return group;
}
const grow = (group, k) => { group.visible = k > 0.004; group.children.forEach((g) => (g.scale.y = Math.max(k, 0.004))); };

// ---------- sand ----------
let sand = null, sets = [], view = 0, wares = null, leaving = null, clock = 0, started = false, next = -1, hovered = -1;
const LENGTH = { pour: 3.6, move: 2.9 };
function fill(from, to) { // from = null for the first pour
  const g = sand.geometry, A = g.attributes; let i = 0;
  for (const kind of ["human", "mouse"]) {
    const old = from?.places[kind], fresh = to.places[kind], n = sand.userData[kind];
    if (old) old.sort((a, b) => a.x - b.x); fresh.sort((a, b) => a.x - b.x);
    for (let k = 0; k < n; k++, i++) {
      const b = fresh[Math.min(k, fresh.length - 1)], a = old ? old[Math.min(k, old.length - 1)] : { x: b.jx + (Math.random() - 0.5) * 0.07, y: b.jt + 3.6 + Math.random() * 0.8, z: b.z, up: 0 };
      A.aFrom.setXYZ(i, a.x, a.y, a.z); A.aTo.setXYZ(i, b.x, b.y, b.z); A.aTone.setXYZ(i, kind === "mouse" ? 1 : 0, b.tone, Math.random());
      const share = (b.y - to.jars[b.id].y) / to.jars[b.id].h;
      A.aWhen.setXYZW(i, old ? 0.55 * (1 - a.up) + 0.85 * b.up + Math.random() * 0.25 : 0.2 + share * 1.9 + Math.random() * 0.12, b.id, old ? +(k < old.length) : 0, +(k < fresh.length));
      if (!old) A.aWhen.setZ(i, +(k < fresh.length));
    }
  }
  for (const k in A) A[k].needsUpdate = true;
}
function rebuild(layout) { // a new layout (first time, or phone to desktop): everything in place for the current view
  S = layout; sets = VIEWS.map(arrange);
  if (sand) { scene.remove(sand); sand.geometry.dispose(); }
  const most = (kind) => Math.max(...sets.map((s) => s.places[kind].length)), human = most("human"), mouse = most("mouse"), n = human + mouse, g = new THREE.BufferGeometry();
  for (const [name, size] of [["position", 3], ["aFrom", 3], ["aTo", 3], ["aTone", 3], ["aWhen", 4]]) g.setAttribute(name, new THREE.BufferAttribute(new Float32Array(n * size), size));
  sand = new THREE.Points(g, new THREE.ShaderMaterial({ uniforms: G, vertexShader: grainVertex, fragmentShader: grainFragment, transparent: true })); sand.frustumCulled = false; sand.renderOrder = 2; sand.userData = { human, mouse }; scene.add(sand);
  for (const w of [wares, leaving]) if (w) { scene.remove(w); w.traverse((m) => m.geometry?.dispose()); }
  leaving = null; wares = glassware(sets[view]); scene.add(wares);
  shelves.clear(); S.rows.forEach((y) => { const m = new THREE.Mesh(new THREE.BoxGeometry(60, SHELF, DEPTH + 0.35), new THREE.ShaderMaterial({ uniforms: { ...J, uDepth: { value: DEPTH } }, vertexShader: shelfVertex, fragmentShader: shelfFragment })); m.position.set(0, y - SHELF / 2, (DEPTH + 0.35) / 2); shelves.add(m); });
  J.uFloors.value.set(S.rows[0], S.rows[1] ?? -99, S.rows[2] ?? -99); J.uRows.value = S.rows.length; J.uSun.value.set(...S.sun);
  G.uSize.value = Math.sqrt(S.area / (TOTAL / GRAIN)) * S.size; G.uPeak.value = S.high * 0.62; G.uPour.value = 1; G.uCap.value = S.cap;
  fill(null, sets[view]); clock = started ? LENGTH.pour : 0; label();
}
function pour(to) {
  if (to === view && next < 0) return;
  tabs.forEach((b, i) => b.setAttribute("aria-pressed", String(i === to)));
  if (started && clock < (G.uPour.value ? LENGTH.pour : LENGTH.move)) { next = to; return; } // after the sand has settled
  next = -1; if (to === view) return;
  const from = sets[view]; view = to; hovered = -1;
  fill(from, sets[view]); G.uPour.value = 0; clock = still ? LENGTH.move : 0;
  if (leaving) { scene.remove(leaving); leaving.traverse((m) => m.geometry?.dispose()); }
  leaving = wares; wares = glassware(sets[view]); scene.add(wares); label(); wake();
}

// ---------- words ----------
if (matchMedia("(hover: none)").matches) $("jar-how").textContent = "Tap";
let buttons = [];
function label() {
  const { jars } = sets[view], V = VIEWS[view];
  tags.classList.remove("settled");
  buttons = jars.map((j) => {
    const b = document.createElement("button"); b.type = "button"; b.setAttribute("aria-label", `${j.c.name}: ${spell(j.c.total)} cells`);
    if (!j.vial) { const s = document.createElement("span"), n = document.createElement("b"); n.textContent = (j.c.total / 1e6).toFixed(1) + "M"; s.append(j.c.name, n); if (!j.c.name.includes(" ")) s.style.whiteSpace = "nowrap"; b.append(s); }
    b.addEventListener("pointerenter", (e) => e.pointerType === "mouse" && focus(j.id)); b.addEventListener("pointerleave", (e) => e.pointerType === "mouse" && focus(-1));
    b.addEventListener("focus", () => b.matches(":focus-visible") && focus(j.id)); b.addEventListener("blur", () => focus(-1));
    b.addEventListener("pointerup", (e) => e.pointerType !== "mouse" && focus(hovered === j.id ? -1 : j.id));
    return b;
  });
  const rest = document.createElement("p"); rest.textContent = `${V.small.length} more ${V.word}`;
  tags.replaceChildren(...buttons, rest); tell(); if (W) placeLabels();
}
function tell() {
  const c = hovered < 0 ? null : sets[view].jars[hovered].c, dot = (kind, n) => { const s = document.createElement("span"); s.className = kind; s.textContent = `${spell(n)} ${kind}`; return s; };
  const sum = (k) => VIEWS[0].big.concat(VIEWS[0].small).reduce((s, x) => s + x[k], 0), name = document.createElement("strong");
  name.textContent = c ? c.name : "All cells"; const h = c ? c.human : sum("human"), m = c ? c.mouse : sum("mouse");
  told.replaceChildren(name, ...(h ? [dot("human", h)] : []), ...(m ? [dot("mouse", m)] : []));
}
function focus(id) { if (id === hovered) return; hovered = id; G.uFocus.value = id; tell(); wake(); }

// ---------- camera ----------
let W = 0, H = 0, unit = 1, distance = 1; const gaze = { x: 0, tx: 0 }, PITCH = 0.115, v = new THREE.Vector3();
function resize() {
  W = room.clientWidth; H = room.clientHeight;
  const layout = matchMedia("(max-width: 820px)").matches ? TALL : WIDE; if (layout !== S) rebuild(layout);
  unit = Math.min(W / (S === WIDE ? 17.9 : 5.05), H / (S.up + S.down + (S === WIDE ? 0.2 : 0)));
  const mid = (S.up - S.down) / 2, floor = H - S.down * unit; // the lowest words end at the foot of the picture
  distance = H / (2 * Math.tan((camera.fov * Math.PI) / 360) * unit);
  renderer.setPixelRatio(sharpness); renderer.setSize(W, H, false);
  camera.aspect = W / H; camera.near = distance * 0.4; camera.far = distance * 3; camera.setViewOffset(W, H, 0, H / 2 - (floor - mid * unit), W, H); camera.userData.mid = mid;
  G.uScale.value = unit * renderer.getPixelRatio(); aim(); placeLabels(); wake();
}
function aim() { const s = gaze.x * 0.035, m = camera.userData.mid; camera.position.set(Math.sin(s) * distance, m + Math.sin(PITCH) * distance, Math.cos(PITCH) * Math.cos(s) * distance); camera.lookAt(0, m, 0); camera.updateMatrixWorld(); }
const onScreen = (x, y, z) => { v.set(x, y, z).project(camera); return [(v.x * 0.5 + 0.5) * W, (0.5 - v.y * 0.5) * H]; };
function placeLabels() {
  const { jars } = sets[view], z = DEPTH + 0.1;
  jars.forEach((j, i) => { const a = onScreen(j.x - (j.vial ? S.vial[2] : j.w) / 2, j.y + j.h, z), b = onScreen(j.x + (j.vial ? S.vial[2] : j.w) / 2, j.y - SHELF, z); buttons[i].style.cssText = `left:${a[0].toFixed(1)}px;top:${a[1].toFixed(1)}px;width:${(b[0] - a[0]).toFixed(1)}px;height:${(b[1] - a[1]).toFixed(1)}px;--pitch:${(Math.max(j.w + S.gap, VIEWS[view].big.length < 4 ? S.roomy : S.pitch) * unit - 8).toFixed(0)}px`; });
  const vials = jars.filter((j) => j.vial), p = onScreen((vials[0].x + vials.at(-1).x) / 2, vials[0].y - SHELF, z); tags.lastElementChild.style.cssText = `left:${p[0].toFixed(1)}px;top:${(p[1] + 9).toFixed(1)}px`;
}

// ---------- time: drawn only while something moves ----------
let awake = 0, visible = false;
function frame(dt) {
  if (started) clock += dt;
  const whole = G.uPour.value ? LENGTH.pour : LENGTH.move, t = still && started ? whole : clock, k = G.uPour.value ? ease(1) : ease((t - 0.45) / 0.7), old = leaving ? 1 - ease((t - 0.2) / 0.5) : 0;
  G.uT.value = t; grow(wares, k); if (leaving) { grow(leaving, old); if (old <= 0) { scene.remove(leaving); leaving.traverse((m) => m.geometry?.dispose()); leaving = null; } }
  const { jars } = sets[view]; J.uJar.value.forEach((u, i) => { const j = jars[i]; j ? u.set(j.x, j.y, j.w / 2, j.h * k) : u.set(0, 0, 0, 0); });
  tags.classList.toggle("settled", t > (G.uPour.value ? 0.3 : 1));
  gaze.x += (gaze.tx - gaze.x) * (1 - Math.exp(-dt * 4)); aim(); renderer.render(scene, camera);
  if (started && t >= whole && next >= 0) { const n = next; next = -1; clock = whole; pour(n); }
  awake = (started && t < whole) || Math.abs(gaze.tx - gaze.x) > 0.002 ? 0.2 : awake - dt;
  if (awake <= 0) { placeLabels(); run.stop(); }
}
const run = loop(frame, () => { sharpness = Math.max(1, sharpness * 0.75); resize(); });
function wake() { awake = 0.2; if (visible) run.start(); }

tabs.forEach((b, i) => b.addEventListener("click", () => pour(i)));
room.addEventListener("pointermove", (e) => { if (e.pointerType === "mouse" && !still) { gaze.tx = ((e.clientX - room.getBoundingClientRect().left) / W) * 2 - 1; wake(); } });
document.fonts.ready.then(() => {
  resize(); new ResizeObserver(resize).observe(room); renderer.compileAsync(scene, camera);
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; visible ? wake() : run.stop(); }).observe(room);
  const arrive = new IntersectionObserver(([e]) => { if (e.isIntersecting) { arrive.disconnect(); started = true; wake(); } }, { threshold: 0.4 }); arrive.observe(room);
});
