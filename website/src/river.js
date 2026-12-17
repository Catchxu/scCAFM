// Fifth screen, first half: predicted cell fates as a current (Fig. 6e). Lanterns drift along the published vectors and go out where the vectors end.
import * as THREE from "three";
import { field } from "../data/paper.json";
import { still } from "./theme.js";
import { loop } from "./pace.js";
import { nightfall } from "./sky.js";
import { waterVertex, waterFragment, lightVertex, lightFragment, wakeVertex, wakeFragment, lanternVertex, lanternFragment } from "./river.glsl.js";

const $ = (id) => document.getElementById(id);
let mapUnit = 30;
export const riverUnit = () => mapUnit; // pixels to one unit of the map, for the water that shore.js continues below
const water = $("water"), canvas = $("river-canvas"), names = $("fates"), told = $("fate-told"), buttons = [...document.querySelectorAll(".genes button")];

// ---------- the map ----------
const N = 30, xs = field.map((r) => r.x), ys = field.map((r) => r.y), X0 = Math.min(...xs), Y0 = Math.min(...ys), DX = (Math.max(...xs) - X0) / (N - 1), DY = (Math.max(...ys) - Y0) / (N - 1);
const MID = [(X0 + Math.max(...xs)) / 2, (Y0 + Math.max(...ys)) / 2];
const TYPES = { // colour, name, where the name stands on the water and on which side of that place
  iPSC: ["#ff9ec7", "Pluripotent stem cells", 12.9, 12.0, "above"], bMes: ["#c5a4ff", "Biopsy mesodermal cells", 11.3, -4.1, "right"], ESMG: ["#79ccff", "Early myogenic progenitors", 0.6, 16.0, "above"],
  LSMG: ["#6ff0cb", "Late myogenic progenitors", -3.7, 9.2, "above"], Myocyte: ["#d3ef86", "Myocytes", -0.6, -3.9, "below"],
};
const NARROW = { LSMG: [1.5, 5.2, "right"] }; // on a phone its usual place is taken by the lights above
const GENES = [
  { gene: "PAX3", involves: ["iPSC", "ESMG", "bMes"], says: "Pluripotent stem cells head for early myogenic progenitors and mesodermal cells." },
  { gene: "MYOD1", involves: ["ESMG", "LSMG", "Myocyte"], says: "Early progenitors head for late ones, and late ones for myocytes." },
].map((g) => {
  const cells = new Float32Array(N * N * 4), springs = field.filter((r) => r.p === g.gene && (r.u || r.v));
  for (const r of springs) cells.set([r.u, r.v, 1, 1], (Math.round((r.y - Y0) / DY) * N + Math.round((r.x - X0) / DX)) * 4);
  const map = new THREE.DataTexture(Uint16Array.from(cells, THREE.DataUtils.toHalfFloat), N, N, THREE.RGBAFormat, THREE.HalfFloatType); map.minFilter = map.magFilter = THREE.LinearFilter; map.needsUpdate = true;
  return { ...g, cells, springs, map };
});
function currentAt({ cells }, x, y) { // bilinear, weighted by where vectors exist; s is how much of the place is covered
  const gx = (x - X0) / DX, gy = (y - Y0) / DY, i = Math.floor(gx), j = Math.floor(gy); let u = 0, v = 0, s = 0;
  for (const [a, b] of [[0, 0], [1, 0], [0, 1], [1, 1]]) { const c = i + a, r = j + b; if (c < 0 || r < 0 || c >= N || r >= N) continue; const w = (a ? gx - i : 1 - gx + i) * (b ? gy - j : 1 - gy + j), k = (r * N + c) * 4; u += w * cells[k]; v += w * cells[k + 1]; s += w * cells[k + 2]; }
  return s > 0.02 ? [u / s, v / s, s] : [0, 0, 0];
}

// ---------- scene ----------
const renderer = new THREE.WebGLRenderer({ canvas, antialias: false }); renderer.outputColorSpace = THREE.LinearSRGBColorSpace; // the shaders write screen colours
let sharpness = Math.min(devicePixelRatio, 1.5);
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(20, 1, 1, 400), at = (x, y, h = 0) => [x - MID[0], h, MID[1] - y];
const speck = new THREE.DataTexture(Uint8Array.from({ length: 256 * 256 * 4 }, () => Math.random() * 256), 256, 256); speck.wrapS = speck.wrapT = THREE.RepeatWrapping; speck.minFilter = THREE.LinearMipmapLinearFilter; speck.magFilter = THREE.LinearFilter; speck.generateMipmaps = true; speck.needsUpdate = true;
const U = { uT: { value: 0 }, uUnit: { value: 1 }, uFar: { value: 1 }, uSize: { value: 3.3 }, uWhich: { value: 0 }, uFlow: { value: 0 }, uSunX: { value: 0.7 }, uSun: { value: 0 }, uLit: { value: 1 }, uSpan: { value: 1 }, uFloor: { value: 0 }, uReach: { value: new THREE.Vector2(0.1, 0.5) }, uRes: { value: new THREE.Vector2() }, uGrid: { value: new THREE.Vector4(X0, Y0, DX, DY) }, uNoise: { value: speck }, uFieldA: { value: GENES[0].map }, uFieldB: { value: GENES[1].map } };
const light = { uniforms: U, transparent: true, depthTest: false, depthWrite: false, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor };
const add = (mesh, order) => { mesh.frustumCulled = false; mesh.renderOrder = order; scene.add(mesh); return mesh; };
const cloud = (n, sizes) => { const g = new THREE.BufferGeometry(); for (const [k, s] of Object.entries(sizes)) g.setAttribute(k, new THREE.BufferAttribute(new Float32Array(n * s), s)); return g; };
{
  const g = new THREE.PlaneGeometry(260, 200), p = g.attributes.position, map = new Float32Array(p.count * 2);
  for (let i = 0; i < p.count; i++) { map[i * 2] = p.getX(i) + MID[0]; map[i * 2 + 1] = p.getY(i) + MID[1]; }
  g.setAttribute("aMap", new THREE.BufferAttribute(map, 2)); g.rotateX(-Math.PI / 2);
  add(new THREE.Mesh(g, new THREE.ShaderMaterial({ uniforms: U, vertexShader: waterVertex, fragmentShader: waterFragment, depthTest: false })), 0);
  const l = cloud(field.length, { position: 3, aTint: 3, aLit: 2, aSeed: 1 }), c = new THREE.Color(), A = l.attributes;
  field.forEach((r, i) => { c.set(TYPES[r.t][0]).convertLinearToSRGB(); A.position.setXYZ(i, ...at(r.x + (Math.random() - 0.5) * 0.42, r.y + (Math.random() - 0.5) * 0.36)); A.aTint.setXYZ(i, c.r, c.g, c.b); A.aLit.setXY(i, ...GENES.map((g) => +g.involves.includes(r.t))); A.aSeed.setX(i, Math.random()); });
  add(new THREE.Points(l, new THREE.ShaderMaterial({ ...light, vertexShader: lightVertex, fragmentShader: lightFragment })), 1);
}

// ---------- lanterns ----------
const MOST = 60, GUESTS = 12, TRAIL = 26, SPEED = 1.15;
const wakes = add(new THREE.Points(cloud((MOST + GUESTS) * TRAIL, { position: 3, aA: 1 }), new THREE.ShaderMaterial({ ...light, vertexShader: wakeVertex, fragmentShader: wakeFragment })), 2);
const fleet = add(new THREE.Points(cloud(MOST + GUESTS, { position: 3, aState: 2 }), new THREE.ShaderMaterial({ ...light, vertexShader: lanternVertex, fragmentShader: lanternFragment })), 3);
let gene = 0, crew = 44, guest = 0;
const lanterns = Array.from({ length: MOST + GUESTS }, (_, i) => ({ guest: i >= MOST, wait: Infinity, lit: 0, out: true, past: [], seed: Math.random(), x: 0, y: 0, vx: 0, vy: 0, age: 0 }));
function launch(l, x, y) { Object.assign(l, { x, y, vx: 0, vy: 0, age: 0, lit: 0, out: false, wait: 0, past: [], mark: 0, carried: false, life: l.guest ? Infinity : 5 + Math.random() * 4 }); }
function drift(l, dt) {
  if (l.wait > 0) { l.wait -= dt; if (l.wait <= 0) { const s = GENES[gene].springs, r = s[Math.floor(Math.random() * s.length)]; launch(l, r.x + (Math.random() - 0.5) * DX, r.y + (Math.random() - 0.5) * DY); } return; }
  const [u, v, s] = currentAt(GENES[gene], l.x, l.y), k = 1 - Math.exp(-dt * (s > 0.12 ? 2.4 * s : 0.35));
  l.vx += (u * SPEED * s - l.vx) * k; l.vy += (v * SPEED * s - l.vy) * k; l.x += l.vx * dt; l.y += l.vy * dt; l.age += dt;
  if (s > 0.5) l.carried = true;
  if (l.age > l.life || (l.guest && l.carried && s < 0.12) || (!l.guest && (s < 0.12 || (l.age > 1.5 && Math.hypot(l.vx, l.vy) < 0.4)))) l.out = true; // past the last vector, or where currents meet and cancel
  l.lit = l.out ? l.lit - dt / 2.4 : Math.min(1, l.lit + dt / 0.7);
  if ((l.mark -= dt) <= 0) { l.mark = 0.11; l.past.unshift([l.x, l.y]); l.past.length = Math.min(l.past.length, TRAIL); }
  if (l.lit <= 0 && l.out) { l.lit = 0; l.past = []; l.wait = l.guest || lanterns.indexOf(l) >= crew ? Infinity : 0.1 + Math.random() * 1.4; }
}
function write() {
  const F = fleet.geometry.attributes, T = wakes.geometry.attributes, shown = [...lanterns].sort((a, b) => b.y - a.y); // the near ones last
  shown.forEach((l, i) => {
    F.position.setXYZ(i, ...at(l.x, l.y)); F.aState.setXY(i, l.wait > 0 ? 0 : l.lit, l.seed);
    for (let k = 0; k < TRAIL; k++) { const p = l.past[k]; T.position.setXYZ(i * TRAIL + k, ...(p ? at(p[0], p[1]) : [0, -50, 0])); T.aA.setX(i * TRAIL + k, p ? l.lit * (1 - k / TRAIL) : 0); }
  });
  for (const a of [F.position, F.aState, T.position, T.aA]) a.needsUpdate = true;
}
const clear = $("fate-clear"), mine = () => lanterns.some((l) => l.guest && l.wait === 0 && !l.out);
function release() {
  lanterns.forEach((l, i) => { if (l.guest) return; if (l.wait === 0) l.out = true; else l.wait = i < crew ? 0.15 + i * 0.05 : Infinity; });
  if (still) { lanterns.forEach((l, i) => { if (i >= crew) return; l.wait = 0.01; l.lit = 0; for (let t = 0, end = 1.5 + Math.random() * 2.5; t < end && !l.out | l.wait > 0; t += 0.02) drift(l, 0.02); l.lit = 1; }); U.uWhich.value = gene; U.uFlow.value = 1; }
}
function choose(g) {
  gene = g; buttons.forEach((b, i) => b.setAttribute("aria-pressed", String(i === g))); told.textContent = GENES[g].says;
  for (const [k, el] of Object.entries(tags)) el.classList.toggle("aside", !GENES[g].involves.includes(k));
  release(); wake();
}

// ---------- names, camera ----------
const tags = Object.fromEntries(Object.entries(TYPES).map(([k, [colour, name, , , side]]) => { const p = document.createElement("p"), b = document.createElement("b"); b.textContent = k === "Myocyte" ? "" : k; p.append(name, b); p.className = side; p.style.setProperty("--c", colour); names.append(p); return [k, p]; }));
let W = 0, H = 0; const v = new THREE.Vector3();
function resize() {
  W = water.clientWidth; H = water.clientHeight;
  const small = matchMedia("(max-width: 1240px)").matches, pitch = small ? 1.2 : 0.84, unit = small ? Math.min(W / 27.5, H / 25) : Math.min((W * 0.655) / 26.5, H / 21.5);
  const up = small ? water.offsetTop : 0, T = H + up, far = T / (2 * Math.tan((camera.fov * Math.PI) / 360) * unit); // on a narrow screen the canvas also covers the water under the words, up to the horizon
  canvas.style.top = `${-up}px`; canvas.style.height = `${T}px`; U.uSpan.value = small ? Math.min(1, (0.42 * innerHeight) / T) : 1; U.uReach.value.set(small ? 0.45 : 0.1, small ? 0.8 : 0.5); U.uFloor.value = small ? 0.15 : 0;
  mapUnit = unit;
  crew = small ? 30 : 44; U.uSize.value = small ? 4.3 : 3.3; U.uUnit.value = unit * sharpness; U.uFar.value = far; U.uSunX.value = small ? 0.62 : 0.66;
  renderer.setPixelRatio(sharpness); renderer.setSize(W, T, false); renderer.getDrawingBufferSize(U.uRes.value);
  camera.aspect = W / T; camera.near = far * 0.2; camera.far = far * 6; camera.position.set(0, Math.sin(pitch) * far, Math.cos(pitch) * far); camera.lookAt(0, 0, 0);
  camera.setViewOffset(W, T, small ? 0 : -(W * 0.985 - 13.3 * unit - W / 2), small ? -H * 0.02 - up / 2 : -H * 0.025, W, T); camera.updateMatrixWorld();
  for (const [k, [, , ...place]] of Object.entries(TYPES)) { const [x, y, side] = W < 600 ? NARROW[k] ?? place : place; tags[k].classList.remove("above", "below", "right"); tags[k].classList.add(side); v.set(...at(x, y)).project(camera); tags[k].style.left = `${((v.x * 0.5 + 0.5) * W).toFixed(1)}px`; tags[k].style.top = `${((0.5 - v.y * 0.5) * T - up).toFixed(1)}px`; }
  wake();
}

// ---------- time ----------
let visible = false, begun = false;
function frame(dt) {
  const e = nightfall(), step = (a, b) => { const t = Math.max(0, Math.min(1, (e - a) / (b - a))); return t * t * (3 - 2 * t); };
  U.uSun.value = step(0.15, 0.5) * (1 - step(0.78, 1)); U.uLit.value = 0.4 + 0.6 * step(0.4, 0.95); // the lights come on as the sun goes down
  if (!still) { U.uT.value += dt; const k = 1 - Math.exp(-dt * 2.5); U.uWhich.value += (gene - U.uWhich.value) * k; if (begun) { U.uFlow.value += (1 - U.uFlow.value) * k; lanterns.forEach((l) => drift(l, dt)); } }
  write(); clear.classList.toggle("ready", mine()); renderer.render(scene, camera); if (still) run.stop();
}
const run = loop(frame, () => { sharpness = Math.max(0.75, sharpness * 0.75); resize(); });
function wake() { if (visible) run.start(); }

addEventListener("scroll", () => wake(), { passive: true }); // the sun moves with the scroll, also for a still picture
buttons.forEach((b, i) => b.addEventListener("click", () => choose(i)));
clear.addEventListener("click", () => { lanterns.forEach((l) => { if (!l.guest || l.wait) return; l.out = true; l.lit = Math.min(l.lit, still ? 0 : 0.6); if (still) l.wait = Infinity; }); guest = 0; wake(); });
const ray = new THREE.Raycaster(), sea = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
canvas.addEventListener("click", (e) => { // a lantern of your own
  const r = canvas.getBoundingClientRect(); ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2), camera);
  if (!ray.ray.intersectPlane(sea, v)) return;
  const l = lanterns[MOST + (guest++ % GUESTS)]; launch(l, v.x + MID[0], MID[1] - v.z); if (still) { for (let t = 0; t < 3; t += 0.02) drift(l, 0.02); l.lit = 1; } wake();
});
if (matchMedia("(hover: none)").matches) $("fate-how").textContent = "Tap";
document.fonts.ready.then(() => {
  resize(); choose(0); new ResizeObserver(resize).observe(water); renderer.compileAsync(scene, camera);
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; visible ? wake() : run.stop(); }).observe(canvas);
  const arrive = new IntersectionObserver(([e]) => { if (e.isIntersecting) { arrive.disconnect(); begun = true; wake(); } }, { threshold: 0.35 }); arrive.observe(water);
});
