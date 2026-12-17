import * as THREE from "three";
import { constellation } from "./constellation.js";
import { N, x, y, type, pseudotime, types_, tour, network } from "./cells.js";
import { COLORS, still, cellName, legend } from "./theme.js";
import { loop } from "./pace.js";
import { dawn } from "./sky.js";

const SPREAD = 11, SHOWN_EDGES = 40;
const $ = (id) => document.getElementById(id);

const hero = $("hero"), canvas = $("sky");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
let sharpness = Math.min(devicePixelRatio, 2);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 200);

// ---------- cells ----------
let seed = 7;
const random = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
const gauss = () => Math.sqrt(-2 * Math.log(random() + 1e-9)) * Math.cos(6.2832 * random());

const position = new Float32Array(N * 3), color = new Float32Array(N * 3), phase = new Float32Array(N);
const palette = types_.map((t) => new THREE.Color(COLORS[t]).convertLinearToSRGB());
for (let i = 0; i < N; i++) {
  position.set([x[i] * SPREAD, y[i] * SPREAD, gauss() * 1.1 + (pseudotime[i] / 255 - 0.5) * 5], i * 3);
  palette[type[i]].toArray(color, i * 3);
  phase[i] = random();
}
// Crowded regions would add up to white, so each cell's glow is divided by its local crowding.
const glow = new Float32Array(N);
{
  const bins = new Map(), key = (i) => `${Math.floor(x[i] * 22)},${Math.floor(y[i] * 22)}`;
  for (let i = 0; i < N; i++) bins.set(key(i), (bins.get(key(i)) ?? 0) + 1);
  for (let i = 0; i < N; i++) glow[i] = Math.min(1, 9 / bins.get(key(i)));
}
const cells = new THREE.BufferGeometry();
cells.setAttribute("position", new THREE.BufferAttribute(position, 3));
cells.setAttribute("aColor", new THREE.BufferAttribute(color, 3));
cells.setAttribute("aPhase", new THREE.BufferAttribute(phase, 1));
cells.setAttribute("aGlow", new THREE.BufferAttribute(glow, 1));

const uniforms = { uTime: { value: 0 }, uScale: { value: 1 }, uDim: { value: 0 }, uDawn: { value: 0 } };
const night = { value: 1 }; // the network and its names leave before the stars do
const pointMaterial = (size, body) => new THREE.ShaderMaterial({
  uniforms: { ...uniforms, uSize: { value: size } },
  transparent: true, depthTest: false, depthWrite: false, blending: THREE.AdditiveBlending,
  vertexShader: `
    attribute vec3 aColor; attribute float aPhase, aGlow;
    uniform float uTime, uScale, uSize, uDawn;
    varying vec3 vColor; varying float vTwinkle, vNear, vGlow, vOut;
    void main() {
      vec4 p = modelViewMatrix * vec4(position, 1.0);
      vColor = aColor; vGlow = aGlow;
      vTwinkle = 0.78 + 0.22 * sin(uTime * (0.6 + aPhase) + aPhase * 40.0);
      vNear = smoothstep(0.4, 2.4, -p.z);
      gl_Position = projectionMatrix * p;
      // Dawn takes the haze first, then the stars one by one: the small and the low ones before the large and the high.
      float keep = 0.16 + 0.56 * aPhase + 0.22 * (gl_Position.y / gl_Position.w * 0.5 + 0.5);
      vOut = uSize > 1.0 ? 1.0 - smoothstep(0.0, 0.3, uDawn) : 1.0 - smoothstep(keep - 0.1, keep + 0.03, uDawn);
      gl_PointSize = min(uSize * (0.65 + aPhase * 0.7) * uScale / -p.z, uSize > 1.0 ? 420.0 : 46.0);
    }`,
  fragmentShader: `
    uniform float uDim; varying vec3 vColor; varying float vTwinkle, vNear, vGlow, vOut;
    void main() { float d = length(gl_PointCoord - 0.5) * 2.0; if (d > 1.0) discard; ${body} gl_FragColor.a *= vOut; }`,
});
const stars = new THREE.Points(cells, pointMaterial(0.2, `
  float core = smoothstep(0.42, 0.05, d), halo = pow(1.0 - d, 2.6);
  vec3 c = mix(vColor, vec3(1.0), core * 0.55);
  gl_FragColor = vec4(c, (core * 0.95 + halo * 0.5 * vGlow) * vTwinkle * vNear * mix(1.0, 0.34, uDim));`));
const haze = new THREE.BufferGeometry().copy(cells);
haze.setDrawRange(0, 900);
scene.add(new THREE.Points(haze, pointMaterial(4.2, `
  gl_FragColor = vec4(vColor, pow(1.0 - d, 2.0) * 0.055 * vGlow * vNear * mix(1.0, 0.35, uDim));`)), stars);

// ---------- one cell's network ----------
const graph = new THREE.Group();
scene.add(graph);
const grow = { value: 0 };
let nodes = [], plan = {}; // the next network is laid out before the flight, so the camera never stutters

export const focusedCell = () => focus;

function drawNetwork(cell) {
  const { list, links } = plan.cell === cell ? plan : constellation(network(cell, SHOWN_EDGES));
  for (const n of list) { n.y *= -1; n.z = gauss() * 0.1; }
  for (const child of [...graph.children]) { child.geometry.dispose(); child.material.dispose(); graph.remove(child); }
  graph.position.fromArray(position, cell * 3);
  const tint = palette[type[cell]];
  list.sort((a, b) => b.out - a.out || b.weight - a.weight);

  // Ribbons taper from regulator to target, and a pulse runs the same way.
  const steps = 26, p = [], side = [], along = [], offset = [], index = [];
  for (const { source: s, target: t, score } of links) {
    const dx = t.x - s.x, dy = t.y - s.y, len = Math.hypot(dx, dy) || 1, bend = 0.07 * len;
    const cx = (s.x + t.x) / 2 - (dy / len) * bend, cy = (s.y + t.y) / 2 + (dx / len) * bend, cz = (s.z + t.z) / 2;
    const base = p.length / 3, shift = random();
    for (let k = 0; k <= steps; k++) {
      const u = k / steps, v = 1 - u;
      const px = v * v * s.x + 2 * v * u * cx + u * u * t.x, py = v * v * s.y + 2 * v * u * cy + u * u * t.y, pz = v * s.z + u * t.z + 0 * cz;
      let tx = 2 * v * (cx - s.x) + 2 * u * (t.x - cx), ty = 2 * v * (cy - s.y) + 2 * u * (t.y - cy);
      const m = Math.hypot(tx, ty) || 1, w = (0.0035 + 0.011 * score) * (1 - 0.8 * u);
      for (const q of [-1, 1]) {
        p.push(px - (ty / m) * w * q, py + (tx / m) * w * q, pz);
        side.push(q); along.push(u); offset.push(shift);
      }
      if (k) { const i = base + k * 2; index.push(i - 2, i - 1, i, i - 1, i + 1, i); }
    }
  }
  const ribbons = new THREE.BufferGeometry();
  ribbons.setAttribute("position", new THREE.Float32BufferAttribute(p, 3));
  ribbons.setAttribute("aAlong", new THREE.Float32BufferAttribute(along, 1));
  ribbons.setAttribute("aShift", new THREE.Float32BufferAttribute(offset, 1));
  ribbons.setIndex(index);
  graph.add(new THREE.Mesh(ribbons, new THREE.ShaderMaterial({
    uniforms: { uTime: uniforms.uTime, uGrow: grow, uNight: night, uColor: { value: tint } },
    transparent: true, depthTest: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending,
    vertexShader: `attribute float aAlong, aShift; varying float vAlong, vShift;
      void main() { vAlong = aAlong; vShift = aShift; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
    fragmentShader: `uniform float uTime, uGrow, uNight; uniform vec3 uColor; varying float vAlong, vShift;
      void main() {
        float head = uGrow * 1.7 - vShift * 0.7; if (vAlong > head) discard;
        float pulse = exp(-pow((fract(uTime * 0.16 + vShift) * 1.5 - 0.25 - vAlong) * 9.0, 2.0));
        gl_FragColor = vec4(mix(uColor, vec3(1.0), 0.25 + pulse * 0.6), (0.5 + pulse * 0.5) * uNight);
      }`,
  })));

  const np = [], nc = [], ns = [], white = new THREE.Color("#fff6e6");
  for (const n of list) {
    n.size = n.out ? 0.034 + 0.014 * Math.sqrt(n.out) : 0.026;
    np.push(n.x, n.y, n.z + 0.01); (n.out ? tint : white).toArray(nc, nc.length); ns.push(n.size);
  }
  const dots = new THREE.BufferGeometry();
  dots.setAttribute("position", new THREE.Float32BufferAttribute(np, 3));
  dots.setAttribute("aColor", new THREE.Float32BufferAttribute(nc, 3));
  dots.setAttribute("aSize", new THREE.Float32BufferAttribute(ns, 1));
  graph.add(new THREE.Points(dots, new THREE.ShaderMaterial({
    uniforms: { uScale: uniforms.uScale, uGrow: grow, uNight: night }, transparent: true, depthTest: false,
    vertexShader: `attribute vec3 aColor; attribute float aSize; uniform float uScale, uGrow; varying vec3 vColor;
      void main() { vec4 p = modelViewMatrix * vec4(position, 1.0); vColor = aColor; gl_Position = projectionMatrix * p;
        gl_PointSize = aSize * 5.0 * uScale / -p.z * smoothstep(0.0, 0.5, uGrow); }`,
    fragmentShader: `uniform float uNight; varying vec3 vColor; void main() { float d = length(gl_PointCoord - 0.5) * 2.0; if (d > 1.0) discard;
      vec2 q = abs(gl_PointCoord - 0.5) * 2.0;
      float core = smoothstep(0.24, 0.16, d), glow = pow(1.0 - d, 2.4) * 0.6;
      float rays = exp(-min(q.x, q.y) * 46.0) * pow(1.0 - d, 1.6) * 0.75;
      gl_FragColor = vec4(mix(vColor, vec3(1.0), max(core * 0.82, rays * 0.5)), clamp(core + glow + rays, 0.0, 1.0) * uNight); }`,
  })));

  $("labels").replaceChildren(...list.map((n) => {
    n.label = document.createElement("span");
    n.label.textContent = n.id;
    n.label.className = n.out ? "regulator" : "";
    return n.label;
  }));
  nodes = list;

  const lead = list[0];
  $("cell-type").textContent = cellName(types_[type[cell]]);
  $("cell-type").style.color = `#${tint.getHexString(THREE.LinearSRGBColorSpace)}`;
  $("cell-note").innerHTML = `Its ${SHOWN_EDGES} strongest regulatory links. <i></i> drives ${lead.out} of them.`;
  $("cell-note").querySelector("i").textContent = lead.id;
}

// ---------- camera ----------
let width = 0, height = 0, wide = true;
const view = { x: 0, y: 0, z: 0, d: 30 };
const fit = () => Math.max(1, 2 / camera.aspect); // a squarer window steps back, so the sky stays beside the headline
const home = () => ({ x: 0, y: 0, z: 0, d: wide ? 31 * fit() : 72 });
const close = (cell) => ({ x: position[cell * 3], y: position[cell * 3 + 1], z: position[cell * 3 + 2], d: wide ? 3.7 : 7.6 });
let flight = null, focus = -1, touring = !still, nextAt = 0, stop_ = 0;
const ease = (t) => (t < 0.5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2);

function flyTo(to, cell, seconds = 3.4) {
  const from = { ...view }, span = Math.hypot(to.x - from.x, to.y - from.y);
  flight = { from, to, cell, seconds: still ? 0.001 : seconds, start: clock, lift: focus >= 0 && cell >= 0 ? Math.min(span * 0.9, 9) : 0, drawn: false };
  if (cell < 0) focus = -1;
}
const visit = (cell) => { plan = { cell, ...constellation(network(cell, SHOWN_EDGES)) }; flyTo(close(cell), cell); };

function resize() {
  width = hero.clientWidth; height = hero.clientHeight; wide = !matchMedia("(max-width: 900px)").matches;
  renderer.setPixelRatio(sharpness);
  renderer.setSize(width, height, false);
  camera.aspect = width / height;
  // Shift the optical centre so that the scene sits beside the headline, not under it.
  if (ending) camera.clearViewOffset(); else camera.setViewOffset(width, height, wide ? -width * 0.2 : 0, wide ? height * 0.015 : height * 0.22, width, height);
  camera.updateProjectionMatrix();
  uniforms.uScale.value = renderer.getPixelRatio() * height / (2 * Math.tan((38 * Math.PI) / 360));
}

const v = new THREE.Vector3();
function placeLabels() {
  const taken = [], dots = [], textEdge = wide ? Math.min(width * 0.44, 720) : 0;
  for (const n of nodes) {
    v.set(n.x, n.y, n.z).add(graph.position).project(camera);
    dots.push([(n.px = (v.x * 0.5 + 0.5) * width), (n.py = (0.5 - v.y * 0.5) * height), n.out ? 11 : 6]);
  }
  for (const n of nodes) {
    const { px, py } = n;
    const h = n.out ? 24 : 18, w = (n.w ??= n.label.offsetWidth), r = (n.size * uniforms.uScale.value) / renderer.getPixelRatio() / view.d + 6;
    const spots = [[px + r, py - h / 2], [px - r - w, py - h / 2], [px - w / 2, py - r - h], [px - w / 2, py + r]];
    const spot = spots.find(([a, b]) => a > textEdge && a + w < width - 12 && b > 84 && b + h < height - 84 &&
      !dots.some(([dx, dy, dr]) => (dx !== px || dy !== py) && dx + dr > a && dx - dr < a + w && dy + dr > b && dy - dr < b + h) &&
      !taken.some((t) => a < t[0] + t[2] + 6 && a + w + 6 > t[0] && b < t[1] + t[3] && b + h > t[1]));
    n.label.style.opacity = spot ? Math.max(0, grow.value * 2 - 1) * night.value : 0;
    if (spot) { n.label.style.transform = `translate(${spot[0]}px, ${spot[1]}px)`; taken.push([...spot, w, h]); }
  }
}

// ---------- loop ----------
let clock = 0, ending = false;
function frame(dt) {
  clock += dt;
  if (ending) return closing();
  uniforms.uTime.value = still ? 0 : clock;
  const over = dawn(), gone = Math.min(1, Math.max(0, (over - 0.14) / 0.28));
  uniforms.uDawn.value = Math.min(1, Math.max(0, (over - 0.1) / 0.52)); night.value = 1 - gone * gone * (3 - 2 * gone);
  if (flight) {
    const t = Math.min((clock - flight.start) / flight.seconds, 1), e = ease(t);
    for (const k of "xyzd") view[k] = flight.from[k] + (flight.to[k] - flight.from[k]) * e;
    view.d += Math.sin(Math.PI * t) * flight.lift;
    if (t < 0.5 && !flight.drawn) grow.value = Math.max(0, grow.value - 16 * dt);
    if (t >= 0.5 && flight.cell >= 0 && !flight.drawn) { drawNetwork(flight.cell); grow.value = 0; flight.drawn = true; focus = flight.cell; markType(); }
    if (t === 1) { if (flight.cell < 0) markType(); flight = null; nextAt = clock + 8; }
  }
  if (focus >= 0 && (!flight || flight.drawn)) grow.value = still ? 1 : Math.min(1, grow.value + 2.5 * dt);
  const dim = focus >= 0 ? 1 : 0;
  uniforms.uDim.value += (dim - uniforms.uDim.value) * (1 - Math.exp(-14 * dt));
  hero.querySelector(".readout").style.opacity = focus >= 0 && grow.value > 0.1 ? 1 : 0;
  const waiting = !picked && focus < 0 && !flight;
  $("hint").style.opacity = waiting ? 1 : 0;
  if (touring && !flight && clock > nextAt) visit(tour[stop_++ % tour.length]);

  const sway = still ? 0 : 1;
  const swing = view.d * 0.045 * sway;
  camera.position.set(view.x + Math.sin(clock * 0.21) * swing, view.y + Math.cos(clock * 0.17) * swing * 0.7, view.z + view.d);
  camera.lookAt(view.x, view.y, view.z);
  graph.visible = grow.value > 0.001;
  renderer.render(scene, camera);
  placeLabels();
  placeAim(hovered >= 0 ? hovered : waiting ? tour[stop_ % tour.length] : -1);
}

// The last screen stands under the same stars, seen from farther away.
const START = $("start");
function closing() {
  uniforms.uTime.value = still ? 0 : clock; uniforms.uDim.value = 0; uniforms.uDawn.value = 0; graph.visible = false;
  camera.position.set(Math.sin(clock * 0.05) * 3 * !still, Math.cos(clock * 0.04) * 2 * !still, wide ? 25 * fit() : 52); camera.lookAt(0, 0, 0);
  renderer.render(scene, camera);
}
function setEnding(on) {
  if (on === ending) return;
  ending = on; resize();
  if (on) { flight = null; focus = -1; grow.value = 0; markType(); nodes.forEach((n) => (n.label.style.opacity = 0)); }
  else { Object.assign(view, home()); nextAt = clock + 5; }
}

// ---------- interaction ----------
const aim = $("aim");
let hovered = -1, picked = false;
$("hint").querySelector("span").textContent = matchMedia("(hover: none)").matches ? "Tap" : "Click";
function placeAim(cell) {
  aim.style.opacity = cell >= 0 ? night.value : 0;
  if (cell < 0) return;
  v.fromArray(position, cell * 3).project(camera);
  const px = (v.x * 0.5 + 0.5) * width;
  aim.style.transform = `translate(${px.toFixed(1)}px, ${((0.5 - v.y * 0.5) * height).toFixed(1)}px)`;
  aim.classList.toggle("beckon", hovered < 0);
  aim.classList.toggle("right", px < width * 0.6);
  aim.lastElementChild.textContent = hovered >= 0 ? cellName(types_[type[cell]]) : "";
}
function cellAt(px, py) {
  let best = -1, reach = 22 ** 2;
  for (let i = 0; i < N; i++) {
    v.fromArray(position, i * 3).project(camera);
    if (v.z > 1) continue;
    const d = ((v.x * 0.5 + 0.5) * width - px) ** 2 + ((0.5 - v.y * 0.5) * height - py) ** 2;
    if (d < reach) (reach = d), (best = i);
  }
  return best;
}
canvas.addEventListener("click", (e) => { const c = cellAt(e.offsetX, e.offsetY); if (c >= 0) { touring = false; picked = true; hovered = -1; visit(c); } });
canvas.addEventListener("pointermove", (e) => {
  if (e.pointerType !== "mouse") return;
  hovered = cellAt(e.offsetX, e.offsetY);
  canvas.classList.toggle("hit", hovered >= 0);
});
canvas.addEventListener("pointerleave", () => (hovered = -1));
$("overview").addEventListener("click", () => { touring = false; flyTo(home(), -1); });

const press = legend($("types"), types_, COLORS, (t) => { touring = false; visit(tour.find((c) => type[c] === t)); });
const markType = () => press(focus >= 0 ? type[focus] : -1);

addEventListener("resize", resize);
resize();
Object.assign(view, home());
nextAt = 7; // time to read the hint before the first flight
const run = loop(frame, () => { sharpness = Math.max(1, sharpness * 0.75); resize(); });
document.fonts.ready.then(() => {
  const seen = new Map(), watch = new IntersectionObserver((entries) => {
    entries.forEach((e) => seen.set(e.target, e.isIntersecting));
    const first = seen.get(hero), last = seen.get(START);
    setEnding(!first && last); first || last ? run.start() : run.stop();
  });
  watch.observe(hero); watch.observe(START);
});
