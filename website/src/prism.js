// Third screen: sunlight passes one cell and leaves with its genes tangled; a prism (SFM) puts them in causal order, a lens (EFM) gathers them.
import * as THREE from "three";
import { network } from "./cells.js";
import { still } from "./theme.js";
import { loop } from "./pace.js";
import { oneCell } from "./onecell.js";
import { COUNT, tableVertex, tableFragment, dustVertex, dustFragment, sheenVertex, sheenFragment, threadVertex, threadFragment } from "./light.glsl.js";

const $ = (id) => document.getElementById(id);
const section = $("model"), scene_ = $("scene"), canvas = $("glass"), names = $("ray-names"), reading = $("reading");
const CELL = 1410, LINKS = 20; // a cell whose strongest links form one small network with several regulators
const mix = (a, b, t) => a + (b - a) * t;
const clamp = (t, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, t));

// ---------- the cell's genes ----------
const links = network(CELL).sort((a, b) => b.score - a.score).slice(0, LINKS), rank = new Map();
for (const l of links) { rank.set(l.source, l.sourceRank); rank.set(l.target, l.targetRank); }
const order = [...rank.keys()].sort((a, b) => rank.get(a) - rank.get(b)), at = new Map(order.map((g, i) => [g, i]));
const ancestors = []; // indices of every gene that reaches this one through the links
order.forEach((g, i) => { const s = new Set(); for (const l of links) if (l.target === g) { const k = at.get(l.source); s.add(k); ancestors[k].forEach((a) => s.add(a)); } ancestors[i] = s; });
const HOURS = ["#4f2d8c", "#a63f86", "#dc5a66", "#ee8442", "#f1b02f"].map((c) => new THREE.Color(c));
const hour = (u) => { const k = clamp(u) * 4, i = Math.min(3, Math.floor(k)); return HOURS[i].clone().lerp(HOURS[i + 1], k - i); };
const lane = (i) => (i + 0.5) / COUNT;

// ---------- where things stand, in flow coordinates ----------
const WIDE = { cell: [-6.65, 0.05, 0.80], tray: 1.02, thin: 0.021, mid: 0, tri: [[-1.75, 2.45], [-4.05, -2.05], [0.6, -2.05]], enter: 0.53, exit: [0.1, 0.95], beam: 0.24, lens: [3.95, 2.25, -2.0, 0.42], focus: [6.8, 0.1], name: 2.5, size: [17.4, 5.6], tall: 0.85, flip: false };
const TALL = { cell: [-5.0, 0, 0.49], tray: 0.62, thin: 0.017, mid: -0.4, tri: [[-2.0, 1.95], [-4.194, -1.85], [0.194, -1.85]], enter: 0.51, exit: [0.06, 0.95], beam: 0.16, lens: [2.5, 2.0, -2.0, 0.3], focus: [4.45, 0], name: 1.15, size: [5.1, 11.7], tall: 0.6, flip: true };
let S = null;
const world = ([x, y], z = 0) => (S.flip ? new THREE.Vector3(-y, -x, z) : new THREE.Vector3(x, y, z));
const lerp2 = (a, b, t) => [mix(a[0], b[0], t), mix(a[1], b[1], t)];
const exitAt = (u) => lerp2(S.tri[0], S.tri[2], mix(...S.exit, u));
const lensAt = (u) => mix(S.lens[1], S.lens[2], u);

const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.toneMapping = THREE.NoToneMapping;
let sharpness = Math.min(devicePixelRatio, 2);
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(16, 1, 1, 200);
const U = {
  uTri: { value: [0, 1, 2].map(() => new THREE.Vector2()) }, uExitA: { value: new THREE.Vector2() }, uExitB: { value: new THREE.Vector2() }, uEntry: { value: new THREE.Vector2() },
  uFocus: { value: new THREE.Vector2() }, uCell: { value: new THREE.Vector2() }, uLens: { value: new THREE.Vector4() }, uCellR: { value: 1 }, uTray: { value: 1 }, uThin: { value: 0.02 }, uBeam: { value: 0.2 }, uFlip: { value: 0 },
  uTime: { value: 0 }, uFront: { value: -99 }, uOn: { value: Array(COUNT).fill(1) }, uStar: { value: 0 }, uScale: { value: 1 }, uGaze: { value: new THREE.Vector2() },
};
const table = new THREE.Mesh(new THREE.PlaneGeometry(80, 80), new THREE.ShaderMaterial({ uniforms: U, vertexShader: tableVertex, fragmentShader: tableFragment }));
scene.add(table);

// What the glass reflects: a pale room, two windows, and dark corners that draw its edges.
{
  const room = new THREE.Scene(), box = (w, h, d, x, y, z, c, k = 1) => { const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), new THREE.MeshBasicMaterial({ color: new THREE.Color(c).multiplyScalar(k), side: THREE.DoubleSide })); m.position.set(x, y, z); room.add(m); };
  const dome = new THREE.Mesh(new THREE.SphereGeometry(40, 32, 24), new THREE.ShaderMaterial({ side: THREE.BackSide, vertexShader: "varying vec3 d; void main() { d = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }",
    fragmentShader: "varying vec3 d; void main() { float h = normalize(d).z; vec3 c = mix(vec3(0.30, 0.24, 0.52), vec3(0.80, 0.84, 1.0), smoothstep(-0.15, 0.75, h)); gl_FragColor = vec4(mix(c, vec3(1.0, 0.86, 0.72), smoothstep(0.1, -1.0, d.x) * 0.5), 1.0); }" }));
  room.add(dome);
  box(1, 10, 9, -18, 5, 12, "#fff3dc", 9); box(1, 6, 9, -18, -7, 12, "#fff3dc", 7); box(12, 1, 5, 6, 19, 15, "#e9f0ff", 5); box(8, 8, 1, 7, -5, 26, "#ffffff", 3);
  scene.environment = new THREE.PMREMGenerator(renderer).fromScene(room, 0.015).texture;
}
const glass = (o) => new THREE.MeshPhysicalMaterial({ color: "#ffffff", transmission: 1, roughness: 0.015, metalness: 0, ior: 1.5, thickness: 0.7, dispersion: 5, specularIntensity: 1, envMapIntensity: 1.05, attenuationColor: new THREE.Color("#eef1ff"), attenuationDistance: 14, ...o });
const bench = new THREE.Group(); scene.add(bench);
const beads = [];

function outline(points, flip) { const s = new THREE.Shape(); (flip ? [...points].reverse() : points).forEach((p, i) => { const w = world(p); i ? s.lineTo(w.x, w.y) : s.moveTo(w.x, w.y); }); s.closePath(); return s; }
function slab(points, height, bevel) {
  const g = new THREE.ExtrudeGeometry(outline(points, S.flip), { depth: height - bevel * 2, bevelEnabled: true, bevelThickness: bevel, bevelSize: bevel, bevelOffset: -bevel, bevelSegments: 5, curveSegments: 1 });
  g.translate(0, 0, bevel + 0.004);
  return g;
}
const basic = (c, o = {}) => new THREE.MeshBasicMaterial({ color: c, ...o });
// Light caught along the edges of the glass.
function edges(points, order = 0) {
  for (const [z, r, a] of [[S.tall - 0.02, 0.013, 0.95], [0.03, 0.010, 0.45]]) {
    const path = new THREE.CurvePath(), ring = points.map((p) => world(p, z));
    ring.forEach((p, i) => path.add(new THREE.LineCurve3(p, ring[(i + 1) % ring.length])));
    const m = new THREE.Mesh(new THREE.TubeGeometry(path, points.length * (points.length < 5 ? 40 : 2), r * (S.flip ? 0.8 : 1), 6, true), basic("#ffffff", { transparent: true, opacity: a })); m.renderOrder = order; bench.add(m);
  }
}
function sheen(points, shape, order = 0) { // shape: 0 prism, 1 lens, 2 the tray that holds the cell
  const m = new THREE.Mesh(new THREE.ShapeGeometry(outline(points, S.flip)), new THREE.ShaderMaterial({ uniforms: { ...U, uLensShape: { value: shape } }, vertexShader: sheenVertex, fragmentShader: sheenFragment, transparent: true, depthWrite: false }));
  m.position.z = S.tall + 0.006; m.renderOrder = order; bench.add(m);
}
let strings = [], dust = null, cell = null;
function build(layout) {
  S = layout;
  bench.traverse((m) => m.geometry?.dispose()); bench.clear(); beads.length = 0; strings = [];
  const [cx, cy, cr] = S.cell; box = [], R = 0.16;
  // The cell stands in a small glass tray, in the path of the light.
  [[1, 1, 0], [-1, 1, 1], [-1, -1, 2], [1, -1, 3]].forEach(([x, y, q]) => { for (let k = 0; k <= 6; k++) { const a = (q + k / 6) * Math.PI / 2; box.push([cx + x * (S.tray - R) + R * Math.cos(a), cy + y * (S.tray - R) + R * Math.sin(a)]); } });
  bench.add(new THREE.Mesh(slab(box, S.tall, 0.05), glass({ thickness: S.tall * 0.3, ior: 1.3, dispersion: 2, depthWrite: false })));
  edges(box, 4); sheen(box, 2, 4);
  cell = oneCell(cr, S.flip ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 1, 0), S.beam * 1.5); cell.group.position.copy(world([cx, cy], S.tall * 0.5)); bench.add(cell.group);
  // Its genes leave with the light as tangled threads.
  const STEPS = 220, AROUND = 7, pos = [], index = [];
  for (let i = 0; i < COUNT; i++) for (let k = 0; k <= STEPS; k++) for (let a = 0; a < AROUND; a++) {
    const at_ = pos.length / 3; pos.push(k / STEPS * 2, (a / AROUND) * Math.PI * 2, i);
    if (k < STEPS) { const next = a === AROUND - 1 ? at_ - a : at_ + 1; index.push(at_, next, at_ + AROUND, next, next + AROUND, at_ + AROUND); }
  }
  const tangle = new THREE.BufferGeometry(); tangle.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); tangle.setIndex(index);
  const threads = new THREE.Mesh(tangle, new THREE.ShaderMaterial({ uniforms: U, vertexShader: threadVertex, fragmentShader: threadFragment, side: THREE.DoubleSide })); threads.frustumCulled = false; bench.add(threads);
  const tri = S.tri, entry = lerp2(tri[0], tri[1], S.enter);
  bench.add(new THREE.Mesh(slab([tri[0], tri[1], tri[2]], S.tall, 0.07), glass({ thickness: S.tall * 0.55 })));
  edges(tri); sheen(tri, 0);
  const [lx, l0, l1, half] = S.lens, h = (l0 - l1) / 2 + 0.32, r = (h * h + half * half) / (2 * half), mid = (l0 + l1) / 2, side = [];
  const turn = Math.asin(h / r), arc = (sign) => { for (let k = 0; k < 48; k++) { const t = mix(-turn, turn, k / 48); side.push([lx + sign * (Math.cos(t) * r - (r - half)), mid + sign * Math.sin(t) * r]); } };
  arc(1); arc(-1);
  bench.add(new THREE.Mesh(slab(side, S.tall, 0.05), glass({ thickness: S.tall * 0.5, ior: 1.42 })));
  edges(side); sheen(side, 1);

  // Genes in order on the face of the prism, then as embeddings along the lens.
  const ball_ = new THREE.SphereGeometry(1, 20, 14);
  order.forEach((g, i) => {
    const c = hour(lane(i)), sorted = new THREE.Mesh(ball_, basic(c)), gathered = new THREE.Mesh(ball_, basic(c.clone().lerp(new THREE.Color("#fff"), 0.72)));
    sorted.position.copy(world(exitAt(lane(i)), 0.1)); gathered.position.copy(world([lx, lensAt(lane(i))], S.tall + 0.03));
    bench.add(sorted, gathered); beads.push({ sorted, gathered, big: links.some((l) => l.source === g) });
  });
  // The links, as fine threads inside the prism.
  for (const l of links) {
    const i = at.get(l.source), j = at.get(l.target), a = exitAt(lane(i)), b = exitAt(lane(j)), k = 0.22 + 0.62 * (Math.abs(i - j) / (COUNT - 1)) ** 0.7;
    const bend = (t) => { // a point inside the glass, between its two faces
      const y = mix(a[1], b[1], t), q = (tri[0][1] - y) / (tri[0][1] - tri[1][1]);
      return world([mix(mix(tri[0][0], tri[2][0], q), mix(tri[0][0], tri[1][0], q), k), y], 0.24);
    };
    const path = new THREE.CubicBezierCurve3(world(a, 0.1), bend(0.3), bend(0.72), world(b, 0.1));
    const g = new THREE.TubeGeometry(path, 60, (S.flip ? 0.011 : 0.013) + 0.013 * l.score, 6), colors = [], ca = hour(lane(i)), cb = hour(lane(j));
    for (let k = 0; k < g.attributes.position.count; k++) { const c = ca.clone().lerp(cb, Math.floor(k / 7) / 60); colors.push(c.r, c.g, c.b); }
    g.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
    const m = new THREE.Mesh(g, basic("#fff", { vertexColors: true, transparent: false })); m.userData = { i, j, count: g.index.count };
    strings.push(m); bench.add(m);
  }
  const grains = new Float32Array(260 * 4); for (let k = 0; k < grains.length; k++) grains[k] = Math.random();
  const dg = new THREE.BufferGeometry(); dg.setAttribute("position", new THREE.Float32BufferAttribute(new Float32Array(260 * 3), 3)); dg.setAttribute("aGrain", new THREE.BufferAttribute(grains, 4));
  dust = new THREE.Points(dg, new THREE.ShaderMaterial({ uniforms: U, vertexShader: dustVertex, fragmentShader: dustFragment, transparent: true, depthTest: false, depthWrite: false })); dust.frustumCulled = false; bench.add(dust);

  tri.forEach((p, i) => U.uTri.value[i].set(...p)); U.uExitA.value.set(...exitAt(0)); U.uExitB.value.set(...exitAt(1)); U.uEntry.value.set(...entry);
  U.uFocus.value.set(...S.focus); U.uCell.value.set(cx, cy); U.uCellR.value = cr; U.uTray.value = S.tray; U.uThin.value = S.thin; U.uLens.value.set(lx, l0, l1, half); U.uBeam.value = S.beam; U.uFlip.value = S.flip ? 1 : 0;
}

// ---------- camera and words ----------
let W = 0, H = 0, distance = 1, centre = [0, 0];
const TILT = 0.36, gaze = { x: 0, y: 0, tx: 0, ty: 0 };
function resize() {
  W = scene_.clientWidth; H = scene_.clientHeight;
  const layout = matchMedia("(max-width: 820px)").matches ? TALL : WIDE;
  if (layout !== S) build(layout);
  const text = section.querySelector(".model-text"), top = S.flip ? 0 : text.offsetHeight + text.offsetTop - 30, foot = S.flip ? 0 : 168; // room for the words above and below
  const unit = Math.min(W / S.size[0], (H - top - foot) / S.size[1]);
  centre = [W / 2, top + (H - top - foot) / 2 - S.mid * unit];
  distance = H / (2 * Math.tan((camera.fov * Math.PI) / 360) * unit);
  renderer.setPixelRatio(sharpness); renderer.setSize(W, H, false);
  camera.aspect = W / H; camera.near = distance * 0.3; camera.far = distance * 4;
  camera.setViewOffset(W, H, W / 2 - centre[0], H / 2 - centre[1], W, H);
  U.uScale.value = unit * renderer.getPixelRatio();
  aim(); placeWords(unit);
}
function aim() {
  const t = (S.flip ? 0.16 : TILT) + gaze.y * 0.05, s = gaze.x * 0.06;
  camera.position.set(Math.sin(s) * distance, -Math.sin(t) * distance * Math.cos(s), Math.cos(t) * distance * Math.cos(s));
  camera.up.set(0, 1, 0); camera.lookAt(0, 0, 0); camera.updateMatrixWorld();
}
const v = new THREE.Vector3();
const onScreen = (p, z = 0) => { v.copy(world(p, z)).project(camera); return [(v.x * 0.5 + 0.5) * W, (0.5 - v.y * 0.5) * H]; };
const labels = order.map((g, i) => {
  const b = document.createElement("button");
  b.type = "button"; b.textContent = g; b.className = i < 8 ? "light" : "";
  b.addEventListener("focus", () => (chosen = i)); b.addEventListener("blur", () => (chosen = -1));
  return b;
});
names.append(...labels);
function placeNames() {
  labels.forEach((b, i) => {
    const u = lane(i), e = exitAt(u), k = (S.name - e[0]) / (S.lens[0] - e[0]), p = [S.name, mix(e[1], lensAt(u), k)], q = [S.name + 0.2, mix(e[1], lensAt(u), k + 0.2 / (S.lens[0] - e[0]))];
    const a = onScreen(p), c = onScreen(q), angle = Math.atan2(c[1] - a[1], c[0] - a[0]) - (S.flip ? Math.PI : 0);
    b.style.transform = `translate(${a[0].toFixed(1)}px, ${a[1].toFixed(1)}px) translate(-50%, -50%) rotate(${angle.toFixed(4)}rad) scale(${(1 + 0.16 * (i === lead ? 1 : 0)).toFixed(2)})`;
    b.style.opacity = clamp((U.uFront.value - S.name) * 1.6) * mix(0.35, 1, on[i]);
    b.classList.toggle("faint", on[i] < 0.8);
  });
}
function placeWords(unit) {
  const size = clamp(((S.lens[1] - S.lens[2]) / COUNT) * unit * (S.flip ? 0.62 : 0.66), 12, 21);
  names.style.fontSize = `${size.toFixed(1)}px`;
  const put = (el, [x, y]) => { el.style.left = `${x.toFixed(1)}px`; el.style.top = `${y.toFixed(1)}px`; };
  put($("tag-cell"), onScreen(S.flip ? [S.cell[0], -S.tray - 0.25] : [S.cell[0], S.cell[1] - S.tray - 0.5]));
  put($("tag-genes"), S.flip ? [20, onScreen([S.lens[0] + 1.05, 0])[1]] : onScreen([S.lens[0], S.lens[1] + 0.62], S.tall));
  put($("tag-star"), onScreen(S.flip ? [S.focus[0], -0.5] : [S.focus[0], S.focus[1] - 0.85]));
  for (const [id, p] of [["sfm", [S.tri[1][0], S.tri[1][1] - 0.62]], ["efm", [S.lens[0] - 1.55, S.lens[2] - 0.82]]]) {
    const el = $(id); if (S.flip) { el.style.left = el.style.top = ""; } else put(el, [onScreen(p)[0], onScreen([0, S.tri[1][1] - 0.62])[1]]);
  }
}

// ---------- time ----------
// The light arrives once; then the lens reads the genes one by one, each with the ancestors it is predicted from.
const on = Array(COUNT).fill(1), SPEED = 5.2, READ = 1.7, REST = 6;
let clock = 0, startAt = Infinity, hovered = -1, chosen = -1, lead = -1, told = null;
function tell() {
  const key = lead; if (key === told) return; told = key;
  const it = (g) => Object.assign(document.createElement("i"), { textContent: g });
  if (lead < 0) return reading.replaceChildren(`${matchMedia("(hover: none)").matches ? "Tap" : "Point at"} a gene to see its ancestors.`);
  const from = [...ancestors[lead]].sort((a, b) => a - b).map((k) => order[k]);
  reading.replaceChildren(it(order[lead]), ...(from.length ? [from.length > 1 ? " has the ancestors " : " has the ancestor ", ...from.flatMap((g, k) => [k ? (k === from.length - 1 ? " and " : ", ") : "", it(g)]), "."] : [" has no ancestor among these links."]));
}
function step(dt) {
  clock += dt;
  const t = clock - startAt, far = S.focus[0] + 3.5, begin = S.cell[0] - 3.4, arrive = (far - begin) / SPEED;
  const front = still ? far : t < 0 ? begin - 1 : Math.min(far, begin + t * SPEED);
  U.uFront.value = front; U.uTime.value = still ? 3 : clock;
  U.uStar.value = clamp((front - S.focus[0]) * 0.9) * (still ? 1 : 0.94 + 0.06 * Math.sin(clock * 1.9));
  const pick = chosen >= 0 ? chosen : hovered, loop = READ * COUNT + REST, r = t - arrive - 4;
  lead = pick >= 0 ? pick : still || r < 0 || r % loop > READ * COUNT ? -1 : Math.floor((r % loop) / READ);
  const ease = still ? 1 : 1 - Math.exp(-dt * 7);
  for (let i = 0; i < COUNT; i++) {
    on[i] = mix(on[i], lead < 0 || i === lead || ancestors[lead].has(i) ? 1 : pick >= 0 ? 0.22 : 0.5, ease); U.uOn.value[i] = on[i];
    const { sorted, gathered, big } = beads[i];
    const out = clamp((front - exitAt(lane(i))[0]) * 3), k = S.flip ? 0.75 : 1;
    sorted.scale.setScalar(Math.max(0.001, out * k * (big ? 0.095 : 0.068) * (i === lead ? 1.5 : 1)));
    gathered.scale.setScalar(Math.max(0.001, clamp((front - S.lens[0]) * 3) * k * (i === lead ? 0.1 : 0.062)));
  }
  cell.update(U.uTime.value, clamp((front - S.cell[0] + S.cell[2]) * 1.2));
  for (const m of strings) {
    const { i, j, count } = m.userData, grown = clamp((front - exitAt(lane(i))[0]) / 2.4), lit = lead < 0 || ((j === lead || ancestors[lead].has(j)) && (i === lead || ancestors[lead].has(i)));
    m.geometry.setDrawRange(0, Math.floor((count * grown) / 36) * 36); m.visible = grown > 0 && lit;
  }
  gaze.x += (gaze.tx - gaze.x) * ease * 0.5; gaze.y += (gaze.ty - gaze.y) * ease * 0.5;
  U.uGaze.value.set(gaze.x, gaze.y);
  aim(); tell();
}

// ---------- pointer ----------
const ray = new THREE.Raycaster(), mouse = new THREE.Vector2();
function geneAt(px, py) { // which gene's light lies under the pointer
  mouse.set((px / W) * 2 - 1, 1 - (py / H) * 2); ray.setFromCamera(mouse, camera);
  const t = -ray.ray.origin.z / ray.ray.direction.z, w = ray.ray.at(t, v), x = S.flip ? -w.y : w.x, y = S.flip ? -w.x : w.y, [lx] = S.lens;
  if (x > S.focus[0] - 0.4 || x < S.tri[0][0]) return -1;
  let u = 0.5;
  if (x < lx) for (let k = 0; k < 8; k++) { const e = exitAt(clamp(u)), s = clamp((x - e[0]) / (lx - e[0])); u -= (mix(mix(exitAt(0)[1], exitAt(1)[1], u), lensAt(u), s) - y) / mix(exitAt(1)[1] - exitAt(0)[1], S.lens[2] - S.lens[1], s); }
  else { const k = (x - lx) / (S.focus[0] - lx); u = ((y - S.focus[1] * k) / (1 - k) - S.lens[1]) / (S.lens[2] - S.lens[1]); }
  return u < 0 || u >= 1 || x < exitAt(u)[0] - 0.3 ? -1 : Math.floor(u * COUNT);
}
const local = (e) => { const b = scene_.getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top]; };
scene_.addEventListener("pointermove", (e) => {
  if (e.pointerType !== "mouse") return;
  const [px, py] = local(e); hovered = geneAt(px, py);
  if (!still) { gaze.tx = (px / W) * 2 - 1; gaze.ty = 1 - (py / H) * 2; }
});
scene_.addEventListener("pointerleave", (e) => { if (e.pointerType === "mouse") { hovered = -1; gaze.tx = gaze.ty = 0; } });
scene_.addEventListener("pointerup", (e) => { if (e.pointerType !== "mouse") { const g = geneAt(...local(e)); hovered = g === hovered ? -1 : g; } });

// ---------- loop ----------
const run = loop((dt) => { step(dt); placeNames(); renderer.render(scene, camera); }, () => { sharpness = Math.max(1, sharpness * 0.75); resize(); });
document.fonts.ready.then(() => {
  resize();
  new ResizeObserver(resize).observe(scene_);
  renderer.compileAsync(scene, camera); // the shaders are ready before the visitor arrives
  new IntersectionObserver(([e]) => (e.isIntersecting ? run.start() : run.stop())).observe(scene_);
  const sunlit = new IntersectionObserver(([e]) => { if (e.isIntersecting) { sunlit.disconnect(); startAt = clock + 0.3; } }, { threshold: 0.45 });
  sunlit.observe(scene_);
});
