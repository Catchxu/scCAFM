// Second screen: the sun travels over one cell's genes in causal order. Each gene it reaches sends strings to later genes.
import { N, x, y, type, types_, tour, network, nearest } from "./cells.js";
import { DAY, still, cellName, legend } from "./theme.js";
import { focusedCell } from "./hero.js";
import { loop } from "./pace.js";
import { dawn } from "./sky.js";

const $ = (id) => document.getElementById(id);
const section = $("causal"), plate = $("plate"), strings = $("strings"), map = $("map"), names = $("order-genes"), sunDial = $("sun"), daylight = $("glow"), [rose, gold] = daylight.children;
const pen = strings.getContext("2d"), ink = map.getContext("2d");
const BELOW = -0.07;            // the sun starts under the horizon
const RISE = 1.3, REST = 6;     // seconds until the first gene, and after the last one
const FIRST = 1.9;              // seconds in which the first sunrise draws the path and its genes, outward from the sun
const PATIENCE = 8;             // seconds before the sun moves on by itself after someone has dragged it

const rgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
const css = (c, a = 1) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a})`;
const mix = (a, b, t) => a + (b - a) * t;
const blend = (a, b, t) => a.map((v, i) => mix(v, b[i], t));
const clamp = (t, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, t));
const smooth = (t) => ((t = clamp(t)), t * t * (3 - 2 * t));
const settle = (t) => 1 - (1 - t) ** 4;
const INK = [42, 20, 64], WHITE = [255, 255, 255];

// Place in the order is also a colour: the violet of the last night, the red of dawn, the gold of day.
const HOURS = ["#4f2d8c", "#a63f86", "#dc5a66", "#ee8442", "#efac2b"].map(rgb);
const hour = (u) => { const k = clamp(u) * (HOURS.length - 1), i = Math.min(HOURS.length - 2, Math.floor(k)); return blend(HOURS[i], HOURS[i + 1], k - i); };

// ---------- the cell on show ----------
// Genes keep their identity between cells, so a shared gene slides along the arc to its new place.
const genes = new Map(), links = new Map();
let order = [], main = "", current = -1, changedAt = -9, clock = 0;
let sun = BELOW, veil = 1, day = [], dayAt = Infinity, held = false, heldAt = 0, restAt = Infinity, touring = !still, hover = null;

function show(cell) {
  if (cell === current) return;
  const edges = network(cell), rank = new Map(), out = new Map(), into = new Map();
  for (const e of edges) {
    rank.set(e.source, e.sourceRank); rank.set(e.target, e.targetRank);
    out.set(e.source, (out.get(e.source) ?? 0) + 1);
    into.set(e.target, (into.get(e.target) ?? 0) + 1);
  }
  const most = (name) => Math.max(out.get(name) ?? 0, into.get(name) ?? 0);
  current = cell; changedAt = clock; hover = null; held = false;
  order = [...rank.keys()].sort((a, b) => rank.get(a) - rank.get(b));
  main = order.reduce((a, b) => (most(b) > most(a) ? b : a));

  for (const g of genes.values()) Object.assign(g, { fromU: g.u, fromA: g.a, toA: 0 });
  order.forEach((name, i) => {
    const u = i / (order.length - 1);
    const g = genes.get(name) ?? { name, label: label(name), u, a: 0, fromU: u, fromA: 0, lit: 0, hit: -9 };
    Object.assign(g, { i, toU: u, toA: 1, acts: out.has(name), weight: name === main ? most(name) : out.get(name) ?? 0 });
    genes.set(name, g);
  });
  names.append(...order.map((name) => genes.get(name).label));

  for (const l of links.values()) Object.assign(l, { fromA: l.a, toA: 0 });
  for (const e of edges) {
    const key = `${e.source}>${e.target}`;
    const l = links.get(key) ?? { source: e.source, target: e.target, a: 1, fromA: 1, drawn: 0, shift: Math.random(), pluck: -9, force: 0 };
    Object.assign(l, { toA: 1, score: e.score, main: e.source === main || e.target === main });
    links.set(key, l);
  }

  // The sun lingers at genes that act on others and passes the rest quickly.
  const stays = order.map((name) => (out.has(name) ? 0.5 + 0.12 * Math.min(out.get(name), 5) : 0.2));
  const pace = Math.min(1, 11 / stays.reduce((a, b) => a + b, 0));
  let t = RISE;
  day = [[0, BELOW]];
  order.forEach((name, i) => { day.push([t, i / (order.length - 1)]); t += stays[i] * pace; });
  begin(0.9);
  if (still) sun = 1;

  $("order-type").textContent = cellName(types_[type[cell]]);
  $("order-type").style.color = css(blend(rgb(DAY[types_[type[cell]]]), INK, 0.3));
  sunDial.setAttribute("aria-valuemax", order.length);
  press(type[cell]);
  drawMap();
  describe(true);
}
let opened = false, intro = still ? 1 : 0, ahead = 0;
const born = (u) => clamp((intro * 1.16 - u) / 0.16); // the place u on the path, once the first sunrise has drawn that far
function begin(wait) { if (opened) { dayAt = clock + wait; restAt = Infinity; } }

function label(name) {
  const b = document.createElement("button");
  b.type = "button"; b.textContent = name; b.tabIndex = -1; // the sun is the keyboard control
  b.addEventListener("pointerenter", () => (hover = name));
  b.addEventListener("pointerleave", () => (hover = null));
  b.addEventListener("click", () => { hover = null; hold(genes.get(name).toU); });
  return b;
}

// Takes the sun out of its own course and puts it at one place in the order.
let sunTo = null;
function hold(u) { touring = false; held = true; heldAt = clock; sunTo = clamp(u); }

const under = () => order[Math.max(0, Math.floor(sun * (order.length - 1) + 0.12))]; // the last gene the sun has reached
const focus = () => hover ?? (held ? under() : null);

// The note follows the sun, and sums the cell up once the day is over.
let told = "";
function describe(force) {
  const resting = !bare && !held && !hover && (sun >= 1 || sun < -0.01), name = resting ? main : hover ?? under();
  const key = `${name}${resting}`;
  if (key === told && !force) return;
  told = key;
  const shown = [...links.values()].filter((l) => l.toA), out = shown.filter((l) => l.source === name), into = shown.filter((l) => l.target === name);
  const place_ = genes.get(name).i + 1, tens = place_ % 100, ordinal = place_ + (tens > 10 && tens < 14 ? "th" : ["th", "st", "nd", "rd"][place_ % 10] ?? "th");
  $("gene-name").textContent = name;
  $("gene-name").style.color = css(blend(hour(genes.get(name).toU), INK, 0.25));
  $("gene-place").textContent = `${ordinal} of ${order.length} in causal order`;
  const list = (ids) => ids.slice(0, 4).flatMap((id, k) => [k ? (k === Math.min(ids.length, 4) - 1 && ids.length <= 4 ? " and " : ", ") : "", Object.assign(document.createElement("i"), { textContent: id })])
    .concat(ids.length > 4 ? ` and ${ids.length - 4} more` : "");
  const byPlace = (end) => (a, b) => genes.get(a[end]).i - genes.get(b[end]).i;
  $("gene-links").replaceChildren(...(resting
    ? [out.length >= into.length ? `Drives ${out.length} of this cell's 40 strongest links.` : `The target of ${into.length} of this cell's 40 strongest links.`]
    : [...(into.length ? ["Regulated by ", ...list(into.sort(byPlace("source")).map((l) => l.source)), ". "] : []),
       ...(out.length ? ["Regulates ", ...list(out.sort(byPlace("target")).map((l) => l.target)), "."] : [])]));
  sunDial.setAttribute("aria-valuenow", genes.get(under()).i + 1);
  sunDial.setAttribute("aria-valuetext", `${under()}, ${genes.get(under()).i + 1} of ${order.length}`);
}

// ---------- geometry ----------
const ends = [...plate.querySelectorAll(".ends span")];
let W = 0, H = 0, mw = 0, mh = 0, density = Math.min(devicePixelRatio, 2), bare = false, arc = { x: 0, y: 0, rx: 1, ry: 1 };
function fit(canvas, ctx) {
  const w = canvas.offsetWidth, h = canvas.offsetHeight;
  canvas.width = w * density; canvas.height = h * density;
  ctx.setTransform(density, 0, 0, density, 0, 0);
  return [w, h];
}
function resize() {
  [mw, mh] = fit(map, ink); [W, H] = fit(strings, pen);
  bare = matchMedia("(max-width: 640px)").matches; // no names on the arc
  const water = bare ? 128 : 104, room = H - water - (bare ? 34 : 96), r = Math.min(W / 2 - (bare ? 24 : 122), room); // a true half circle
  arc = { x: W / 2, y: H - water, rx: r, ry: r, water };
  const [first, last] = ends;
  first.style.transform = `translate(${arc.x - r}px, ${arc.y + 12}px) translateX(${bare ? "-14px" : "-50%"})`;
  last.style.transform = `translate(${arc.x + r}px, ${arc.y + 12}px) translateX(${bare ? "calc(-100% + 14px)" : "-50%"})`;
  drawMap();
}
// The arc runs from the left horizon over the top to the right horizon.
function place(u, out = 0) {
  if (u < 0) return [arc.x - arc.rx - out, arc.y - u * arc.ry * 1.4];
  const a = Math.PI * (1 - u), c = Math.cos(a), s = Math.sin(a), n = Math.hypot(c / arc.rx, s / arc.ry);
  return [arc.x + arc.rx * c + (out * c) / arc.rx / n, arc.y - arc.ry * s - (out * s) / arc.ry / n];
}

// Neighbours are joined close to the rim and distant genes through the middle, which keeps the centre open.
const STEPS = 40;
function bow(l, s, g) {
  const a = s.p, b = g.p, deep = 0.22 + 0.72 * Math.abs(g.u - s.u) ** 0.8, points = [];
  const cy = arc.y - arc.ry * 0.16, pull = (p) => [mix(p[0], arc.x, deep), mix(p[1], cy, deep)], p1 = pull(a), p2 = pull(b);
  const since = clock - l.pluck, ring = l.force * Math.exp(-since * 2.4) * Math.sin(since * 21);
  const sway = still ? 0 : 1.6 * Math.sin(clock * 0.8 + l.shift * 6.28) + ring;
  const len = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, nx = -(b[1] - a[1]) / len, ny = (b[0] - a[0]) / len;
  for (let i = 0; i <= STEPS; i++) {
    const q = i / STEPS, v = 1 - q, w = sway * Math.sin(Math.PI * q);
    points.push([0, 1].map((k) => v ** 3 * a[k] + 3 * v * v * q * p1[k] + 3 * v * q * q * p2[k] + q ** 3 * b[k] + (k ? ny : nx) * w));
  }
  return points;
}
const along = (points, q) => {
  const k = clamp(q) * STEPS, i = Math.min(STEPS - 1, Math.floor(k));
  return [mix(points[i][0], points[i + 1][0], k - i), mix(points[i][1], points[i + 1][1], k - i)];
};

// ---------- time ----------
// The first day waits for its horizon. Until then only the light is there, and it grows as the picture comes up the screen.
function approach(dt) {
  const box = plate.getBoundingClientRect();
  ahead = mix(ahead, smooth((innerHeight - box.top) / (innerHeight * 0.75)), 1 - Math.exp(-dt * 8));
  if (!opened && (innerHeight - box.top - arc.y > 32 || dawn() > 0.98)) { opened = true; begin(0.1); }
  if (opened) intro = Math.min(1, intro + dt / FIRST);
}
// Once the picture has gone back below the screen, the next visit gets its sunrise again.
function rewind() {
  opened = false; intro = ahead = 0; sun = BELOW; veil = 1; held = false; hover = null; dayAt = restAt = Infinity;
  for (const g of genes.values()) { g.lit = 0; g.hit = -9; }
  for (const l of links.values()) l.drawn = 0;
  draw(0);
}
function advance(dt) {
  if (held || clock >= dayAt) veil = Math.min(1, veil + dt * 4);
  if (held) {
    sun = mix(sun, sunTo, 1 - Math.exp(-dt * 12));
    if (!dragging && !hover && clock - heldAt > PATIENCE && !sunDial.matches(":focus-visible")) { // carry on from here
      held = false;
      const k = Math.max(1, day.findIndex(([, u]) => u >= sun - 1e-3)), [t0, u0] = day[k - 1], [t1, u1] = day[k];
      dayAt = clock - mix(t0, t1, clamp((sun - u0) / (u1 - u0)));
    }
  } else if (!still && clock >= dayAt) {
    const t = clock - dayAt, k = day.findIndex(([at]) => at > t);
    if (k < 0) sun = 1;
    else { const [t0, u0] = day[k - 1], [t1, u1] = day[k]; sun = mix(u0, u1, smooth((t - t0) / (t1 - t0))); }
    if (sun === 1 && restAt === Infinity) restAt = clock;
  } else if (!still && sun > BELOW) { // fades where it stands, then waits under the left horizon for the next cell's day
    veil = Math.max(0, veil - dt / 0.45);
    if (!veil) { sun = BELOW; veil = 1; }
  }
  if (sun < 1) restAt = Infinity;
  if (touring && !reading && clock - restAt > REST) show(tour[(tour.indexOf(current) + 1) % tour.length]);
}

// ---------- drawing ----------
function draw(dt) {
  const t = still ? 1 : clamp((clock - changedAt) / 1.2), e = settle(t), on = focus(), now = held || hover ? null : under(), risen = veil === 1 ? sun : BELOW;
  for (const [key, g] of genes) {
    g.u = mix(g.fromU, g.toU, e); g.a = mix(g.fromA, g.toA, e); g.p = place(g.u);
    const want = risen >= g.toU - 0.004 ? 1 : 0;
    g.lit = still ? 1 : mix(g.lit, want, 1 - Math.exp(-dt * 7));
    g.near = !on || g.name === on;
    if (t === 1 && !g.toA) { g.label.remove(); genes.delete(key); }
  }
  for (const [key, l] of links) {
    l.a = mix(l.fromA, l.toA, e);
    if (t === 1 && !l.toA) { links.delete(key); continue; }
    const s = genes.get(l.source), g = genes.get(l.target), span = Math.abs(g.u - s.u), before = l.drawn;
    const want = l.toA && risen >= s.toU - 0.004;
    l.drawn = still ? 1 : clamp(l.drawn + (want ? dt / (0.7 + 0.9 * span) : -dt * 2.6));
    if (before < 1 && l.drawn === 1) g.hit = clock;
    l.points = bow(l, s, g);
    if (on && l.toA && (l.source === on || l.target === on)) s.near = g.near = true;
  }

  pen.clearRect(0, 0, W, H);
  const [sx, sy] = place(sun), up = clamp(1 + sun / -BELOW) * veil, light = hour(0.35 + 0.65 * clamp(sun));
  daylight.style.transform = `translate(${sx.toFixed(1)}px, ${sy.toFixed(1)}px)`;
  rose.style.opacity = Math.max(up * (1 - 0.8 * smooth(sun)), 0.7 * ahead * (1 - smooth(intro * 1.5))); gold.style.opacity = up * smooth(sun * 1.3);
  pen.save();
  pen.beginPath(); pen.rect(0, 0, W, arc.y); pen.clip();

  const drawn = [...links.values()].filter((l) => l.drawn > 0.01).sort((a, b) => a.main - b.main || b.score - a.score);
  pen.globalCompositeOperation = "multiply";
  for (const l of drawn) { // a thin wash between each string and the rim
    const s = genes.get(l.source), g = genes.get(l.target), alpha = l.a * smooth(l.drawn * 3 - 2) * (l.main ? 0.03 : 0.012) * (on ? 0.4 : 1) * (bare ? 0.8 : 1);
    if (alpha < 0.002) continue;
    pen.beginPath();
    for (const p of l.points) pen.lineTo(...p);
    for (let i = 16; i >= 0; i--) pen.lineTo(...place(mix(s.u, g.u, i / 16)));
    pen.fillStyle = css(blend(hour(0.25 + 0.75 * g.u), WHITE, 0.3), alpha); pen.fill();
  }
  pen.globalCompositeOperation = "source-over";
  pen.lineCap = pen.lineJoin = "round";
  for (const l of drawn) {
    const s = genes.get(l.source), g = genes.get(l.target), lit = on ? on === l.source || on === l.target : now === l.source && sun < 1;
    const alpha = l.a * (on ? (lit ? 1 : 0.1) : lit ? 1 : 0.42 + 0.42 * l.score);
    const fade = pen.createLinearGradient(...l.points[0], l.points[STEPS][0] + 0.01, l.points[STEPS][1]);
    fade.addColorStop(0, css(hour(s.u), alpha)); fade.addColorStop(0.5, css(hour((s.u + g.u) / 2), alpha)); fade.addColorStop(1, css(hour(g.u), alpha));
    pen.strokeStyle = fade; pen.lineWidth = ((l.main ? 1.2 : 1) + l.score * (l.main ? 2.5 : 1.9) + (lit ? 0.7 : 0)) * (bare ? 0.8 : 1);
    pen.beginPath();
    for (let i = 0; i <= l.drawn * STEPS; i++) pen.lineTo(...l.points[i]);
    const tip = along(l.points, l.drawn);
    if (l.drawn < 1) pen.lineTo(...tip);
    pen.stroke();
    // A spark leads each new string, and later ones keep travelling from cause to effect.
    const cycle = ((clock * 0.11 + l.shift) % 1) * 5, q = l.drawn < 1 ? l.drawn : cycle;
    if (!still && l.toA && q < 1 && (!on || lit)) {
      const [bx, by] = l.drawn < 1 ? tip : along(l.points, q), r = (l.drawn < 1 ? 3.2 : 2.2) + l.score * 1.4, c = hour(mix(s.u, g.u, q));
      pen.beginPath(); pen.arc(bx, by, r * 2.1, 0, 7); pen.fillStyle = css(c, 0.22); pen.fill();
      pen.beginPath(); pen.arc(bx, by, r, 0, 7); pen.fillStyle = css(blend(c, WHITE, 0.25)); pen.fill();
    }
  }
  pen.restore();

  // The sun's path: coloured where it has been, faint where it still has to go.
  const rim = (from, to, width, paint) => { for (let i = from * 90; i < to * 90; i++) { pen.beginPath(); pen.moveTo(...place(i / 90)); pen.lineTo(...place(Math.min(to, (i + 1.15) / 90))); pen.lineWidth = width; pen.strokeStyle = paint(i / 90); pen.stroke(); } };
  rim(0, Math.min(1, intro * 1.16), 1.2, () => css(INK, 0.16));
  if (sun > 0) rim(0, sun, 3, (u) => css(hour(u), 0.95 * veil));
  const shore = pen.createLinearGradient(0, 0, W, 0);
  shore.addColorStop(0, css(INK, 0)); shore.addColorStop(0.2, css(INK, 0.32)); shore.addColorStop(0.8, css(INK, 0.32)); shore.addColorStop(1, css(INK, 0));
  pen.fillStyle = shore; pen.fillRect(0, arc.y, W, 1.2);

  // The sun itself, cut by the horizon while it rises.
  pen.save();
  pen.globalAlpha = veil;
  pen.beginPath(); pen.rect(0, 0, W, sun < 0.001 ? arc.y : H); pen.clip();
  // Coral when it rises, gold once it is high; two clear rings of light and a wide glow around the disc.
  const size = bare ? 17 : 25, high = smooth(Math.sin(Math.PI * clamp(sun)) * 1.15), breath = still ? 0 : Math.sin(clock * 1.1) * 0.035;
  const ring = blend([255, 122, 74], [255, 190, 66], high), disc = (r, fill) => { pen.fillStyle = fill; pen.beginPath(); pen.arc(sx, sy, r, 0, 7); pen.fill(); };
  const halo = pen.createRadialGradient(sx, sy, size * 0.9, sx, sy, size * 4.6);
  halo.addColorStop(0, css(ring, 0.5)); halo.addColorStop(0.3, css(ring, 0.2)); halo.addColorStop(0.65, css(ring, 0.06)); halo.addColorStop(1, css(ring, 0));
  disc(size * 4.6, halo);
  disc(size * (2.15 + breath * 2), css(blend(ring, WHITE, 0.35), 0.26));
  disc(size * (1.52 + breath), css(blend(ring, WHITE, 0.45), 0.42));
  // White-hot in the middle, coloured at the rim; the foot of the disc keeps the red of the horizon a little longer.
  const face = pen.createRadialGradient(sx, sy - size * 0.16, 0, sx, sy, size);
  face.addColorStop(0, "#fffdf0"); face.addColorStop(0.38, css(blend([255, 236, 176], [255, 247, 205], high)));
  face.addColorStop(0.74, css(blend([255, 181, 96], [255, 220, 112], high))); face.addColorStop(1, css(blend([255, 120, 78], [255, 186, 66], high)));
  disc(size, face);
  const foot = pen.createLinearGradient(0, sy - size, 0, sy + size);
  foot.addColorStop(0.45, css([250, 96, 84], 0)); foot.addColorStop(1, css([250, 96, 84], mix(0.6, 0.12, high)));
  disc(size, foot);
  pen.restore();

  for (const g of genes.values()) {
    const since = clock - g.hit, r = (3.4 + (g.weight ? 1 + Math.sqrt(g.weight) * 1.05 : 0)) * (bare ? 0.72 : 1), c = hour(g.u);
    g.size = r; g.seen = g.a * born(g.u) * (on && !g.near ? 0.28 : 1);
    if (since < 1 && !still) {
      pen.beginPath(); pen.arc(...g.p, r + 18 * settle(since), 0, 7);
      pen.strokeStyle = css(c, 0.6 * (1 - since) * g.seen); pen.lineWidth = 1.6; pen.stroke();
    }
    const behind = clamp((Math.hypot(g.p[0] - sx, g.p[1] - sy) - size * 0.75) / (size * 0.5)); // the sun covers the gene it stands on
    pen.globalAlpha = g.seen * mix(1, behind, veil);
    pen.beginPath(); pen.arc(...g.p, r, 0, 7);
    pen.fillStyle = css(blend(WHITE, blend(c, INK, 0.12), g.lit)); pen.fill();
    pen.lineWidth = 1.6; pen.strokeStyle = css(blend(blend(c, INK, 0.3), WHITE, g.lit)); pen.stroke();
    pen.globalAlpha = 1;
  }
  reflect();
  if (bare) ribbon(); else placeNames();
  if (intro !== ends.at) { ends.at = intro; ends.forEach((el, k) => (el.style.opacity = born(k))); }
  sunDial.style.transform = `translate(${sx.toFixed(1)}px, ${Math.min(sy, arc.y).toFixed(1)}px)`;
  describe();
}

// Still water below the horizon mirrors the sky in thin, slightly shifted bands.
function reflect() {
  const band = 3, squash = 3.4;
  pen.save();
  const depth = Math.min(arc.water, 104);
  for (let d = 2; d < depth; d += band) {
    const shift = still ? 0 : Math.sin(d * 0.45 + clock * 1.7) * (0.6 + d * 0.035), from = arc.y - (d + band) * squash;
    if (from < 0) break;
    pen.globalAlpha = 0.34 * (1 - d / depth) ** 1.4;
    pen.drawImage(strings, 0, from * density, W * density, band * squash * density, shift, arc.y + d, W, band);
  }
  pen.restore();
}

function placeNames() {
  const step = (Math.PI * Math.hypot(arc.rx, arc.ry)) / Math.SQRT2 / (order.length - 1), base = clamp(step * 0.52, 13, 18);
  for (const g of genes.values()) {
    const k = g.toA ? Math.exp(-(((g.u - sun) * (order.length - 1)) ** 2) / 0.7) : 0; // the name under the sun steps out and grows
    const lift = Math.max(g.size + 9, 33 * k), [px, py] = place(g.u, lift), [qx, qy] = g.p, left = g.u < 0.5;
    const angle = (Math.atan2(py - qy, px - qx) * 180) / Math.PI + (left ? 180 : 0);
    g.label.style.color = "";
    g.label.style.fontSize = `${(base * (g.name === main ? 1.35 : g.acts ? 1.08 : 1)).toFixed(1)}px`;
    g.label.style.transform = `translate(${px.toFixed(1)}px, ${py.toFixed(1)}px) rotate(${angle.toFixed(2)}deg) scale(${(1 + 0.4 * k).toFixed(3)}) translate(${left ? "-100%" : "0"}, -52%)`;
    g.label.style.opacity = g.seen * mix(0.5, 1, g.lit);
    g.label.style.pointerEvents = g.toA ? "auto" : "none";
  }
}

// The phone's ribbon: the gene under the sun in the middle, those before it on the left and those after it on the right.
function ribbon() {
  const at = clamp(sun) * (order.length - 1), row = order.map((name) => genes.get(name));
  let x0 = 0;
  for (const g of row) {
    g.label.style.fontSize = "20px"; g.label.style.pointerEvents = "none";
    g.wide ??= g.label.offsetWidth;
    g.mid = x0 + g.wide / 2; x0 += g.wide + 22;
  }
  const i = Math.min(Math.floor(at), row.length - 2), middle = mix(row[i].mid, row[i + 1].mid, at - i), wide = mix(row[i].wide, row[i + 1].wide, at - i);
  for (const g of genes.values()) {
    if (!g.toA) { g.label.style.opacity = 0; continue; }
    const d = g.i - at, k = Math.exp(-d * d * 3), grow = mix(0.9, 2.1, k), px = W / 2 + g.mid - middle + clamp(d, -1, 1) * wide * 0.58;
    g.label.style.transform = `translate(${px.toFixed(1)}px, ${(arc.y + 84).toFixed(1)}px) scale(${grow.toFixed(3)}) translate(-50%, -50%)`;
    g.label.style.opacity = g.a * clamp(intro * 2.4 - 0.4) * clamp(1.15 - Math.abs(px - W / 2) / (W * 0.52)) * mix(0.75, 1, k);
    g.label.style.color = css(blend(hour(g.toU), INK, 0.3));
  }
}

// ---------- the map ----------
const spanY = Math.max(...y) - Math.min(...y);
const mapScale = () => Math.min((mw - 18) / 2, (mh - 18) / spanY);
function drawMap() {
  const s = mapScale(), at = (i) => [mw / 2 + x[i] * s, mh / 2 - y[i] * s];
  ink.clearRect(0, 0, mw, mh);
  ink.globalAlpha = 0.6;
  for (let i = 0; i < N; i++) {
    ink.fillStyle = DAY[types_[type[i]]];
    ink.beginPath(); ink.arc(...at(i), 1.2, 0, 7); ink.fill();
  }
  ink.globalAlpha = 1;
  if (current < 0) return;
  ink.fillStyle = DAY[types_[type[current]]]; ink.strokeStyle = css(INK); ink.lineWidth = 2;
  ink.beginPath(); ink.arc(...at(current), 6, 0, 7); ink.fill(); ink.stroke();
}

// ---------- interaction ----------
const choose = (cell) => { touring = false; show(cell); };
const press = legend($("map-types"), types_, DAY, (t) => choose(tour.find((c) => type[c] === t)));
map.addEventListener("click", (e) => {
  const s = mapScale(), c = nearest((e.offsetX - mw / 2) / s, (mh / 2 - e.offsetY) / s, 0.09);
  if (c >= 0) choose(c);
});

let dragging = false, pointer = null, turning = null, touched = null;
const local = (e) => { const box = strings.getBoundingClientRect(); return [e.clientX - box.left, e.clientY - box.top]; };
function drag(e) {
  const [px, py] = local(e);
  if (turning) return hold(turning.sun - (px - turning.x) / (74 * (order.length - 1))); // the ribbon turns under the finger
  const c = (px - arc.x) / arc.rx, s = Math.max(0, (arc.y - py) / arc.ry);
  hold(1 - Math.atan2(s, c) / Math.PI);
}
function grab(e) {
  const [px, py] = local(e);
  dragging = true; turning = bare && py > arc.y + 40 ? { x: px, sun: clamp(sun) } : null;
  e.currentTarget.setPointerCapture(e.pointerId);
  drag(e);
}
for (const el of [sunDial, strings]) {
  // On a phone the whole sky moves the sun, but only for a sideways swipe: an upright one scrolls the page.
  el.addEventListener("pointerdown", (e) => { if (bare) touched = local(e); else if (el === sunDial) grab(e); });
  el.addEventListener("pointermove", (e) => {
    if (dragging) return drag(e);
    if (!touched) return;
    const [px, py] = local(e), dx = Math.abs(px - touched[0]), dy = Math.abs(py - touched[1]);
    if (dx > 8 && dx > dy) { touched = null; grab(e); }
  });
  for (const end of ["pointerup", "pointercancel"]) el.addEventListener(end, () => { touched = null; if (dragging) heldAt = clock; dragging = false; });
}
sunDial.addEventListener("keydown", (e) => {
  const step = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1, Home: -99, End: 99 }[e.key];
  if (!step) return;
  e.preventDefault();
  hold((genes.get(held ? order[Math.round(sunTo * (order.length - 1))] : under()).i + step) / (order.length - 1));
});

// Crossing a string with the pointer plucks it.
function pluck(px, py) {
  const from = pointer ?? [px, py], speed = Math.hypot(px - from[0], py - from[1]);
  pointer = [px, py];
  if (speed < 1) return;
  const turn = (a, b, c) => Math.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]));
  for (const l of links.values()) {
    if (!l.points || l.drawn < 1 || clock - l.pluck < 0.25) continue;
    for (let i = 4; i <= STEPS; i += 4) {
      const a = l.points[i - 4], b = l.points[i];
      if (turn(from, pointer, a) !== turn(from, pointer, b) && turn(a, b, from) !== turn(a, b, pointer)) { l.pluck = clock; l.force = clamp(speed * 0.5, 4, 13); break; }
    }
  }
}
strings.addEventListener("pointermove", (e) => { if (!still && !dragging) pluck(...local(e)); });
let reading = false; // the tour waits while someone is looking closely
plate.addEventListener("pointerenter", () => (reading = true));
plate.addEventListener("pointerleave", () => { reading = false; pointer = null; });

// ---------- loop ----------
const run = loop((dt) => { clock += dt; approach(dt); advance(dt); draw(dt); }, () => { density = Math.max(1, density * 0.75); resize(); });
document.fonts.load("italic 17px Spectral").then(() => {
  resize();
  new ResizeObserver(resize).observe(plate);
  new IntersectionObserver(([entry]) => {
    if (!entry.isIntersecting) { if (!still && opened && entry.boundingClientRect.top > 0) rewind(); return run.stop(); }
    if (current < 0) show(focusedCell() >= 0 ? focusedCell() : tour[2]);
    run.start();
  }).observe(plate);
});
