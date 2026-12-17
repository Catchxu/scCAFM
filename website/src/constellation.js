// Places one cell's network as a constellation: few crossings, open fans, and room for every name.
// Several force layouts are drawn up, the tidiest is kept, and its nodes are then nudged to lower the same cost.
import { forceSimulation, forceLink, forceManyBody, forceCollide, forceX, forceY } from "d3-force";

const RX = 1.2, RY = 0.95; // the ellipse the network fills

function generator(seed) {
  let s = seed;
  return () => ((s = (s * 16807) % 2147483647) / 2147483647);
}

function crosses(a, b, c, d) {
  const turn = (p, q, r) => (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x);
  return turn(a, b, c) * turn(a, b, d) < 0 && turn(c, d, a) * turn(c, d, b) < 0;
}
function gap(n, a, b) {
  const dx = b.x - a.x, dy = b.y - a.y, t = Math.max(0, Math.min(1, ((n.x - a.x) * dx + (n.y - a.y) * dy) / (dx * dx + dy * dy)));
  return Math.hypot(n.x - a.x - t * dx, n.y - a.y - t * dy);
}

export function crossings(links) {
  let count = 0;
  for (let i = 0; i < links.length; i++) for (let j = 0; j < i; j++) {
    const a = links[i], b = links[j];
    if (a.source !== b.source && a.target !== b.target && a.source !== b.target && a.target !== b.source &&
      crosses(a.source, a.target, b.source, b.target)) count++;
  }
  return count;
}

// Everything in the drawing that depends on where node `n` stands.
function cost(n, nodes, links) {
  let sum = 8 * Math.max(0, (n.x / RX) ** 2 + (n.y / RY) ** 2 - 1);
  sum += 14 * Math.max(0, Math.min(n.x - 0.16, n.y - 0.58)); // the cell's description sits in the lower right
  for (const m of nodes) {
    if (m === n) continue;
    const dx = Math.abs(m.x - n.x), dy = Math.abs(m.y - n.y), hubs = m.out && n.out;
    sum += (hubs ? 0.03 : 0.008) / (dx * dx + dy * dy + 0.002);
    if (dx < 0.34 && dy < 0.1) sum += 1.4 * (1 - dx / 0.34) * (1 - dy / 0.1); // names are wide and low
  }
  for (const l of links) {
    if (l.source !== n && l.target !== n) {
      const d = gap(n, l.source, l.target);
      if (d < 0.1) sum += 1.1 * (1 - d / 0.1);
    }
  }
  for (const l of n.links) {
    const { source: a, target: b } = l, other = a === n ? b : a, length = Math.hypot(a.x - b.x, a.y - b.y);
    sum += 0.9 * (length - 0.5) ** 2;
    for (const m of nodes) if (m !== a && m !== b) {
      const d = gap(m, a, b);
      if (d < 0.1) sum += 1.1 * (1 - d / 0.1);
    }
    for (const k of links) {
      if (k === l) continue;
      const shared = k.source === a || k.target === a ? a : k.source === b || k.target === b ? b : null;
      if (!shared) sum += crosses(a, b, k.source, k.target) ? 1.8 : 0;
      else { // links of one star open like a fan
        const p = shared === a ? b : a, q = k.source === shared ? k.target : k.source;
        const turn = Math.abs(Math.atan2(p.y - shared.y, p.x - shared.x) - Math.atan2(q.y - shared.y, q.x - shared.x));
        const angle = Math.min(turn, 2 * Math.PI - turn);
        if (angle < 0.3) sum += 0.5 * (1 - angle / 0.3) * (other === shared ? 1 : 0.5);
      }
    }
  }
  return sum;
}

function draft(names, edges, random) {
  const byName = new Map(names.map((id) => [id, { id, out: 0, weight: 0, links: [], x: (random() - 0.5) * 300, y: (random() - 0.5) * 240 }]));
  const links = edges.map((e) => {
    const source = byName.get(e.source), target = byName.get(e.target), link = { source, target, score: e.score };
    source.out++; source.weight += e.score; target.weight += e.score; source.links.push(link); target.links.push(link);
    return link;
  });
  const nodes = [...byName.values()];
  forceSimulation(nodes).randomSource(random)
    .force("link", forceLink(links).distance((l) => (l.target.links.length > 1 ? 62 : 46)).strength(0.35))
    .force("charge", forceManyBody().strength((n) => (n.out ? -260 : -110)))
    .force("collide", forceCollide(15)).force("x", forceX().strength(0.05)).force("y", forceY().strength(0.07))
    .stop().tick(160);
  const span = (k) => { const v = nodes.map((n) => n[k]), lo = Math.min(...v), hi = Math.max(...v); return [(lo + hi) / 2, (hi - lo) / 2 || 1]; };
  const [cx, hx] = span("x"), [cy, hy] = span("y");
  for (const n of nodes) { n.x = ((n.x - cx) / hx) * RX * 0.9; n.y = ((n.y - cy) / hy) * RY * 0.9; }
  return { nodes, links, total: nodes.reduce((s, n) => s + cost(n, nodes, links), 0) };
}

export function constellation(edges, drafts = 14, rounds = 90) {
  const random = generator(11), names = [...new Set(edges.flatMap((e) => [e.source, e.target]))];
  let best = null;
  for (let k = 0; k < drafts; k++) { const d = draft(names, edges, random); if (!best || d.total < best.total) best = d; }
  const { nodes, links } = best;
  for (let r = 0; r < rounds; r++) {
    const heat = 1 - r / rounds;
    for (const n of nodes) {
      const { x, y } = n, before = cost(n, nodes, links), step = 0.04 + 0.5 * heat ** 2, turn = random() * 6.2832, far = step * random();
      n.x = x + Math.cos(turn) * far; n.y = y + Math.sin(turn) * far;
      if (cost(n, nodes, links) - before > 0.25 * heat ** 2 * -Math.log(random() + 1e-9)) { n.x = x; n.y = y; }
    }
  }
  return { list: nodes, links };
}
