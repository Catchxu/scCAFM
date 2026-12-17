// The 3,696 E15.5 mouse pancreas cells and their scCAFM networks, unpacked from data/cells.bin.
import meta from "../data/cells.json";
import bytes from "../data/cells.bin";

const types = { i16: Int16Array, u16: Uint16Array, u8: Uint8Array };
const read = ({ type, offset, length }) =>
  new types[type](bytes.buffer.slice(bytes.byteOffset + offset, bytes.byteOffset + offset + length * types[type].BYTES_PER_ELEMENT));

const a = Object.fromEntries(Object.entries(meta.arrays).map(([k, spec]) => [k, read(spec)]));

export const N = meta.n;
export const genes = meta.genes;
export const types_ = meta.types;
export const tour = meta.tour;
export const regulators = meta.regulators;
export const type = a.type;
export const pseudotime = a.pseudotime;

// UMAP coordinates scaled so that the longer side spans [-1, 1].
export const x = Float32Array.from(a.x, (v) => v / 32767);
export const y = Float32Array.from(a.y, (v) => v / 32767);

// Strongest edges of one cell: regulator, target, score in [0, 1], and both causal ranks.
export function network(cell, count = meta.edges) {
  const edges = [];
  for (let k = cell * meta.edges; k < cell * meta.edges + count; k++) {
    edges.push({
      source: genes[a.source[k]],
      target: genes[a.target[k]],
      score: a.score[k] / 255,
      sourceRank: a.sourceRank[k],
      targetRank: a.targetRank[k],
    });
  }
  return edges;
}

// How strongly one regulator acts in each cell, scaled to [0, 1] across cells.
export const activity = (index) => a.activity.subarray(index * N, (index + 1) * N);

export function nearest(px, py, maxDistance = Infinity) {
  let best = -1, d2 = maxDistance ** 2;
  for (let i = 0; i < N; i++) {
    const d = (x[i] - px) ** 2 + (y[i] - py) ** 2;
    if (d < d2) (d2 = d), (best = i);
  }
  return best;
}
