// One sky stands behind the page. Scrolling is time: the stars go out, light climbs from the horizon, the day begins.
import { still } from "./theme.js";

const $ = (id) => document.getElementById(id);
const heavens = $("heavens"), stars = $("stars"), night = $("night"), ember = $("ember"), hero = $("hero"), stage = $("order"), bench = $("bench"), store = $("store"), river = $("river"), shore = $("shore"), garland = $("tutorials"), start = $("start"), sundown = $("sundown"), words = stage.querySelectorAll(".order-text, .order-note, .order-cells");

// Colours from the top of the sky down to the horizon at six moments.
const MOMENTS = [
  [0.00, "#150c36 #180e3b #1e1044 #27134c #331853 #3d1c58"],
  [0.28, "#1c1147 #2a1757 #432167 #672f73 #974677 #c96a72"],
  [0.52, "#54428f #80589b #ac709f #d68c9b #f2ab96 #ffc79a"],
  [0.76, "#beb0df #d5bddd #e8c8d5 #f6d3cb #fedec6 #ffe6c8"],
  [1.00, "#eef1fa #f0effa #f4edf6 #f8ebef #fbeae6 #fde8dc"],
  [2.00, "#eef0fb #f0f0fb #f2f1fb #f3f1fb #f4f2fb #f5f3fb"], // full daylight, behind the third screen
  [3.00, "#f3f0fb #f1eefa #f1edf8 #f3edf4 #f8edeb #fdeedd"], // late light, behind the fourth
  [3.50, "#efe6f7 #f1e2f0 #f4dfe8 #f8dbde #fbd9d0 #fed8c0"],
  [3.80, "#8f7cb8 #ad87b5 #c98fac #df9aa2 #eda897 #f5b58f"], // sunset, between the two
  [4.00, "#231850 #2c1d5e #3a2568 #4b2d70 #5c3576 #6b3d7a"], // dusk over the water
  [5.00, "#100a2c #150e38 #1d1346 #291a56 #3a2366 #512e72"], // night over the far shore
  [6.00, "#0d0827 #110b31 #160f3c #1b1347 #221751 #2c1d5b"], // deep night, where the lanterns hang
  [7.00, "#110a30 #130c35 #170f3d #1d1247 #251650 #2d1a58"], // the stars of the first screen again
].map(([at, row]) => [at, row.split(" ").map(toLab)]);

// Mixing in OKLab keeps the hues clean on the way from violet to peach.
function toLab(hex) {
  const [r, g, b] = [1, 3, 5].map((i) => { const c = parseInt(hex.slice(i, i + 2), 16) / 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; });
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b), m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b), s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s, 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s, 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s];
}
// A smooth curve through the values, so neither time nor height has a visible corner.
const curve = (a, b, c, d, t) => a.map((_, k) => 0.5 * (2 * b[k] + (c[k] - a[k]) * t + (2 * a[k] - 5 * b[k] + 4 * c[k] - d[k]) * t * t + (3 * b[k] - a[k] - 3 * c[k] + d[k]) * t ** 3));
const clamp = (t) => Math.max(0, Math.min(1, t));
const ease = (a, b, t) => ((t = clamp((t - a) / (b - a))), t * t * (3 - 2 * t));

const STOPS = 24;
function paint(p, e) { // e: how far the fifth screen has come up, straight from the scroll, so the sun never trails the page
  let i = 0;
  while (i < MOMENTS.length - 2 && p > MOMENTS[i + 1][0]) i++;
  const t = ease(MOMENTS[i][0], MOMENTS[i + 1][0], p) * 0.4 + clamp((p - MOMENTS[i][0]) / (MOMENTS[i + 1][0] - MOMENTS[i][0])) * 0.6;
  const row = MOMENTS[i][1].map((c, k) => c.map((v, n) => v + (MOMENTS[i + 1][1][k][n] - v) * t)), last = row.length - 1;
  const stops = Array.from({ length: STOPS + 1 }, (_, n) => {
    const h = (n / STOPS) * last, k = Math.min(last - 1, Math.floor(h)), [L, a, b] = curve(row[Math.max(0, k - 1)], row[k], row[k + 1], row[Math.min(last, k + 2)], h - k);
    return `oklab(${L.toFixed(4)} ${a.toFixed(4)} ${b.toFixed(4)})`;
  });
  heavens.style.background = `linear-gradient(${stops})`;
  night.style.opacity = 1 - ease(0, 0.4, p);
  ember.style.opacity = ease(0.12, 0.5, p) * (1 - ease(0.62, 1, p));
  const again = ease(6.2, 7, p), dark = 1 - ease(0.62, 0.66, p) + again * 0.4, light = ease(0.44, 0.72, p);
  // hero.js puts the stars out one by one before this layer goes.
  stars.style.opacity = dark; stars.style.visibility = dark ? "visible" : "hidden"; stars.classList.toggle("again", again > 0);
  hero.style.opacity = 1 - ease(0.16, 0.46, p);
  const sink = clamp((e - 0.05) / 0.85), set = { sink, lit: ease(0.02, 0.2, e) * (1 - ease(0.9, 1, e)), red: ease(0.2, 0.85, sink), glow: ease(0.08, 0.6, e) * (1 - ease(0.8, 1, e)) };
  for (const k in set) { const v = set[k].toFixed(3); if (sundown.dataset[k] !== v) sundown.style.setProperty(`--${k}`, (sundown.dataset[k] = v)); }
  for (const el of words) el.style.opacity = light; // the picture beside them is drawn by the sunrise itself, in order.js
}

let shown = -1, last = 0, moving = false;
export const dawn = () => clamp(shown); // how far the first night is over: 0 under the stars, 1 on the second screen
export const nightfall = () => clamp(shown - 3); // how far the fifth screen has come up: 0 by day, 1 at dusk
const enter = (el) => clamp(1 - el.getBoundingClientRect().top / innerHeight);
const target = () => {
  return clamp(scrollY / (stage.getBoundingClientRect().top + scrollY - parseFloat(getComputedStyle(stage).scrollMarginTop))) + enter(bench) + enter(store) + enter(river) + enter(shore) + enter(garland) + enter(start);
};
function follow(now) { // the light trails the scroll a little, which rounds off the steps of a mouse wheel
  const to = target(), k = still || shown < 0 ? 1 : 1 - Math.exp(-Math.min((now - last) / 1000, 0.05) * 8);
  last = now;
  shown += (to - shown) * k;
  if (Math.abs(to - shown) < 5e-4) { shown = to; moving = false; }
  paint(shown, enter(river));
  if (moving) requestAnimationFrame(follow);
}
function wake() { if (!moving) { moving = true; last = performance.now(); requestAnimationFrame(follow); } }
addEventListener("scroll", wake, { passive: true });
addEventListener("resize", wake);
follow(0);
