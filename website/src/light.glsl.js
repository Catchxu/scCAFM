// The table top: where sunlight lands after it has passed the cell, the prism (SFM) and the lens (EFM).
// All positions are in flow coordinates: x runs with the light, y across it. `uFlip` turns the scene upright for phones.
export const COUNT = 14;

export const common = `
  uniform vec2 uTri[3]; uniform vec2 uExitA, uExitB, uEntry, uFocus, uCell; uniform vec4 uLens; // x, first y, last y, half width
  uniform float uCellR, uTray, uBeam, uFlip, uTime, uFront;
  vec2 flow(vec2 w) { return uFlip > 0.5 ? vec2(-w.y, -w.x) : w; }
  vec2 exitAt(float u) { return mix(uExitA, uExitB, u); }
  float lensAt(float u) { return mix(uLens.y, uLens.z, u); }
  vec3 hour(float u) { // violet, red and gold: the same clock as the sunrise
    u = clamp(u, 0.0, 1.0) * 4.0;
    vec3 a = vec3(0.310, 0.176, 0.549), b = vec3(0.651, 0.247, 0.525), c = vec3(0.863, 0.353, 0.400), d = vec3(0.933, 0.518, 0.259), e = vec3(0.945, 0.690, 0.185);
    return u < 1.0 ? mix(a, b, u) : u < 2.0 ? mix(b, c, u - 1.0) : u < 3.0 ? mix(c, d, u - 2.0) : mix(d, e, u - 3.0);
  }
  float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
  float noise(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y); }
  float cloud(vec2 p) { return noise(p) * 0.55 + noise(p * 2.1 + 7.0) * 0.3 + noise(p * 4.3 + 3.0) * 0.15; }
  float tray(vec2 p) { vec2 d = abs(p - uCell) - uTray + 0.12; return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0) - 0.12; }
  float triangle(vec2 p) {
    vec2 a = uTri[0], b = uTri[1], c = uTri[2], e0 = b - a, e1 = c - b, e2 = a - c, v0 = p - a, v1 = p - b, v2 = p - c;
    vec2 q0 = v0 - e0 * clamp(dot(v0, e0) / dot(e0, e0), 0.0, 1.0), q1 = v1 - e1 * clamp(dot(v1, e1) / dot(e1, e1), 0.0, 1.0), q2 = v2 - e2 * clamp(dot(v2, e2) / dot(e2, e2), 0.0, 1.0);
    float s = sign(e0.x * e2.y - e0.y * e2.x);
    vec2 d = min(min(vec2(dot(q0, q0), s * (v0.x * e0.y - v0.y * e0.x)), vec2(dot(q1, q1), s * (v1.x * e1.y - v1.y * e1.x))), vec2(dot(q2, q2), s * (v2.x * e2.y - v2.y * e2.x)));
    return -sqrt(d.x) * sign(d.y);
  }
  float lens(vec2 p) {
    float h = abs(uLens.y - uLens.z) * 0.5 + 0.32, w = uLens.w, r = (h * h + w * w) / (2.0 * w);
    p -= vec2(uLens.x, (uLens.y + uLens.z) * 0.5);
    return max(max(length(p - vec2(r - w, 0.0)) - r, length(p + vec2(r - w, 0.0)) - r), (abs(p.y) - h) * 0.9);
  }`;

export const tableVertex = `varying vec2 vP; void main() { vP = position.xy; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;

export const tableFragment = `
  varying vec2 vP; uniform float uOn[${COUNT}]; uniform float uStar;
  ${common}
  float shade(float d, float d0) { return 0.20 * (1.0 - smoothstep(-0.25, 0.85, d)) + 0.16 * (1.0 - smoothstep(-0.02, 0.22, d0)); }

  void main() {
    vec2 p = flow(vP), off = uFlip > 0.5 ? flow(vec2(0.26, -0.34)) : vec2(0.36, -0.34), q = p - off;
    float tri = triangle(p), len = lens(p), dish = tray(p);

    // A pale table. Light falls through a window in slanted bars, softened by distance.
    vec2 w = vec2(vP.x * 0.86 + vP.y * 0.5, vP.y * 0.86 - vP.x * 0.5);
    float pane = smoothstep(-0.7, 0.9, sin(w.x * 0.62 + uTime * 0.03 + 0.8 * noise(w * 0.35))) * (0.75 + 0.25 * cloud(w * vec2(0.5, 0.16) + uTime * 0.02));
    vec3 col = mix(vec3(0.905, 0.905, 0.968), vec3(0.968, 0.962, 0.988), pane);
    col += 0.010 * (hash(gl_FragCoord.xy) - 0.5);
    vec3 dusk = vec3(0.36, 0.30, 0.58);
    float s = max(max(shade(triangle(q), tri), shade(lens(q), len)), shade(tray(q), dish));
    s *= smoothstep(-0.03, 0.02, min(min(tri, len), dish));
    col = mix(col, dusk, s * 0.9);

    float lit = smoothstep(0.0, 0.7, uFront - p.x);


    // Sunlight from outside the picture, through the cell, on its way to the prism.
    if (p.x < uEntry.x + 0.6 && tri > -0.02) {
      float w = uBeam, y = abs(p.y - mix(uCell.y, uEntry.y, clamp((p.x - uCell.x) / (uEntry.x - uCell.x), 0.0, 1.0)));
      float morning = smoothstep(uCell.x - uTray, uCell.x - uTray - 2.6, p.x), after = smoothstep(uCell.x, uCell.x + uTray, p.x);
      float streak = 0.86 + 0.28 * noise(vec2(p.y * 34.0, p.x * 0.5 - uTime * 0.25));
      col = mix(col, vec3(1.0, 0.80, 0.50), 0.55 * morning * exp(-y * 1.5) * lit);
      col = mix(col, vec3(1.0, 0.86, 0.56), 0.62 * exp(-pow(y / (w * 2.1), 2.0)) * lit);
      col = mix(col, vec3(1.0, 0.992, 0.95), clamp((1.0 - smoothstep(w * 0.55, w * 1.12, y)) * streak, 0.0, 1.0) * lit * mix(1.0, 0.82, after));
    }

    // Which gene's light falls here, u from 0 (first cause) to 1 (last effect), and how far it has come.
    float u = -1.0, energy = 0.0;
    vec2 a = uExitA, b = uExitB;
    if (tri < 0.0) { // inside the glass the light is still separating
      vec2 d = p - uEntry, e = b - a; float den = d.x * e.y - d.y * e.x;
      vec2 k = a - uEntry; float t = (k.x * e.y - k.y * e.x) / den;
      u = (k.x * d.y - k.y * d.x) / den;
      energy = t > 0.0 ? 0.80 * smoothstep(0.05, 1.0, 1.0 / t) : 0.0;
    } else if (p.x < uLens.x && p.x > min(a.x, b.x)) {
      u = clamp((p.y - a.y) / (b.y - a.y), 0.0, 1.0);
      for (int i = 0; i < 6; i++) { vec2 x = exitAt(u); float s1 = clamp((p.x - x.x) / (uLens.x - x.x), 0.0, 1.0); u -= (mix(x.y, lensAt(u), s1) - p.y) / mix(b.y - a.y, uLens.z - uLens.y, s1); }
      energy = step(exitAt(clamp(u, 0.0, 1.0)).x, p.x) * 0.9;
    } else if (p.x >= uLens.x) {
      float k = (p.x - uLens.x) / (uFocus.x - uLens.x), v = 1.0 - k;
      v = abs(v) < 0.012 ? 0.012 : v;
      u = ((p.y - uFocus.y * k) / v - uLens.y) / (uLens.z - uLens.y);
      energy = k < 1.0 ? mix(0.9, 1.0, k) : 0.75 * exp(-(k - 1.0) * 3.4);
    }
    float inside = smoothstep(-0.018, 0.012, u) * smoothstep(1.018, 0.988, u);
    if (inside * energy > 0.001) {
      float n = clamp(u, 0.0, 0.9999) * ${COUNT}.0, f = fract(n), px = fwidth(n);
      float seam = px > 0.5 ? 1.0 : smoothstep(0.0, 0.10 + px, f) * smoothstep(1.0, 0.90 - px, f);
      float streak = noise(vec2(u * 120.0, p.x * 0.35 - uTime * 0.16)) * 0.6 + noise(vec2(u * 310.0, p.x * 0.8 + 4.0)) * 0.4;
      float on = uOn[int(n)];
      vec3 tint = hour((floor(n) + mix(0.5, f, 0.7)) / ${COUNT}.0);
      vec3 light = mix(tint, vec3(1.0, 0.97, 0.93), 0.02 + 0.17 * streak * streak + (1.0 - on) * 0.12);
      float alpha = inside * energy * lit * mix(0.28, 0.93, seam) * (0.88 + 0.12 * streak) * on;
      col = mix(col, light, clamp(alpha, 0.0, 1.0));
    }
    // Light spilling from the fan onto the table around it.
    if (tri > 0.0 && p.x > a.x - 0.5) {
      float k = clamp((p.x - uLens.x) / (uFocus.x - uLens.x), 0.0, 1.0), top = p.x < uLens.x ? mix(a.y, uLens.y, clamp((p.x - a.x) / (uLens.x - a.x), 0.0, 1.0)) : mix(uLens.y, uFocus.y, k), low = p.x < uLens.x ? mix(b.y, uLens.z, clamp((p.x - b.x) / (uLens.x - b.x), 0.0, 1.0)) : mix(uLens.z, uFocus.y, k);
      float over = max(p.y - top, 0.0), below = max(low - p.y, 0.0), reach = step(p.x, uFocus.x) * lit * smoothstep(a.x - 0.5, a.x + 0.6, p.x);
      if (over > 0.0) col = mix(col, hour(0.12), 0.30 * exp(-over * 3.2) * reach);
      if (below > 0.0 && p.x > b.x) col = mix(col, hour(0.95), 0.34 * exp(-below * 3.2) * reach);
    }
    // Thick glass gathers some light in the middle of its own shadow.
    float pool = smoothstep(0.16, -0.10, triangle(q) + 0.16) + smoothstep(0.12, -0.08, lens(q) + 0.10) + 0.7 * smoothstep(0.14, -0.10, tray(q) + 0.12);
    col = mix(col, vec3(1.0, 0.97, 0.93), 0.45 * min(pool, 1.0) * step(0.0, min(min(tri, len), dish)) * (1.0 - inside * step(0.01, energy)));

    // Where everything meets, a star: the cell's embedding.
    vec2 c = p - uFocus; float m = length(c);
    float rays = exp(-min(abs(c.x), abs(c.y)) * 26.0) * exp(-m * 1.25);
    col = mix(col, vec3(1.0, 0.84, 0.48), clamp(1.1 * exp(-m * 1.55), 0.0, 1.0) * uStar);
    col = mix(col, vec3(1.0, 0.995, 0.95), clamp(rays * 1.15 + smoothstep(0.30, 0.16, m) + 0.75 * exp(-m * 3.6), 0.0, 1.0) * uStar);

    gl_FragColor = vec4(pow(clamp(col, 0.0, 1.0), vec3(2.2)), 1.0); // the glass refracts this picture, so it is handed over in linear light
    #include <colorspace_fragment>
  }`;

// Dust in the light: each grain comes in with the sun and follows one gene's path to the star.
export const dustVertex = `
  attribute vec4 aGrain; uniform float uScale; varying float vA;
  ${common}
  void main() {
    float t = fract(aGrain.x + uTime * mix(0.022, 0.05, aGrain.y)), u = aGrain.z, x = mix(uCell.x - 3.0, uFocus.x, t), y;
    vec2 e = exitAt(u);
    if (x < uEntry.x) y = mix(uCell.y, uEntry.y, clamp((x - uCell.x) / (uEntry.x - uCell.x), 0.0, 1.0)) + (0.5 - u) * uBeam * 1.7;
    else if (x < e.x) y = mix(uEntry.y, e.y, (x - uEntry.x) / (e.x - uEntry.x));
    else if (x < uLens.x) y = mix(e.y, lensAt(u), (x - e.x) / (uLens.x - e.x));
    else y = mix(lensAt(u), uFocus.y, (x - uLens.x) / (uFocus.x - uLens.x));
    vA = smoothstep(0.0, 0.5, uFront - x) * smoothstep(0.0, 0.06, t) * smoothstep(1.0, 0.95, t) * (0.45 + 0.55 * sin(uTime * 1.3 + aGrain.w * 40.0));
    vec2 w = uFlip > 0.5 ? vec2(-y, -x) : vec2(x, y);
    gl_Position = projectionMatrix * modelViewMatrix * vec4(w, 0.05 + aGrain.w * 0.5, 1.0);
    gl_PointSize = uScale * mix(0.035, 0.085, aGrain.w * aGrain.w);
  }`;
export const dustFragment = `varying float vA; void main() { float d = length(gl_PointCoord - 0.5) * 2.0; float a = pow(max(1.0 - d, 0.0), 1.6) * max(vA, 0.0); gl_FragColor = vec4(vec3(1.0, 0.99, 0.95), a); }`;

// What lies on the glass itself: a window's reflection that slides with the viewer, and the darker, tinted band inside each edge.
export const sheenVertex = `varying vec2 vP; void main() { vP = position.xy; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;
export const sheenFragment = `
  varying vec2 vP; uniform vec2 uGaze; uniform float uLensShape;
  ${common}
  void main() {
    vec2 p = flow(vP); float d = -(uLensShape > 1.5 ? tray(p) : uLensShape > 0.5 ? lens(p) : triangle(p));
    float w = vP.x * 0.72 + vP.y * 0.69 + uGaze.x * 0.5 - uGaze.y * 0.35;
    float bars = smoothstep(0.02, 0.10, fract(w * 0.36)) * smoothstep(0.46, 0.30, fract(w * 0.36)) + 0.6 * smoothstep(0.56, 0.60, fract(w * 0.36)) * smoothstep(0.70, 0.64, fract(w * 0.36));
    float k = uLensShape > 0.5 ? 0.55 : 1.0;
    vec4 light = vec4(1.0, 1.0, 1.0, bars * mix(0.20, 0.05, smoothstep(0.0, 1.6, d)) * k + 0.05);
    float depth = exp(-d * 11.0 / k) * 0.42;
    vec3 tint = mix(vec3(0.42, 0.36, 0.72), vec3(0.86, 0.60, 0.62), 0.5 + 0.5 * sin(vP.x * 1.3 + vP.y * 2.1));
    float a = light.a + depth * (1.0 - light.a);
    vec3 col = (light.rgb * light.a + tint * depth * (1.0 - light.a)) / a;
    gl_FragColor = vec4(col, a * 0.9);
  }`;

// Fourteen genes as fourteen threads in the light: tangled when they leave the cell, in order once they are in the prism.
// position = (how far along, angle around the thread, which gene)
export const threadVertex = `
  uniform float uThin; varying float vU, vX, vT; varying vec3 vN; uniform float uOn[${COUNT}]; varying float vOn;
  ${common}
  float rnd(float i, float k) { return fract(sin(i * 12.9898 + k * 78.233) * 43758.5453); }
  vec3 strand(float t, float i) {
    float u = (i + 0.5) / ${COUNT}.0, from = uCell.x + uCellR * 0.86, s = clamp(t, 0.0, 1.0), wide = uTray * 0.46 * (0.42 + 0.58 * sin(3.1416 * min(s * 1.12, 1.0)));
    float a = s * 6.2832 * mix(1.0, 2.0, rnd(i, 1.0)) + 6.2832 * rnd(i, 2.0) + uTime * 0.22, b = s * 6.2832 * mix(1.6, 2.7, rnd(i, 3.0)) + 6.2832 * rnd(i, 4.0) - uTime * 0.16;
    float tidy = smoothstep(0.66, 1.0, s), y = mix(wide * (0.64 * sin(a) + 0.36 * sin(b)), (0.5 - u) * uBeam * 1.5, tidy);
    vec3 p = vec3(mix(from, uEntry.x, s), mix(uCell.y, uEntry.y, s) + y, 0.17 + 0.13 * cos(a + 1.3 * rnd(i, 5.0)) * (1.0 - tidy));
    if (t > 1.0) { float k = t - 1.0; p = mix(p, vec3(exitAt(u), 0.12), k); }
    return p;
  }
  void main() {
    float t = position.x, i = position.z; vec3 p = strand(t, i), along = normalize(strand(t + 0.004, i) - strand(t - 0.004, i)), side = normalize(cross(along, vec3(0.0, 0.0, 1.0))), up = cross(side, along);
    vec3 n = cos(position.y) * side + sin(position.y) * up;
    vOn = uOn[int(i)]; vU = (i + 0.5) / ${COUNT}.0; vX = p.x; vT = t;
    p += n * uThin * smoothstep(0.0, 0.07, t) * mix(1.0, 0.5, smoothstep(0.95, 1.1, t)) * mix(0.7, 1.0, vOn);
    vec3 w = uFlip > 0.5 ? vec3(-p.y, -p.x, p.z) : p; vN = uFlip > 0.5 ? vec3(-n.y, -n.x, n.z) : n;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(w, 1.0);
  }`;
export const threadFragment = `
  varying float vU, vX, vT, vOn; varying vec3 vN;
  ${common}
  void main() {
    if (vX > uFront) discard;
    vec3 n = normalize(vN), c = hour(vU) * (0.90 + 0.16 * n.z);
    float pulse = pow(0.5 + 0.5 * sin(vT * 9.0 - uTime * 2.2 + vU * 60.0), 10.0);
    c = mix(c, vec3(1.0, 0.97, 0.90), 0.45 * pulse + 0.35 * pow(max(dot(n, normalize(vec3(-0.5, 0.55, 0.67))), 0.0), 12.0));
    c = mix(vec3(0.93, 0.90, 0.95), c, 0.15 + 0.85 * smoothstep(0.2, 1.0, vOn));
    gl_FragColor = vec4(pow(clamp(c, 0.0, 1.0), vec3(2.2)), 1.0);
    #include <colorspace_fragment>
  }`;
