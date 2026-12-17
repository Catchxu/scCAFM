// Dusk water of the fifth screen. The current follows the predicted vectors, and exists only where the data has them.
export const waterVertex = `varying vec2 vP; attribute vec2 aMap; void main() { vP = aMap; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;
export const waterFragment = `
  varying vec2 vP;
  uniform sampler2D uNoise, uFieldA, uFieldB; uniform vec4 uGrid; uniform vec2 uRes; uniform float uT, uWhich, uFlow, uSunX, uSun, uSpan, uFloor; uniform vec2 uReach;
  vec4 N(vec2 p) { return texture2D(uNoise, p / 256.0); }
  vec3 current(vec2 p) { vec2 uv = ((p - uGrid.xy) / uGrid.zw + 0.5) / 30.0; if (uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0) return vec3(0.0); vec4 c = mix(texture2D(uFieldA, uv), texture2D(uFieldB, uv), uWhich); return vec3(c.xy / max(c.z, 0.05), c.z); }
  float streak(vec2 p, vec2 d, vec2 side, float shift) { // noise smeared along the current
    float s = 0.0; vec2 q = p - d * shift;
    for (int k = -4; k <= 4; k++) s += N((q + d * float(k) * 0.20) * 3.4).r;
    return s / 9.0;
  }
  vec3 dusk(float v, float x) {
    vec3 c = mix(vec3(0.085, 0.058, 0.235), vec3(0.165, 0.110, 0.360), smoothstep(0.0, 0.45, v));
    c = mix(c, vec3(0.335, 0.205, 0.475), smoothstep(0.40, 0.95, v));
    float g = exp(-pow((x - uSunX) / 0.26, 2.0)) * smoothstep(0.28, 1.0, v);
    return mix(c, mix(vec3(0.930, 0.560, 0.500), vec3(1.0, 0.640, 0.400), uSun), g * (0.78 + 0.16 * uSun));
  }
  void main() {
    vec2 s = gl_FragCoord.xy / uRes, p = vP;
    vec2 n = (N(p * vec2(0.42, 2.3) + vec2(uT * 0.10, uT * 0.42)).rg + N(p * mat2(0.95, 0.31, -0.31, 0.95) * vec2(0.95, 5.2) - vec2(uT * 0.22, uT * 0.60)).ba * 0.8 + N(p * mat2(0.97, -0.24, 0.24, 0.97) * vec2(2.1, 11.0) + vec2(-uT * 0.35, uT * 1.1)).rg * 0.55) / 2.35 - 0.5;
    float far = max(1.0 - (1.0 - s.y) / uSpan, uFloor); // 1 at the horizon, 0 at the near edge of the distance
    vec3 col = dusk(far + n.y * 0.46, s.x + n.x * 0.16);
    col += vec3(0.95, 0.72, 0.78) * smoothstep(0.16, 0.34, n.y) * (0.04 + 0.20 * far);
    float lane = exp(-pow((s.x + n.x * 0.09 - uSunX) / (0.030 + 0.075 * (1.0 - far)), 2.0)) * smoothstep(uReach.x, uReach.y, far); // the sun's path on the water
    col += vec3(1.0, 0.66, 0.36) * uSun * lane * (0.14 + 0.90 * smoothstep(0.0, 0.22, n.y));
    vec3 f = current(p); float there = smoothstep(0.10, 0.85, f.z) * uFlow;
    if (there > 0.003) {
      vec2 d = f.xy / max(length(f.xy), 0.2), side = vec2(-d.y, d.x); float a = fract(uT * 0.42), b = fract(uT * 0.42 + 0.5);
      float l = mix(streak(p, d, side, (a - 0.5) * 2.4), streak(p + 31.7, d, side, (b - 0.5) * 2.4), abs(a * 2.0 - 1.0));
      l = smoothstep(0.50, 0.68, l); float low = smoothstep(0.50, 0.34, l);
      col = mix(col, col * 0.80, there * low * 0.5) + vec3(1.0, 0.82, 0.80) * l * there * 0.26;
    }
    gl_FragColor = vec4(col + (N(gl_FragCoord.xy).r - 0.5) * 0.012, 1.0);
  }`;

// A small light for every place on the map.
export const lightVertex = `
  attribute vec3 aTint; attribute vec2 aLit; attribute float aSeed; uniform float uT, uUnit, uFar, uWhich, uLit; varying vec3 vC; varying float vA;
  void main() { gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); gl_PointSize = uUnit * 1.5 * uFar / gl_Position.w;
    vC = aTint; vA = uLit * mix(0.30, 1.0, mix(aLit.x, aLit.y, uWhich)) * (0.86 + 0.14 * sin(uT * (0.8 + aSeed) + aSeed * 40.0)); }`;
export const lightFragment = `
  varying vec3 vC; varying float vA;
  void main() { vec2 q = (gl_PointCoord - 0.5) * 2.0; float r = length(q * vec2(1.0, 1.25));
    float core = smoothstep(0.20, 0.06, r), halo = pow(max(0.0, 1.0 - r), 2.6), tail = exp(-pow((q.x + 0.05 * sin(q.y * 16.0)) / 0.09, 2.0)) * smoothstep(0.80, 0.15, q.y) * step(0.0, q.y) * (0.55 + 0.45 * sin(q.y * 30.0));
    gl_FragColor = vec4((mix(vC, vec3(1.0), 0.22) * core + vC * halo * 0.34 + vC * tail * 0.16) * vA, 0.0); }`;

// The wake behind each lantern.
export const wakeVertex = `attribute float aA; uniform float uUnit, uFar; varying float vA; void main() { gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); gl_PointSize = uUnit * (0.20 + 0.22 * aA) * uFar / gl_Position.w; vA = aA; }`;
export const wakeFragment = `varying float vA; void main() { float r = length(gl_PointCoord - 0.5) * 2.0; gl_FragColor = vec4(vec3(1.0, 0.74, 0.42) * smoothstep(1.0, 0.2, r) * vA * 0.26, 0.0); }`;

// A paper lantern: lit paper on a dark float, its reflection, and its light on the water.
export const lanternVertex = `
  attribute vec2 aState; uniform float uT, uUnit, uFar, uSize; varying float vA, vS;
  void main() { vec4 p = vec4(position, 1.0); p.y += 0.03 * sin(uT * 1.7 + aState.y * 30.0); gl_Position = projectionMatrix * modelViewMatrix * p; gl_PointSize = uUnit * uSize * uFar / gl_Position.w; vA = aState.x; vS = aState.y; }`;
export const lanternFragment = `
  uniform float uT; varying float vA, vS;
  vec4 body(vec2 q) { // q: across, and up from the water; a lit paper box, a little wider at the top
    float flick = 0.95 + 0.05 * sin(uT * 7.0 + vS * 50.0), w = 0.130 + 0.030 * q.y / 0.42, x = q.x / w, y = q.y / 0.42;
    float paper = smoothstep(w, w - 0.012, abs(q.x)) * smoothstep(0.030, 0.040, q.y) * smoothstep(0.42, 0.408, q.y);
    float turn = 0.30 + 0.25 * sin(vS * 20.0), edge = abs(x - turn); // two faces of the box meet here
    vec3 c = mix(vec3(0.98, 0.47, 0.20), vec3(1.0, 0.95, 0.76), exp(-(x * x * 0.9 + pow((y - 0.34) / 0.46, 2.0))) * flick);
    c *= x > turn ? 0.86 : 1.0; c = mix(c, vec3(0.80, 0.36, 0.17), 0.45 * smoothstep(0.07, 0.02, edge) + 0.5 * smoothstep(0.90, 0.97, abs(x)) + 0.5 * smoothstep(0.955, 0.975, y));
    float base = smoothstep(0.172, 0.164, abs(q.x)) * smoothstep(-0.004, 0.004, q.y) * smoothstep(0.036, 0.030, q.y);
    c = mix(c, vec3(0.36, 0.17, 0.17), base); return vec4(c, max(paper, base));
  }
  void main() {
    vec2 q = vec2(gl_PointCoord.x - 0.5, 0.5 - gl_PointCoord.y) * vec2(2.0, 2.0); // water line through the middle
    vec4 b = vec4(0.0);
    if (q.y >= 0.0) b = body(q);
    else { float d = -q.y; b = body(vec2(q.x + 0.035 * sin(d * 34.0 - uT * 2.6 + vS * 9.0) * (0.3 + d * 2.0), d * 0.82)); b.a *= 0.62 * smoothstep(0.62, 0.05, d); b.rgb *= vec3(1.0, 0.82, 0.78); }
    float glow = pow(max(0.0, 1.0 - length(q * vec2(1.0, 1.0) - vec2(0.0, 0.12))), 2.4) * 0.26 + pow(max(0.0, 1.0 - length(q * vec2(1.0, 2.1) + vec2(0.0, 0.1))), 2.0) * 0.14;
    gl_FragColor = vec4(b.rgb * b.a + vec3(1.0, 0.56, 0.26) * glow * (1.0 - b.a), b.a) * vA;
  }`;
