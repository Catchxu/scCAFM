// Light and sand of the fourth screen: a sunlit wall, a shelf, and grains that can be poured from one set of jars into another.
export const JARS = 28;

export const common = `
  uniform vec4 uJar[${JARS}]; // centre x, floor y, half width, height (0 = no jar)
  uniform vec3 uFloors, uSun; uniform float uRows;
  float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
  float noise(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y); }
  float box(vec2 p, vec2 b, float r) { vec2 d = abs(p) - b + r; return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0) - r; }`;

export const wallVertex = `varying vec2 vP; void main() { vP = position.xy; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;
export const wallFragment = `
  varying vec2 vP; ${common}
  void main() {
    vec2 p = vP;
    // Late sun through a blind on the left: long slanted bands that widen and soften as they travel.
    vec2 w = vec2(p.x + 0.55 * p.y - uSun.x, p.y + 0.30 * p.x - uSun.y) / uSun.z;
    float far = clamp(w.x / 9.0, 0.0, 1.0), soft = mix(0.10, 0.30, far), f = abs(fract(w.y / 0.62) - 0.5);
    float pane = smoothstep(0.30 + soft, 0.30 - soft, f) * smoothstep(-0.25, 0.35, w.x) * smoothstep(9.4, 6.0, w.x) * smoothstep(-0.2, 0.1, w.y) * smoothstep(5.0, 4.5, w.y);
    pane = 0.10 + 0.85 * pane * (0.82 + 0.18 * noise(w * vec2(0.6, 0.3)));
    vec3 col = mix(vec3(0.915, 0.895, 0.955), vec3(0.998, 0.955, 0.895), pane);
    col += 0.012 * (noise(p * 46.0) - 0.5) + 0.010 * (hash(gl_FragCoord.xy) - 0.5);
    vec3 dusk = vec3(0.42, 0.31, 0.56); float s = 0.0;
    for (int i = 0; i < ${JARS}; i++) {
      vec4 j = uJar[i]; if (j.w <= 0.0) continue;
      vec2 c = p - vec2(j.x, j.y + j.w * 0.5), b = vec2(j.z, j.w * 0.5);
      float long_ = smoothstep(0.34, -0.10, box(c - vec2(0.40, -0.16), b, 0.08)), near = smoothstep(0.16, -0.05, box(c - vec2(0.10, -0.04), b, 0.08));
      s = max(s, 0.34 * long_ + 0.14 * near);
    }
    for (int r = 0; r < 3; r++) { if (float(r) >= uRows) break; // under each shelf
      float d = uFloors[r] - 0.16 - p.y; s = max(s, d > -0.2 ? 0.34 * exp(-max(d, 0.0) * 2.6) : 0.0); if (p.y < uFloors[r] && d < 0.5 && d > 0.0) s = max(s, 0.30 * exp(-d * 2.0)); }
    col = mix(col, dusk, s * mix(0.75, 1.0, pane));
    gl_FragColor = vec4(pow(clamp(col, 0.0, 1.0), vec3(2.2)), 1.0);
    #include <colorspace_fragment>
  }`;

export const shelfVertex = `varying vec3 vP, vN; void main() { vP = (modelMatrix * vec4(position, 1.0)).xyz; vN = normal; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;
export const shelfFragment = `
  varying vec3 vP, vN; uniform float uDepth; ${common}
  void main() {
    float top = step(0.5, vN.y), s = 0.0;
    for (int i = 0; i < ${JARS}; i++) { vec4 j = uJar[i]; if (j.w <= 0.0 || abs(j.y - vP.y) > 0.3) continue; s = max(s, smoothstep(0.22, -0.06, abs(vP.x - j.x - 0.10) - j.z)); }
    float sun = 0.5 + 0.5 * sin(vP.x * 0.78 + 0.5);
    vec3 col = top > 0.5 ? mix(vec3(0.95, 0.925, 0.965), vec3(1.0, 0.972, 0.925), sun) : mix(vec3(0.865, 0.83, 0.925), vec3(0.975, 0.915, 0.875), sun);
    if (top > 0.5) col = mix(col, vec3(0.48, 0.37, 0.62), 0.42 * s); else col *= 1.0 - 0.05 * s;
    gl_FragColor = vec4(pow(clamp(col, 0.0, 1.0), vec3(2.2)), 1.0);
    #include <colorspace_fragment>
  }`;

// One point per grain. Each flies from its old place to its new one; on the first pour it falls from above in a stream.
export const grainVertex = `
  attribute vec3 aFrom, aTo, aTone; attribute vec4 aWhen; // aWhen: delay, jar, visible before, visible after
  uniform float uT, uPour, uScale, uSize, uPeak, uFocus, uCap; varying vec3 vC; varying float vFade;
  void main() {
    float u = clamp((uT - aWhen.x) / 1.15, 0.0, 1.0), r = fract(aTone.z * 57.31); vec3 p;
    if (uPour > 0.5) { float f = u * u; p = vec3(mix(aFrom.x, aTo.x, smoothstep(0.55, 1.0, f)), mix(aFrom.y, aTo.y, f), aTo.z); }
    else {
      float e = u * u * (3.0 - 2.0 * u), side = smoothstep(0.16, 0.84, u);
      p = mix(aFrom, aTo, vec3(side, e, e)); p.y += (uPeak * (0.75 + 0.5 * r) - 0.5 * (aFrom.y + aTo.y) * 0.35) * 4.0 * u * (1.0 - u) * 0.5;
      p.x += 0.22 * sin(u * 6.2832 + r * 6.2832) * u * (1.0 - u) * 4.0;
    }
    float seen = mix(aWhen.z, aWhen.w, smoothstep(0.3, 0.7, u)) * (uPour > 0.5 ? step(0.0001, u) * (p.x < -1.6 ? smoothstep(uCap + 0.5, uCap, p.y) : 1.0) : 1.0);
    vC = aTone.x > 0.5 ? mix(vec3(0.37, 0.22, 0.64), vec3(0.67, 0.47, 0.85), aTone.y) : mix(vec3(0.89, 0.43, 0.25), vec3(0.985, 0.76, 0.40), aTone.y);
    vC *= 0.93 + 0.14 * aTone.z;
    vFade = uFocus < -0.5 ? 0.0 : (abs(aWhen.y - uFocus) < 0.5 ? 0.0 : 0.62) * u;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0); gl_PointSize = seen * uScale * uSize * (0.88 + 0.28 * r);
    if (seen < 0.01) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
  }`;
export const grainFragment = `
  varying vec3 vC; varying float vFade;
  void main() {
    vec2 q = gl_PointCoord * 2.0 - 1.0; float d = dot(q, q); if (d > 1.0) discard;
    vec3 n = vec3(q.x, -q.y, sqrt(1.0 - d)); float l = max(dot(n, normalize(vec3(-0.55, 0.62, 0.56))), 0.0);
    vec3 c = vC * (0.66 + 0.46 * l) + vec3(1.0, 0.92, 0.80) * 0.34 * pow(l, 14.0);
    c = mix(c, vec3(0.94, 0.90, 0.94), vFade);
    gl_FragColor = vec4(pow(clamp(c, 0.0, 1.0), vec3(2.2)), smoothstep(1.0, 0.72, d));
    #include <colorspace_fragment>
  }`;

// The face of the glass: tinted edges and the reflection of the window. aFace = place on the jar's face, aHalf = its half size.
export const faceVertex = `attribute vec2 aFace, aHalf; varying vec2 vF, vH, vP; void main() { vF = aFace; vH = aHalf; vP = position.xy; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;
export const faceFragment = `
  varying vec2 vF, vH, vP; ${common}
  void main() {
    float d = -box(vF, vH, 0.07); if (d < 0.0) discard;
    float w = vP.x * 0.80 + vP.y * 0.46, f = fract(w * 0.55), big = smoothstep(0.15, 0.5, vH.x);
    float bars = smoothstep(0.02, 0.08, f) * smoothstep(0.34, 0.24, f) + 0.6 * smoothstep(0.42, 0.45, f) * smoothstep(0.54, 0.49, f);
    float rim = exp(-d * 15.0), left = smoothstep(-vH.x + 0.16, -vH.x + 0.05, vF.x) * smoothstep(-vH.x + 0.015, -vH.x + 0.04, vF.x) * smoothstep(0.0, 0.12, vH.y - abs(vF.y));
    float light = bars * 0.13 * big + 0.55 * left * mix(0.6, 1.0, big) + 0.03;
    vec3 tint = mix(vec3(0.46, 0.36, 0.72), vec3(0.88, 0.58, 0.58), 0.5 + 0.5 * sin(vP.x * 1.1 + vP.y * 1.7));
    float dark = rim * 0.40, a = light + dark * (1.0 - light);
    gl_FragColor = vec4((vec3(1.0) * light + tint * dark * (1.0 - light)) / a, a);
  }`;
