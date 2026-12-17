// The sample: one cell in the path of the light, with a soft membrane, a nucleus and small bodies around it.
import * as THREE from "three";

const LIGHT = new THREE.Vector3(-0.62, 0.42, 0.66).normalize();
// A soft translucent body: clear in the middle, coloured where the eye looks along its skin.
const skinVertex = `
  uniform vec3 uShape; uniform float uTime, uSoft; varying vec3 vN, vW, vD;
  vec3 body(vec3 d) { return d * uShape * (1.0 + uSoft * (0.6 * sin(dot(d, vec3(1.9, 0.9, 0.5)) + 0.6 + uTime * 0.33) + 0.4 * sin(dot(d, vec3(-1.3, 2.4, 0.7)) * 1.25 + uTime * 0.27))); }
  void main() {
    vec3 d = normalize(position), a = normalize(cross(d, abs(d.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0))), b = cross(d, a), p = body(d);
    vN = mat3(modelMatrix) * normalize(cross(body(normalize(d + a * 0.01)) - p, body(normalize(d + b * 0.01)) - p));
    vec4 w = modelMatrix * vec4(p, 1.0); vW = w.xyz; vD = d; gl_Position = projectionMatrix * viewMatrix * w;
  }`;
const skinFragment = `
  uniform vec3 uBody, uRim, uLight, uAcross; uniform float uClear, uGrain, uStrands, uLit, uBand; varying vec3 vN, vW, vD;
  float hash(vec3 p) { return fract(sin(dot(p, vec3(127.1, 311.7, 74.7))) * 43758.5453); }
  float noise(vec3 p) { vec3 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(hash(i), hash(i + vec3(1, 0, 0)), f.x), mix(hash(i + vec3(0, 1, 0)), hash(i + vec3(1, 1, 0)), f.x), f.y),
      mix(mix(hash(i + vec3(0, 0, 1)), hash(i + vec3(1, 0, 1)), f.x), mix(hash(i + vec3(0, 1, 1)), hash(i + vec3(1, 1, 1)), f.x), f.y), f.z); }
  void main() {
    vec3 n = normalize(vN), v = normalize(cameraPosition - vW);
    float side = 1.0 - max(dot(n, v), 0.0), rim = pow(side, 2.4), day = 0.5 + 0.5 * dot(n, uLight);
    vec3 c = mix(uBody, uRim, rim) * mix(0.88, 1.06, day);
    float alpha = mix(uClear, 0.92, rim) + uGrain * (noise(vD * 9.0) - 0.5);
    if (uStrands > 0.0) { // the thread-like stuff of a nucleus
      vec3 q = vD * 4.2 + 1.6 * noise(vD * 3.0); float f = abs(noise(q) - 0.5) * 2.0, g = abs(noise(q * 1.9 + 5.0) - 0.5) * 2.0, dark = uStrands * max(smoothstep(0.30, 0.04, f), 0.7 * smoothstep(0.26, 0.04, g)) * (1.0 - rim);
      c = mix(c, uRim, dark); alpha = mix(alpha, 0.85, dark);
    }
    float through = uLit * exp(-pow(dot(vW, uAcross) / uBand, 2.0)) * (1.0 - rim); // sunlight passing through
    c = mix(c, vec3(1.0, 0.93, 0.80), 0.2 * through); c *= mix(0.86, 1.04, uLit);
    float skin = smoothstep(0.50, 0.68, side) * smoothstep(0.90, 0.74, side); // a pale line just inside the edge: the skin has a thickness
    c = mix(c, vec3(1.0), 0.42 * skin);
    float shine = pow(max(dot(reflect(-uLight, n), v), 0.0), 42.0);
    c = mix(c, vec3(1.0), 0.8 * shine); alpha = max(alpha, 0.8 * shine);
    alpha *= 1.0 - smoothstep(0.90, 1.0, side); // the edge melts into the light
    gl_FragColor = vec4(c, clamp(alpha, 0.0, 1.0));
    #include <colorspace_fragment>
  }`;

export function oneCell(radius, across, band) {
  const cell = new THREE.Group(), ball = new THREE.SphereGeometry(1, 72, 48), uTime = { value: 0 }, uLit = { value: 0 };
  const skin = (shape, body, rim, clear, { soft = 0, grain = 0, strands = 0, order = 1 } = {}) => {
    const m = new THREE.Mesh(ball, new THREE.ShaderMaterial({ vertexShader: skinVertex, fragmentShader: skinFragment, transparent: true, depthWrite: false, uniforms: {
      uTime, uShape: { value: new THREE.Vector3(...shape) }, uSoft: { value: soft }, uBody: { value: new THREE.Color(body) }, uRim: { value: new THREE.Color(rim) }, uClear: { value: clear }, uGrain: { value: grain }, uLight: { value: LIGHT }, uStrands: { value: strands }, uLit, uAcross: { value: across }, uBand: { value: band } } }));
    m.renderOrder = order; return m;
  };
  // Small bodies between the nucleus and the skin.
  for (const [x, y, a, l] of [[0.50, 0.50, 0.7, 0.17], [0.66, -0.10, 1.7, 0.15], [0.30, -0.66, 0.2, 0.17], [-0.62, -0.46, 2.3, 0.15], [-0.40, 0.70, 0.35, 0.15]]) {
    const m = skin([l, 0.075, 0.075], "#f59f88", "#d8587a", 0.85, { order: 1 }); m.position.set(x, y, 0.05); m.rotation.z = a; cell.add(m);
  }
  for (const [x, y, r] of [[0.72, 0.24, 0.045], [0.10, 0.80, 0.04], [-0.80, 0.14, 0.045], [-0.16, -0.78, 0.04], [0.56, -0.48, 0.05]]) {
    const m = skin([r, r, r], "#ffffff", "#a79ad8", 0.5, { order: 1 }); m.position.set(x, y, 0.05); cell.add(m);
  }
  const nucleus = new THREE.Group(); nucleus.position.set(-0.08, 0.04, 0.04); cell.add(nucleus);
  const core = skin([0.15, 0.14, 0.13], "#7a4fae", "#5b3795", 0.62, { order: 2 }); core.position.set(0.13, 0.1, 0.05); nucleus.add(core);
  nucleus.add(skin([0.50, 0.46, 0.40], "#c3a8ea", "#6a48b5", 0.66, { soft: 0.04, strands: 0.75, order: 2 }));
  cell.add(skin([1.03, 0.97, 0.66], "#f7b9cd", "#b565ae", 0.46, { soft: 0.07, grain: 0.14, order: 3 }));
  cell.scale.set(radius, radius, radius * 0.9);

  return { group: cell, update(time, lit) { uTime.value = time; uLit.value = lit; nucleus.rotation.z = 0.16 * Math.sin(time * 0.23); } };
}
