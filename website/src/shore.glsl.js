// Lights on the far shore: each column is one score, mirrored in the water in front of it.
export const COLUMNS = 18;
export const shoreVertex = `void main() { gl_Position = vec4(position.xy, 0.0, 1.0); }`;
export const shoreFragment = `
  uniform vec2 uSize; uniform float uRatio, uT, uRow, uLine; uniform sampler2D uNoise;
  uniform vec4 uCol[${COLUMNS}]; uniform vec4 uTint[${COLUMNS}]; // x, height, half width, row; colour, strength
  vec4 N(vec2 p) { return texture2D(uNoise, p / 256.0); }
  vec3 lights(float x, float y, float row) {
    vec3 c = vec3(0.0);
    for (int i = 0; i < ${COLUMNS}; i++) {
      vec4 k = uCol[i]; if (k.y < 0.5 || abs(k.w - row) > 0.5) continue;
      float dx = abs(x - k.x), r = dx / k.z, in_ = smoothstep(k.z + 0.8, k.z - 0.8, dx) * smoothstep(k.y + 0.8, k.y - 0.8, y), up = clamp(y / k.y, 0.0, 1.0);
      vec3 t = uTint[i].rgb;
      c += uTint[i].a * (t * in_ * (0.42 + 0.50 * up) * (1.0 - 0.30 * r * r) + mix(t, vec3(1.0), 0.40) * in_ * exp(-r * r * 7.0) * (0.12 + 0.30 * up)
        + mix(t, vec3(1.0), 0.6) * in_ * smoothstep(k.y - 5.0, k.y - 2.0, y) * 0.7
        + t * exp(-max(dx - k.z, 0.0) / 11.0) * smoothstep(k.y + 34.0, k.y - 30.0, y) * 0.16 * (1.0 - in_)
        + t * exp(-length(vec2(dx, (y - k.y) * 1.2)) / 20.0) * 0.30);
    }
    return c;
  }
  void main() {
    vec2 q = vec2(gl_FragCoord.x, uSize.y * uRatio - gl_FragCoord.y) / uRatio; // pixels from the upper left
    float row = min(floor(q.y / uRow), floor(uSize.y / uRow + 0.01) - 1.0), y = uLine - (q.y - row * uRow), deep = uRow - uLine;
    float bank = 9.0 + 13.0 * N(vec2(q.x * 0.011 + row * 40.0, 3.0)).r + 5.0 * N(vec2(q.x * 0.06, 9.0 + row)).g;
    vec3 c; float a = 0.0;
    if (y >= 0.0) { a = smoothstep(bank + 1.5, bank - 1.5, y) * 0.92; c = vec3(0.075, 0.048, 0.180) * a + lights(q.x, y, row); for (int i = 0; i < ${COLUMNS}; i++) { vec4 k = uCol[i]; if (k.y > 0.5 && abs(k.w - row) < 0.5) a = max(a, 0.75 * uTint[i].a * smoothstep(k.z + 0.8, k.z - 0.8, abs(q.x - k.x)) * smoothstep(k.y + 0.8, k.y - 0.8, y)); } }
    else {
      float d = -y, z = d / (1.0 + d * 0.004); vec2 w = (N(vec2(q.x * 0.018 + uT * 0.10, z * 0.30 - uT * 0.9)).rg + N(vec2(q.x * 0.05 - uT * 0.2, z * 0.62 - uT * 1.5)).ba * 0.7) / 1.7 - 0.5;
      float fade = exp(-d / (deep * 0.52)) * smoothstep(deep, deep * 0.55, d);
      c = lights(q.x + w.x * (5.0 + d * 0.22), d * 1.15 + w.y * (6.0 + d * 0.30), row) * 0.62 * fade * (0.72 + 1.1 * w.y);
      a = 0.80 * smoothstep(deep, deep * 0.35, d); float s = smoothstep(0.10, 0.30, w.y) * 0.07;
      c += (mix(vec3(0.200, 0.130, 0.340), vec3(0.070, 0.045, 0.190), smoothstep(0.0, deep * 0.8, d)) + s) * a + vec3(0.55, 0.38, 0.55) * exp(-d / 1.6) * 0.30;
    }
    gl_FragColor = vec4(c, a);
  }`;
