// Lights on a low bank in the river: each column is one score, mirrored in the water in front of it. Behind every bank, and between the banks where they stand in a column, the river's own water runs on.
export const COLUMNS = 18;
export const shoreVertex = `void main() { gl_Position = vec4(position.xy, 0.0, 1.0); }`;
export const shoreFragment = `
  uniform vec2 uSize; uniform float uRatio, uT, uRow, uLine, uTop, uNear, uUnit; uniform sampler2D uNoise;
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
  // The water of river.glsl.js as it is at its near edge: the same three ripples at one size, and the same colours.
  vec3 river(vec2 q) {
    vec2 p = q / uUnit;
    vec2 n = (N(p * vec2(0.42, 2.3) + vec2(uT * 0.10, uT * 0.42)).rg + N(p * mat2(0.95, 0.31, -0.31, 0.95) * vec2(0.95, 5.2) - vec2(uT * 0.22, uT * 0.60)).ba * 0.8 + N(p * mat2(0.97, -0.24, 0.24, 0.97) * vec2(2.1, 11.0) + vec2(-uT * 0.35, uT * 1.1)).rg * 0.55) / 2.35 - 0.5;
    vec3 c = mix(vec3(0.085, 0.058, 0.235), vec3(0.165, 0.110, 0.360), smoothstep(0.0, 0.45, uNear * exp(-(q.y + uTop) / 260.0) + n.y * 0.46));
    return c + vec3(0.95, 0.72, 0.78) * smoothstep(0.16, 0.34, n.y) * 0.04 + (N(gl_FragCoord.xy).r - 0.5) * 0.012;
  }
  void main() {
    vec2 q = vec2(gl_FragCoord.x, uSize.y * uRatio - gl_FragCoord.y) / uRatio - vec2(0.0, uTop); // pixels from the upper left of the rows
    if (q.y < 0.0) { gl_FragColor = vec4(river(q), 1.0); return; } // above the rows there is only water, and no lamp reaches it
    float last = floor((uSize.y - uTop) / uRow + 0.01) - 1.0, row = clamp(floor(q.y / uRow), 0.0, last), y = uLine - (q.y - row * uRow), deep = uRow - uLine;
    float bank = 9.0 + 13.0 * N(vec2(q.x * 0.011 + row * 40.0, 3.0)).r + 5.0 * N(vec2(q.x * 0.06, 9.0 + row)).g;
    vec3 c; float a = 0.0;
    if (y >= 0.0) { a = smoothstep(bank + 1.5, bank - 1.5, y) * 0.92; c = vec3(0.075, 0.048, 0.180) * a + lights(q.x, y, row); for (int i = 0; i < ${COLUMNS}; i++) { vec4 k = uCol[i]; if (k.y > 0.5 && abs(k.w - row) < 0.5) a = max(a, 0.75 * uTint[i].a * smoothstep(k.z + 0.8, k.z - 0.8, abs(q.x - k.x)) * smoothstep(k.y + 0.8, k.y - 0.8, y)); }
      { c += (river(q) + vec3(0.100, 0.062, 0.090) * exp(-max(y - bank, 0.0) / 46.0)) * (1.0 - a); a = 1.0; } } // the lamps light the water behind the bank as they do in front
    else {
      float d = -y, z = d / (1.0 + d * 0.004); vec2 w = (N(vec2(q.x * 0.018 + uT * 0.10, z * 0.30 - uT * 0.9)).rg + N(vec2(q.x * 0.05 - uT * 0.2, z * 0.62 - uT * 1.5)).ba * 0.7) / 1.7 - 0.5;
      float fade = exp(-d / (deep * 0.52)) * smoothstep(deep, deep * 0.55, d);
      c = lights(q.x + w.x * (5.0 + d * 0.22), d * 1.15 + w.y * (6.0 + d * 0.30), row) * 0.62 * fade * (0.72 + 1.1 * w.y);
      a = smoothstep(deep, deep * 0.35, d); float s = smoothstep(0.10, 0.30, w.y) * 0.07;
      c += (mix(vec3(0.200, 0.130, 0.340), vec3(0.070, 0.045, 0.190), smoothstep(0.0, deep * 0.8, d)) + s) * a + vec3(0.55, 0.38, 0.55) * exp(-d / 1.6) * 0.30;
      if (row < last - 0.5) { c += river(q) * (1.0 - a); a = 1.0; } // the water runs on to the next bank; after the last one it gives way to the night
    }
    gl_FragColor = vec4(c, a);
  }`;
