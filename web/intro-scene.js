const environmentVertex = `
attribute vec2 a_corner;
varying vec2 v_ndc;
void main() {
  v_ndc = a_corner;
  gl_Position = vec4(a_corner, 0.0, 1.0);
}`;

const environmentFragment = `
precision highp float;
varying vec2 v_ndc;
uniform vec3 u_aspectCenter;
uniform vec2 u_look;
uniform vec2 u_previewSize;
uniform vec2 u_pixelStep;
uniform float u_roll;
uniform float u_time;
uniform float u_entry;
uniform float u_build;

void main() {
  vec2 fromCenter = v_ndc - u_aspectCenter.yz;
  vec2 aspect = vec2(u_aspectCenter.x, 1.0);
  mat2 unroll = mat2(cos(u_roll), -sin(u_roll), sin(u_roll), cos(u_roll));
  vec2 uv = unroll * (fromCenter * aspect);
  vec2 sight = uv + u_look * 0.46 + vec2(0.0, 0.13);
  float horizon = sight.y + sight.x * 0.035;
  vec3 color = vec3(0.022, 0.031, 0.042);
  float haze = exp(-dot(sight * vec2(1.05, 3.25), sight * vec2(1.05, 3.25)));
  color += vec3(0.07, 0.19, 0.23) * haze * (0.38 + u_build * 0.43);
  float shaft = sight.x + 0.52 * sight.y - 0.19;
  float beam = exp(-shaft * shaft * 13.0) * smoothstep(-0.32, 0.38, horizon);
  float rays = pow(0.5 + 0.5 * sin(shaft * 53.0 + u_time * 0.22), 4.0);
  color += vec3(0.28, 0.17, 0.055) * beam * (0.57 + 0.28 * rays) * u_build;
  float scan = sight.x + 0.12 * sight.y - 0.79 * sin(u_time * 0.46);
  float scanBeam = exp(-scan * scan * 84.0) * exp(-0.85 * sight.x * sight.x);
  color += vec3(0.035, 0.09, 0.085) * scanBeam * smoothstep(-0.4, 0.6, sight.y) * u_build;
  float grain = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
  color += (grain - 0.5) * 0.018;
  float vignette = dot(v_ndc * vec2(0.48, 0.62), v_ndc * vec2(0.48, 0.62));
  // Open an aperture over the iframe. The geometry is composited over it below.
  vec2 edge = abs(uv / aspect) - u_previewSize;
  float inside = 1.0 - step(0.0, max(edge.x, edge.y));
  float opacity = 1.0 - inside * mix(0.73, 1.0, smoothstep(0.05, 0.54, u_entry));
  vec2 previewPixels = 2.0 * u_previewSize / u_pixelStep;
  float span = max(previewPixels.x, previewPixels.y);
  float beacon = step(0.5, span) * (1.0 - smoothstep(1.35, 8.0, span));
  vec2 offsetPixels = fromCenter / u_pixelStep;
  float radiusSquared = dot(offsetPixels, offsetPixels);
  float core = exp(-radiusSquared * 1.65) * beacon;
  float halo = exp(-radiusSquared * 0.21) * beacon * 0.22;
  float alpha = max(opacity, core);
  vec3 light = vec3(0.72, 1.0, 0.91) * (core + halo);
  gl_FragColor = vec4(min(vec3(alpha), color * (1.0 - vignette * 0.55) * opacity + light), alpha);
}`;

const fieldVertex = `
attribute vec3 a_position;
attribute vec3 a_detail;
attribute vec3 a_tangent;
uniform vec3 u_aspectCenter;
uniform vec2 u_look;
uniform vec2 u_pointer;
uniform vec3 u_pulse; // Path origin, elapsed seconds and relative intensity.
uniform float u_pixelHeight;
uniform vec2 u_projection;
uniform float u_magnification;
uniform float u_roll;
uniform float u_time;
uniform float u_build;
uniform float u_entry;
uniform float u_pointerStrength;
uniform float u_pixelRatio;
uniform float u_guide;
varying vec3 v_tint;
varying float v_alpha;
varying float v_cross;

vec3 orient(vec3 p, float yaw, float pitch) {
  p.xz = mat2(cos(yaw), -sin(yaw), sin(yaw), cos(yaw)) * p.xz;
  p.yz = mat2(cos(pitch), -sin(pitch), sin(pitch), cos(pitch)) * p.yz;
  return p;
}

void main() {
  float path = a_detail.x;
  float seed = a_detail.y;
  float group = a_detail.z;
  vec3 p = a_position;
  float stretch = mix(1.8, 1.24, smoothstep(0.55, 1.25, u_aspectCenter.x));
  v_cross = 0.0;
  // Light traces each fibre before its particles settle into focus behind it.
  float arrival = u_build * 1.26 - path;
  float assembly = smoothstep(-0.05, 0.25, arrival);
  float leadingLight = exp(-220.0 * (arrival - 0.06) * (arrival - 0.06))
    * (1.0 - smoothstep(0.84, 1.0, u_build));
  if (group < 2.5) {
    p.y *= stretch;
    if (u_guide < 0.5) {
      p.yz *= mix(1.07 + seed * 0.12, 1.0, assembly);
      p.y += sin(seed * 63.0 + u_time * 0.78 + path * 8.0)
        * (group > 1.5 ? 0.07 : 0.025);
    }
  }
  float yaw = u_look.x;
  float pitch = u_look.y - 0.09;
  p = orient(p, yaw, pitch);
  float depth = u_projection.x - p.z;
  vec2 local = p.xy * (u_projection.y / max(depth, 0.55));
  if (u_guide < 0.5) {
    float angle = seed * 120.0 + path * 23.0;
    vec2 drift = vec2(cos(angle), sin(angle));
    vec2 direction = normalize(local + drift * (0.2 + seed * 0.52));
    vec2 curl = vec2(-direction.y, direction.x);
    float departure = smoothstep(seed * 0.15, 0.64 + seed * 0.17, u_entry);
    local += (direction * (0.36 + seed * 0.91) + curl * sin(angle) * departure * 0.3) * departure;
  }
  vec2 aspect = vec2(u_aspectCenter.x, 1.0);
  local = mat2(cos(u_roll), sin(u_roll), -sin(u_roll), cos(u_roll)) * local;
  vec2 screen = local * u_magnification / aspect + u_aspectCenter.yz;
  vec2 mouse = (screen - u_pointer) * aspect;
  float proximity = exp(-dot(mouse, mouse) * 15.0) * u_pointerStrength;
  if (group < 2.5 && u_guide < 0.5) {
    float idle = 1.0 - smoothstep(0.0, 0.35, u_entry);
    screen += mouse * proximity * (0.32 + seed * 0.18) * idle / aspect;
  }
  gl_Position = vec4(screen, 0.0, 1.0);
  float signal = max(leadingLight, pow(max(0.0, sin(path * 28.0 - u_time * 2.35 + seed * 1.5)), 10.0));
  float scan = (p.x - 2.3 * sin(u_time * 0.46)) * 2.9;
  float scanHit = exp(-scan * scan);
  float fog = clamp(1.58 - depth * 0.17, 0.17, 1.0);
  vec3 cyan = vec3(0.15, 0.90, 1.0);
  vec3 amber = vec3(1.0, 0.62, 0.17);
  vec3 ivory = vec3(1.0, 0.97, 0.77);
  vec3 spectral = mix(mix(cyan, vec3(0.48, 0.48, 1.0), smoothstep(0.1, 0.53, path)),
    amber, smoothstep(0.44, 0.9, path));
  // A final sweep crosses the ribbon as the camera leaves for the workspace.
  float sweep = (path - (u_entry * 3.0 - 0.18)) * 8.0;
  if (group < 2.5) signal += exp(-sweep * sweep) * smoothstep(0.0, 0.07, u_entry);
  v_tint = mix(spectral, ivory, min(1.0, signal * 0.43 + scanHit * 0.26 + proximity * 0.56));
  v_alpha = fog * (0.48 + 0.49 * seed + 0.81 * signal + scanHit * 0.54 + proximity * 0.6)
    * assembly;
  float size = (1.38 + seed * seed * 4.0 + signal * 2.1 + proximity * 1.95) * fog;
  if (group > 1.5 && group < 2.5) {
    v_tint = mix(spectral, ivory, seed * seed * 0.65 + signal * 0.32);
    v_alpha *= 0.53 + 0.36 * signal;
    size = (7.0 + 17.0 * signal + 8.0 * scanHit) * fog;
  }
  if (group > 2.5) {
    v_tint = mix(cyan, amber, seed);
    v_alpha *= 0.33;
    size *= 0.85;
  }
  if (u_guide > 0.5) {
    v_tint = mix(spectral, ivory, signal * 0.36 + scanHit * 0.22);
    v_alpha = fog * (0.34 + leadingLight * 0.7 + signal * 0.58 + scanHit * 0.32)
      * smoothstep(-0.08, 0.08, arrival);
  }
  if (group < 2.5) v_alpha *= 0.16 + 0.84 * smoothstep(0.0, 0.12, min(path, 1.0 - path));
  if (u_guide > 1.5) {
    float age = max(0.0, u_pulse.y);
    float travelled = age * 0.46 + 0.095 * (1.0 - exp(-age * 6.0));
    float offset = abs(path - u_pulse.x) - travelled;
    float head = exp(-offset * offset * 2800.0);
    float wake = exp(-abs(offset) * 15.0) * (1.0 - smoothstep(0.00, 0.045, offset));
    vec3 tangent = orient(a_tangent * vec3(1.0, stretch, 1.0), yaw, pitch);
    vec2 along = tangent.xy * depth + p.xy * tangent.z;
    along = mat2(cos(u_roll), sin(u_roll), -sin(u_roll), cos(u_roll)) * along;
    vec2 normal = vec2(-along.y, along.x) / max(length(along), 0.001);
    float halfWidth = (2.8 + 9.5 * head + 3.5 * wake) * (0.55 + fog) * sqrt(u_pulse.z);
    gl_Position.xy += normal * seed * halfWidth * u_pixelHeight / aspect;
    v_cross = seed;
    v_tint = spectral;
    v_alpha = (head + wake * 0.72) * u_pulse.z * smoothstep(-0.035, 0.01, u_pulse.y)
      * (1.0 - smoothstep(1.1, 1.80, age));
  }
  gl_PointSize = max(1.0, size * u_pixelRatio * (1.0 + 0.65 * u_entry));
}`;

const fieldFragment = `
precision highp float;
uniform float u_guide;
varying vec3 v_tint;
varying float v_alpha;
varying float v_cross;
void main() {
  float falloff = 1.0;
  if (u_guide > 1.5) {
    float d = abs(v_cross);
    float core = exp(-d * d * 112.0);
    float glow = exp(-d * d * 5.5);
    vec3 light = mix(v_tint, vec3(1.0, 0.98, 0.89), core * 0.9);
    gl_FragColor = vec4(light, min(1.0, v_alpha * (core + 0.42 * glow)));
    return;
  }
  if (u_guide < 0.5) {
    float d = length(gl_PointCoord * 2.0 - 1.0);
    falloff = (0.65 * exp(-d * d * 4.8) + 0.35 * exp(-d * d * 13.0))
      * (1.0 - smoothstep(0.67, 1.0, d));
  }
  gl_FragColor = vec4(v_tint, clamp(v_alpha * falloff, 0.0, 1.0));
}`;

const tau = Math.PI * 2;
const spineSamples = 96;

function specimen() {
  let seed = 12094;
  const random = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  const points = [];
  const guides = [];
  const spines = [];
  const pulseStrips = [];
  const lanes = [];
  const strand = (t, phase, spread) => {
    // Open fans cross at an oblique waist. No strand winds around a central axis.
    const crossing = t - 0.54;
    const bend = Math.sin(t * Math.PI);
    const lane = Math.cos(phase) * spread;
    const depth = Math.sin(phase) * spread;
    return [
      -2.56 + 4.9 * t + 0.12 * depth * bend,
      0.66 * Math.sin(t * tau - 0.59) + 1.42 * crossing * lane + 0.19 * depth * bend,
      0.37 * Math.cos(t * Math.PI + 0.28) + (0.48 + 0.46 * bend) * depth + 0.32 * lane * bend,
    ];
  };
  for (let filament = 0; filament < 96; filament++) {
    const phase = tau * random();
    const spread = 0.32 + random() * 1.25;
    lanes.push([Math.cos(phase) * spread, Math.sin(phase) * spread]);
    const samples = Array.from({ length: spineSamples }, (_, i) => strand(i / (spineSamples - 1), phase, spread));
    for (let i = 0; i < spineSamples; i++) {
      const t = i / (spineSamples - 1);
      const pos = samples[i];
      spines.push(...pos);
      const prev = samples[Math.max(0, i - 1)], next = samples[Math.min(i + 1, spineSamples - 1)];
      const tangent = next.map((coord, axis) => coord - prev[axis]);
      for (const side of [-1, 1]) pulseStrips.push(...pos, t, side, 1, ...tangent);
    }
    for (let i = 0; i < 115; i++) {
      const t = (i + random()) / 115;
      const [x, y, z] = strand(t, phase, spread);
      points.push(x, y + (random() - 0.5) * 0.077, z + (random() - 0.5) * 0.077, t, random(), 1);
      // Sparse light blooms on the specimen itself brighten as the scan passes.
      if (filament % 4 === 0 && i % 7 === 0) points.push(x, y, z, t, filament / 96, 2);
    }
    if (filament % 3 === 0) {
      // Closely spaced fibres catch the same moving light at slightly different depths.
      for (const offset of [-0.024, 0, 0.024]) {
        const guidePhase = phase + offset;
        for (let i = 0; i < 83; i++) {
          guides.push(...strand(i / 83, guidePhase, spread), i / 83, 0, 1,
            ...strand((i + 1) / 83, guidePhase, spread), (i + 1) / 83, 0, 1);
        }
      }
    }
  }
  for (let i = 0; i < 610; i++) {
    points.push((random() - 0.5) * 11, (random() - 0.5) * 5, (random() - 0.5) * 6.5,
      random(), random(), 3);
  }
  const neighbours = lanes.map(([x, y], fibre) => lanes
    .map(([cx, cy], id) => ({ id, distance: Math.hypot(x - cx, y - cy) }))
    .filter(({ id }) => id !== fibre)
    .sort((a, b) => a.distance - b.distance)
    .slice(0, 2).map(({ id }) => id));
  return { points, guides, spines, pulseStrips, neighbours };
}

function program(gl, vertex, fragment) {
  const shaders = [];
  const result = gl.createProgram();
  try {
    for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
      const shader = gl.createShader(type);
      shaders.push(shader);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
      gl.attachShader(result, shader);
    }
    gl.linkProgram(result);
    if (!gl.getProgramParameter(result, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(result));
    return result;
  } catch (error) {
    gl.deleteProgram(result);
    throw error;
  } finally {
    shaders.forEach((shader) => gl.deleteShader(shader));
  }
}

function buffer(gl, data) {
  const result = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, result);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.STATIC_DRAW);
  return result;
}

export function createScene(gl) {
  const background = program(gl, environmentVertex, environmentFragment);
  const field = program(gl, fieldVertex, fieldFragment);
  const corners = buffer(gl, [-1, -1, 3, -1, -1, 3]);
  const { points, guides, spines, pulseStrips, neighbours } = specimen();
  const spineBuffer = buffer(gl, pulseStrips);
  const pulses = [];
  let lastView;

  function pulse(x, y, now) {
    if (!lastView) return;
    // Project the same centreline vertices that the pulse pass draws.
    const v = lastView;
    const yawC = Math.cos(v.yaw), yawS = Math.sin(v.yaw);
    const pitchC = Math.cos(v.pitch - 0.09), pitchS = Math.sin(v.pitch - 0.09);
    const rollC = Math.cos(v.roll), rollS = Math.sin(v.roll);
    const k = Math.min(1, Math.max(0, (v.aspect - 0.55) / 0.70));
    const stretch = 1.8 - 0.56 * k * k * (3 - 2 * k);
    let nearest = Infinity, selected = 0;
    for (let i = 0; i < spines.length; i += 3) {
      const px = spines[i], py = spines[i + 1] * stretch, pz = spines[i + 2];
      const side = yawC * px + yawS * pz;
      const back = yawC * pz - yawS * px;
      const up = pitchC * py + pitchS * back;
      const depth = v.distance - (pitchC * back - pitchS * py);
      const scale = v.focalLength * v.magnification / Math.max(depth, 0.55);
      const dx = scale * (rollC * side - rollS * up) - (x - v.centerX) * v.aspect;
      const dy = scale * (rollS * side + rollC * up) - (y - v.centerY);
      const distance = dx * dx + dy * dy;
      if (distance < nearest) { nearest = distance; selected = i; }
    }
    const sample = selected / 3;
    const fibre = Math.floor(sample / spineSamples);
    pulses.push({ fibres: [fibre, ...neighbours[fibre]], origin: (sample % spineSamples) / (spineSamples - 1), started: now });
  }
  const pointBuffer = buffer(gl, points);
  const guideBuffer = buffer(gl, guides);
  const corner = gl.getAttribLocation(background, "a_corner");
  const position = gl.getAttribLocation(field, "a_position");
  const detail = gl.getAttribLocation(field, "a_detail");
  const tangent = gl.getAttribLocation(field, "a_tangent");
  const baseUniforms = ["aspectCenter", "look", "time", "entry", "build", "roll"];
  const getUniforms = (shader, names) => Object.fromEntries(
    names.map((name) => [name, gl.getUniformLocation(shader, `u_${name}`)]),
  );
  const environment = getUniforms(background, [...baseUniforms, "previewSize", "pixelStep"]);
  const signal = getUniforms(field, [...baseUniforms, "pointer", "pulse", "projection",
    "magnification", "pixelRatio", "pixelHeight", "pointerStrength", "guide"]);
  gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

  function render(state) {
    lastView = state;
    const applyView = (uniforms) => {
      gl.uniform3f(uniforms.aspectCenter, state.aspect, state.centerX, state.centerY);
      gl.uniform2f(uniforms.look, state.yaw, state.pitch);
      gl.uniform1f(uniforms.time, state.time);
      gl.uniform1f(uniforms.entry, state.entry);
      gl.uniform1f(uniforms.build, state.build);
      gl.uniform1f(uniforms.roll, state.roll);
    };
    gl.disable(gl.BLEND);
    gl.useProgram(background);
    applyView(environment);
    gl.uniform2f(environment.previewSize, state.previewHalfWidth, state.previewHalfHeight);
    gl.uniform2f(environment.pixelStep, state.pixelStepX, state.pixelStepY);
    gl.bindBuffer(gl.ARRAY_BUFFER, corners);
    gl.enableVertexAttribArray(corner);
    gl.vertexAttribPointer(corner, 2, gl.FLOAT, false, 0, 0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.disableVertexAttribArray(corner);

    gl.enable(gl.BLEND);
    gl.useProgram(field);
    applyView(signal);
    gl.uniform2f(signal.pointer, state.x, state.y);
    gl.uniform2f(signal.projection, state.distance, state.focalLength);
    gl.uniform1f(signal.magnification, state.magnification);
    gl.uniform1f(signal.pixelRatio, state.ratio);
    gl.uniform1f(signal.pixelHeight, state.pixelStepY);
    gl.uniform1f(signal.pointerStrength, state.pointerStrength);
    gl.enableVertexAttribArray(position);
    gl.enableVertexAttribArray(detail);
    const bindVertices = (source, stride = 24) => {
      gl.bindBuffer(gl.ARRAY_BUFFER, source);
      gl.vertexAttribPointer(position, 3, gl.FLOAT, false, stride, 0);
      gl.vertexAttribPointer(detail, 3, gl.FLOAT, false, stride, 12);
    };
    bindVertices(guideBuffer);
    gl.uniform1f(signal.guide, 1);
    gl.drawArrays(gl.LINES, 0, guides.length / 6);
    bindVertices(pointBuffer);
    gl.uniform1f(signal.guide, 0);
    gl.drawArrays(gl.POINTS, 0, points.length / 6);
    while (pulses.length && state.now - pulses[0].started >= 2000) pulses.shift();
    if (pulses.length) {
      bindVertices(spineBuffer, 36);
      gl.enableVertexAttribArray(tangent);
      gl.vertexAttribPointer(tangent, 3, gl.FLOAT, false, 36, 24);
      gl.uniform1f(signal.guide, 2);
      for (const p of pulses) {
        const age = (state.now - p.started) / 1000;
        p.fibres.forEach((fibre, i) => {
          gl.uniform3f(signal.pulse, p.origin, age - i * 0.085, 0.38 ** i);
          gl.drawArrays(gl.TRIANGLE_STRIP, fibre * spineSamples * 2, spineSamples * 2);
        });
      }
      gl.disableVertexAttribArray(tangent);
    }
    gl.disableVertexAttribArray(position);
    gl.disableVertexAttribArray(detail);
  }
  return { render, pulse };
}
