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
uniform vec2 u_ripple;
uniform float u_roll;
uniform float u_time;
uniform float u_entry;
uniform float u_build;
uniform float u_rippleAge;

void main() {
  vec2 fromCenter = v_ndc - u_aspectCenter.yz;
  vec2 aspect = vec2(u_aspectCenter.x, 1.0);
  mat2 unroll = mat2(cos(u_roll), -sin(u_roll), sin(u_roll), cos(u_roll));
  vec2 uv = unroll * (fromCenter * aspect);
  vec2 sight = uv + u_look * 0.46 + vec2(0.0, 0.13);
  float horizon = sight.y + sight.x * 0.035;
  float floorFade = smoothstep(-0.002, 0.12, -horizon);
  float distanceToFloor = 0.78 / max(-horizon, 0.02);
  vec2 floorPos = vec2(sight.x * distanceToFloor, distanceToFloor + u_entry * 2.3);
  vec2 grid = abs(fract(floorPos * vec2(0.64, 0.71) + 0.5) - 0.5);
  float floorGrid = 1.0 - smoothstep(0.005, 0.02 + distanceToFloor * 0.005, min(grid.x, grid.y));
  float tile = mod(floor(floorPos.x * 0.64) + floor(floorPos.y * 0.71), 2.0);

  vec3 color = vec3(0.022, 0.031, 0.042);
  float haze = exp(-dot(sight * vec2(1.05, 3.25), sight * vec2(1.05, 3.25)));
  color += vec3(0.07, 0.19, 0.23) * haze * (0.38 + u_build * 0.43);
  color += vec3(0.04, 0.10, 0.13) * floorFade * (floorGrid + tile * 0.13)
    * exp(-distanceToFloor * 0.25);
  float shaft = sight.x + 0.52 * sight.y - 0.19;
  float beam = exp(-shaft * shaft * 13.0) * smoothstep(-0.32, 0.38, horizon);
  float rays = pow(0.5 + 0.5 * sin(shaft * 53.0 + u_time * 0.22), 4.0);
  color += vec3(0.28, 0.17, 0.055) * beam * (0.57 + 0.28 * rays) * u_build;
  float scan = sight.x + 0.12 * sight.y - 0.79 * sin(u_time * 0.46);
  float scanBeam = exp(-scan * scan * 84.0) * exp(-0.85 * sight.x * sight.x);
  color += vec3(0.035, 0.09, 0.085) * scanBeam * smoothstep(-0.4, 0.6, sight.y) * u_build;
  vec2 reflection = vec2((sight.x - 0.33) * 2.6, (horizon + 0.37) * 4.8);
  color += vec3(0.17, 0.13, 0.055) * exp(-dot(reflection, reflection)) * floorFade
    * (0.28 + 0.1 * sin(floorPos.y * 36.0 - u_time * 1.4)) * u_build;
  vec2 ripple = (v_ndc - u_ripple) * vec2(u_aspectCenter.x, 1.0);
  float crest = (length(ripple) - u_rippleAge * 0.69) * 47.0;
  color += vec3(0.10, 0.19, 0.16) * exp(-crest * crest)
    * smoothstep(0.015, 0.12, u_rippleAge) * exp(-u_rippleAge * 1.9);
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
uniform vec3 u_aspectCenter;
uniform vec2 u_look;
uniform vec2 u_pointer;
uniform vec2 u_ripple;
uniform vec2 u_projection;
uniform float u_magnification;
uniform float u_roll;
uniform float u_time;
uniform float u_build;
uniform float u_entry;
uniform float u_pointerStrength;
uniform float u_rippleAge;
uniform float u_pixelRatio;
uniform float u_guide;
varying vec3 v_tint;
varying float v_alpha;

void main() {
  float path = a_detail.x;
  float seed = a_detail.y;
  float group = a_detail.z;
  vec3 p = a_position;
  float assembly = smoothstep(0.0, 0.77, u_build - path * 0.23);
  if (group < 2.5) {
    p.y *= mix(1.8, 1.0, smoothstep(0.55, 1.25, u_aspectCenter.x));
    if (u_guide < 0.5) {
      p.yz *= mix(1.45 + seed * 0.55, 1.0, assembly);
      p.y += sin(seed * 63.0 + u_time * 0.78 + path * 8.0)
        * (group > 1.5 ? 0.07 : 0.025);
    }
  }
  float yaw = u_look.x;
  float pitch = u_look.y - 0.09;
  p.xz = mat2(cos(yaw), -sin(yaw), sin(yaw), cos(yaw)) * p.xz;
  p.yz = mat2(cos(pitch), -sin(pitch), sin(pitch), cos(pitch)) * p.yz;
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
  vec2 wave = (screen - u_ripple) * aspect;
  float proximity = exp(-dot(mouse, mouse) * 15.0) * u_pointerStrength;
  float crest = length(wave) - u_rippleAge * 0.69;
  float pulse = exp(-crest * crest * 155.0) * exp(-u_rippleAge * 2.1);
  if (group < 2.5 && u_guide < 0.5) {
    float idle = 1.0 - smoothstep(0.0, 0.35, u_entry);
    screen += (mouse * proximity * (0.92 + seed * 0.4) + wave * pulse * 0.28) * idle / aspect;
  }
  gl_Position = vec4(screen, 0.0, 1.0);
  float signal = pow(max(0.0, sin(path * 28.0 - u_time * 2.35 + seed * 1.5)), 10.0);
  float scan = (p.x - 2.3 * sin(u_time * 0.46)) * 2.9;
  float scanHit = exp(-scan * scan);
  float fog = clamp(1.58 - depth * 0.17, 0.17, 1.0);
  vec3 cyan = vec3(0.15, 0.90, 1.0);
  vec3 amber = vec3(1.0, 0.62, 0.17);
  vec3 ivory = vec3(1.0, 0.97, 0.77);
  vec3 spectral = mix(mix(cyan, vec3(0.48, 0.48, 1.0), smoothstep(0.1, 0.53, path)),
    amber, smoothstep(0.44, 0.9, path));
  v_tint = mix(spectral, ivory, min(1.0, signal * 0.43 + scanHit * 0.26 + proximity * 0.56 + pulse));
  v_alpha = fog * (0.48 + 0.49 * seed + 0.81 * signal + scanHit * 0.54 + proximity * 0.6 + pulse * 0.95)
    * assembly;
  float size = (1.38 + seed * seed * 4.0 + signal * 2.1 + proximity * 1.95) * fog;
  if (group > 1.5 && group < 2.5) {
    v_tint = mix(spectral, ivory, seed * seed * 0.65 + signal * 0.32);
    v_alpha *= 1.22;
    size *= 1.18;
  }
  if (group > 2.5) {
    v_tint = mix(cyan, amber, seed);
    v_alpha *= 0.33;
    size *= 0.85;
  }
  if (u_guide > 0.5) {
    v_tint = mix(spectral, ivory, signal * 0.36 + scanHit * 0.22);
    v_alpha = fog * (0.35 + 0.49 * (1.0 - u_build) + signal * 0.39 + scanHit * 0.23 + pulse * 0.24);
    v_alpha *= group > 2.5 ? 0.3 : 1.0;
  }
  gl_PointSize = max(1.0, size * u_pixelRatio * (1.0 + 0.65 * u_entry));
}`;

const fieldFragment = `
precision highp float;
uniform float u_guide;
varying vec3 v_tint;
varying float v_alpha;
void main() {
  float falloff = 1.0;
  if (u_guide < 0.5) {
    float d = length(gl_PointCoord * 2.0 - 1.0);
    falloff = (0.65 * exp(-d * d * 4.8) + 0.35 * exp(-d * d * 13.0))
      * (1.0 - smoothstep(0.67, 1.0, d));
  }
  gl_FragColor = vec4(v_tint, clamp(v_alpha * falloff, 0.0, 1.0));
}`;

const tau = Math.PI * 2;

function specimen() {
  let seed = 12094;
  const random = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  const points = [];
  const guides = [];
  const strand = (t, phase, spread) => {
    const angle = phase + t * tau * 1.95;
    const envelope = (0.2 + 0.71 * Math.sin(Math.PI * t)) * spread;
    return [
      -2.58 + 4.93 * t + 0.21 * Math.cos(angle + t) * (1 - t),
      0.52 * Math.sin(t * tau * 1.16 - 0.63) + Math.cos(angle) * envelope,
      0.43 * Math.cos(t * tau + 0.25) + Math.sin(angle) * envelope * 1.1,
    ];
  };
  for (let filament = 0; filament < 96; filament++) {
    const phase = tau * random();
    const spread = 0.32 + random() * 1.25;
    for (let i = 0; i < 115; i++) {
      const t = (i + random()) / 115;
      const [x, y, z] = strand(t, phase, spread);
      points.push(x, y + (random() - 0.5) * 0.077, z + (random() - 0.5) * 0.077, t, random(), 1);
    }
    if (filament % 5 === 0) {
      for (let i = 0; i < 83; i++) {
        guides.push(...strand(i / 83, phase, spread), i / 83, 0, 1,
          ...strand((i + 1) / 83, phase, spread), (i + 1) / 83, 0, 1);
      }
    }
  }
  const orbit = (angle, radius) => [
    Math.cos(angle) * radius * 1.5,
    Math.sin(angle) * radius + Math.cos(angle) * 0.23,
    0.73 * Math.sin(angle + 0.65),
  ];
  for (let ring = 0; ring < 5; ring++) {
    const radius = 1.2 + ring * 0.19;
    for (let i = 0; i < 210; i++) {
      const angle = i / 210 * tau;
      const path = (1 + Math.cos(angle)) / 2;
      points.push(...orbit(angle, radius + (random() - 0.5) * 0.13), path, random(), 2);
      if (ring % 2 === 0 && i % 3 !== 0) {
        const next = angle + tau / 210;
        guides.push(...orbit(angle, radius), path, 0, 2,
          ...orbit(next, radius), (1 + Math.cos(next)) / 2, 0, 2);
      }
    }
  }
  for (let i = 0; i < 750; i++) {
    const angle = random() * tau;
    const radius = 1.32 + random() ** 2 * 0.94;
    points.push(...orbit(angle, radius), (1 + Math.cos(angle)) / 2, random(), 2);
  }
  for (let i = 0; i < 610; i++) {
    points.push((random() - 0.5) * 11, (random() - 0.5) * 5, (random() - 0.5) * 6.5,
      random(), random(), 3);
  }
  for (let i = 0; i < 12; i++) {
    const x = -4.5 + i * 0.8;
    guides.push(x, -1.62, -4, 0, 0, 3, x, -1.62, 2, 0, 0, 3);
    const z = -4.6 + i * 0.56;
    guides.push(-4.5, -1.62, z, 0, 0, 3, 4.3, -1.62, z, 0, 0, 3);
  }
  return { points, guides };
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
  const { points, guides } = specimen();
  const pointBuffer = buffer(gl, points);
  const guideBuffer = buffer(gl, guides);
  const corner = gl.getAttribLocation(background, "a_corner");
  const position = gl.getAttribLocation(field, "a_position");
  const detail = gl.getAttribLocation(field, "a_detail");
  const baseUniforms = ["aspectCenter", "look", "time", "entry", "build", "roll"];
  const getUniforms = (shader, names) => Object.fromEntries(
    names.map((name) => [name, gl.getUniformLocation(shader, `u_${name}`)]),
  );
  const environment = getUniforms(background, [...baseUniforms, "ripple", "rippleAge", "previewSize", "pixelStep"]);
  const signal = getUniforms(field, [...baseUniforms, "pointer", "ripple", "projection",
    "magnification", "pixelRatio", "pointerStrength", "rippleAge", "guide"]);
  gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

  return (state) => {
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
    gl.uniform2f(environment.ripple, state.rippleX, state.rippleY);
    gl.uniform1f(environment.rippleAge, state.rippleAge);
    gl.bindBuffer(gl.ARRAY_BUFFER, corners);
    gl.enableVertexAttribArray(corner);
    gl.vertexAttribPointer(corner, 2, gl.FLOAT, false, 0, 0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.disableVertexAttribArray(corner);

    gl.enable(gl.BLEND);
    gl.useProgram(field);
    applyView(signal);
    gl.uniform2f(signal.pointer, state.x, state.y);
    gl.uniform2f(signal.ripple, state.rippleX, state.rippleY);
    gl.uniform2f(signal.projection, state.distance, state.focalLength);
    gl.uniform1f(signal.magnification, state.magnification);
    gl.uniform1f(signal.pixelRatio, state.ratio);
    gl.uniform1f(signal.pointerStrength, state.pointerStrength);
    gl.uniform1f(signal.rippleAge, state.rippleAge);
    gl.enableVertexAttribArray(position);
    gl.enableVertexAttribArray(detail);
    const draw = (source, mode, count, isGuide) => {
      gl.bindBuffer(gl.ARRAY_BUFFER, source);
      gl.vertexAttribPointer(position, 3, gl.FLOAT, false, 24, 0);
      gl.vertexAttribPointer(detail, 3, gl.FLOAT, false, 24, 12);
      gl.uniform1f(signal.guide, isGuide);
      gl.drawArrays(mode, 0, count / 6);
    };
    draw(guideBuffer, gl.LINES, guides.length, 1);
    draw(pointBuffer, gl.POINTS, points.length, 0);
    gl.disableVertexAttribArray(position);
    gl.disableVertexAttribArray(detail);
  };
}
