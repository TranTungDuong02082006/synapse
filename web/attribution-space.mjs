import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import { spatialLayout, nodeCaption, traceFlow } from "./spatial-layout.mjs";

const palette = { embedding: 0xf5bc79, feature: 0x87dce5, error: 0xc6a0db, logit: 0xfff0cd };
const UP = new THREE.Vector3(0, 1, 0);

function disposeGroup(group) {
  const geometries = new Set();
  const materials = new Set();
  const textures = new Set();
  group.traverse((object) => {
    if (object.geometry) geometries.add(object.geometry);
    for (const material of [object.material].flat().filter(Boolean)) {
      materials.add(material);
      if (material.map) textures.add(material.map);
    }
  });
  geometries.forEach((geometry) => geometry.dispose());
  materials.forEach((material) => material.dispose());
  textures.forEach(texture => texture.dispose());
  group.clear();
}

function createNodeCard(node, color, family) {
  const canvas = document.createElement("canvas");
  canvas.width = 768;
  canvas.height = 240;
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 4;
  const material = new THREE.MeshBasicMaterial({ map: texture, toneMapped: false, transparent: true });
  const geometry = new THREE.PlaneGeometry(3.8, 1.2);
  const group = new THREE.Group();
  const front = new THREE.Mesh(geometry, material);
  front.position.z = .025;
  const back = new THREE.Mesh(geometry, material);
  back.rotation.y = Math.PI;
  back.position.z = -.025;
  const body = new THREE.Mesh(new THREE.BoxGeometry(3.8, 1.2, .045),
    new THREE.MeshBasicMaterial({ color: 0x152c39, transparent: true, opacity: .9 }));
  group.add(body, front, back);
  const paint = (step, selected, onFlow) => {
    const context = canvas.getContext("2d");
    context.fillStyle = selected ? "#183c49" : "#0b1822";
    context.fillRect(0, 0, 768, 240);
    context.strokeStyle = selected ? "#b6eff6" : onFlow ? "#6ba5b5" : "#38515d";
    context.lineWidth = selected ? 8 : 4;
    context.strokeRect(3, 3, 762, 234);
    context.textAlign = "center";
    const caption = nodeCaption(node);
    let size = 58;
    context.font = `500 ${size}px ${family}`;
    while (context.measureText(caption).width > 660 && size > 24) {
      size -= 2;
      context.font = `500 ${size}px ${family}`;
    }
    context.fillStyle = new THREE.Color(color).getStyle();
    context.fillText(caption, 384, 106);
    context.font = `400 36px ${family}`;
    context.fillStyle = "#a9bec9";
    context.fillText(node.subtitle ?? (node.kind === "feature" ? `Layer ${node.layer ?? "?"}` : node.kind === "logit" ? "Answer token"
      : node.kind === "embedding" ? "Input token" : "Unexplained signal"), 384, 174);
    if (step >= 0) {
      context.textAlign = "left";
      context.font = `600 32px ${family}`;
      context.fillStyle = "#b6eff6";
      context.fillText(String(step + 1), 22, 45);
    }
    texture.needsUpdate = true;
  };
  paint(-1, false, false);
  return { group, faces: [front, back], paint, signature: null };
}

export class AttributionSpace {
  constructor(host, { onSelect, onFailure, onFlow, describe, environment = "scene", weighted = false }) {
    this.host = host;
    this.weighted = weighted; // edge thickness and brightness, and node size, follow the measured influence
    this.environmentStyle = environment; // "scene": the full chamber and tesseract cage; "clean": a faint floor grid only
    this.onSelect = onSelect;
    this.onFailure = onFailure;
    this.onFlow = onFlow;
    this.describe = describe;
    this.abort = new AbortController();
    this.cardFont = getComputedStyle(host).fontFamily;
    document.fonts.addEventListener("loadingdone", () => {
      if (!this.state) return;
      for (const { card } of this.nodes) card.signature = null;
      this.applyAppearance();
    }, { signal: this.abort.signal });
    this.reduced = matchMedia("(prefers-reduced-motion: reduce)");
    this.motion = !this.reduced.matches;
    this.active = true;
    this.inViewport = true;
    this.depth = 1;
    this.cardSize = 1.5;
    this.time = 0;
    this.lastTime = 0;
    this.keys = new Set();
    this.navigation = "orbit";
    this.flowFocus = true;
    this.isolated = false;
    this.routeStep = 0;
    this.raycaster = new THREE.Raycaster();
    this.raycaster.params.Line.threshold = .13;
    this.pointer = new THREE.Vector2();
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x05090e);
    this.scene.fog = new THREE.FogExp2(0x05090e, .0035);
    this.camera = new THREE.PerspectiveCamera(46, 1, .1, 500);
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 1.5));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.15;
    const canvas = this.renderer.domElement;
    canvas.className = "spatial-canvas";
    canvas.setAttribute("aria-label", "3D attribution graph. Left-drag moves the camera; right-drag looks around. Left-click selects a node. WASD flies, Q and E move down and up, Shift moves faster. Arrow keys look around. F focuses the node, P frames the path, brackets step along it, Home resets. Tab reaches graph controls.");
    canvas.tabIndex = 0;
    this.host.append(canvas);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = false;
    this.controls.enablePan = true;
    this.controls.rotateSpeed = 1.3;
    this.controls.zoomSpeed = 1.7;
    this.controls.mouseButtons.LEFT = null;
    this.controls.mouseButtons.RIGHT = null;
    this.controls.panSpeed = 1.6;
    this.controls.minDistance = 2;
    this.controls.maxDistance = 120;
    this.controls.addEventListener("change", () => this.invalidate());
    this.controls.addEventListener("start", () => { this.stopFollowing(); this.flight = null; });
    this.graphGroup = new THREE.Group();
    this.environment = new THREE.Group();
    this.scene.add(this.environment, this.graphGroup);
    this.composer = new EffectComposer(this.renderer);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), .5, .55, .85);
    if (environment === "clean") {
      this.bloom.strength = .32;
      this.bloom.radius = .36;
    }
    this.composer.addPass(this.bloom);
    this.composer.addPass(new OutputPass());
    const listen = (target, name, handler, options = {}) => target.addEventListener(name, handler, { ...options, signal: this.abort.signal });
    listen(canvas, "webglcontextlost", (event) => {
      event.preventDefault();
      this.setActive(false);
      this.onFailure("The 3D graphics context was lost. Switched to the 2D graph.");
    });
    listen(canvas, "pointerdown", (event) => {
      if (!event.isPrimary || ![0, 2].includes(event.button)) return;
      this.pointerStart = [event.clientX, event.clientY];
      this.pointerLast = [event.clientX, event.clientY];
      this.pointerGesture = { id: event.pointerId, button: event.button, moved: false, touch: event.pointerType === "touch" };
      if (event.pointerType !== "touch") {
        this.stopFollowing();
        this.flight = null;
        canvas.setPointerCapture(event.pointerId);
        canvas.focus({ preventScroll: true });
      }
    });
    listen(canvas, "pointermove", (event) => {
      const gesture = this.pointerGesture;
      if (gesture?.id === event.pointerId && !gesture.touch && event.buttons) {
        if (!gesture.moved) {
          if (Math.hypot(event.clientX - this.pointerStart[0], event.clientY - this.pointerStart[1]) <= 6) return;
          gesture.moved = true;
          canvas.removeAttribute("title");
          this.preview();
        }
        const dx = event.clientX - this.pointerLast[0];
        const dy = event.clientY - this.pointerLast[1];
        if (gesture.button === 2) {
          this.setNavigation("fly");
          this.look(dx * -.006, dy * -.006);
        } else {
          const right = new THREE.Vector3(1, 0, 0).applyQuaternion(this.camera.quaternion);
          const up = new THREE.Vector3(0, 1, 0).applyQuaternion(this.camera.quaternion);
          const speed = event.shiftKey ? .3 : .1;
          this.translate(right.multiplyScalar(-dx * speed).addScaledVector(up, dy * speed));
        }
        this.pointerLast = [event.clientX, event.clientY];
        canvas.style.cursor = gesture.button === 2 ? "crosshair" : "grabbing";
        return;
      }
      if (event.buttons || event.pointerType === "touch") return;
      const hit = this.pick(event);
      canvas.style.cursor = hit ? "pointer" : "grab";
      canvas.title = hit?.userData.description ?? "Left-drag to move / right-drag to look / scroll to travel";
      this.preview(hit?.userData.nodeId, hit?.userData.edgeIndex);
    });
    listen(canvas, "pointerleave", () => { canvas.removeAttribute("title"); this.preview(); });
    listen(canvas, "pointerup", (event) => {
      const gesture = this.pointerGesture;
      if (!gesture || gesture.id !== event.pointerId) return;
      this.pointerGesture = null;
      if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
      canvas.style.cursor = "grab";
      if (gesture.button !== 0 || gesture.moved || Math.hypot(event.clientX - this.pointerStart[0], event.clientY - this.pointerStart[1]) > 6) return;
      const hit = this.pick(event);
      if (hit) this.chooseEvidence(hit.userData.evidenceId);
    });
    for (const name of ["pointercancel", "lostpointercapture"]) listen(canvas, name, () => { this.pointerGesture = null; canvas.style.cursor = "grab"; });
    listen(canvas, "contextmenu", event => event.preventDefault());
    listen(canvas, "dblclick", (event) => {
      const hit = this.pick(event);
      if (hit?.userData.nodeId) this.focus(hit.userData.nodeId);
      else if (hit) this.focusPath();
    });
    listen(canvas, "wheel", event => {
      if (this.navigation !== "fly") return;
      event.preventDefault();
      this.stopFollowing();
      this.translate(this.camera.getWorldDirection(new THREE.Vector3()).multiplyScalar(-Math.sign(event.deltaY) * 6));
    }, { passive: false });
    listen(canvas, "keydown", (event) => {
      if (event.altKey || event.ctrlKey || event.metaKey) return;
      if (["KeyW", "KeyA", "KeyS", "KeyD", "KeyQ", "KeyE", "ShiftLeft", "ShiftRight"].includes(event.code)) {
        event.preventDefault();
        if (!event.code.startsWith("Shift")) { this.stopFollowing(); this.setNavigation("fly"); }
        if (event.shiftKey) this.keys.add("ShiftLeft");
        this.keys.add(event.code);
        this.invalidate();
        return;
      }
      if (["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(event.key)) {
        event.preventDefault();
        this.stopFollowing();
        if (this.navigation === "fly") { this.keys.add(event.code); this.invalidate(); return; }
        this.flight = null;
        const spherical = new THREE.Spherical().setFromVector3(this.camera.position.clone().sub(this.controls.target));
        spherical.theta += event.key === "ArrowLeft" ? .2 : event.key === "ArrowRight" ? -.2 : 0;
        spherical.phi += event.key === "ArrowUp" ? -.2 : event.key === "ArrowDown" ? .2 : 0;
        spherical.makeSafe();
        this.camera.position.copy(this.controls.target).add(new THREE.Vector3().setFromSpherical(spherical));
        this.controls.update();
      } else if (["+", "=", "-", "Home"].includes(event.key)) {
        event.preventDefault();
        if (event.key === "Home") this.reset();
        else this.zoom(event.key === "-" ? 1.2 : 1 / 1.2);
      } else if (["KeyF", "KeyP", "BracketLeft", "BracketRight"].includes(event.code)) {
        event.preventDefault();
        if (event.code === "KeyF") this.focus();
        else if (event.code === "KeyP") this.focusPath();
        else this.visitStep(this.routeStep + (event.code === "BracketLeft" ? -1 : 1));
      } else if (event.key === "Escape") {
        this.stopFollowing();
        this.keys.clear();
        this.setNavigation("orbit");
      }
    });
    listen(window, "keyup", event => this.keys.delete(event.code));
    listen(canvas, "blur", () => this.keys.clear());
    listen(window, "blur", () => { this.keys.clear(); this.stopFollowing(); });
    listen(document, "visibilitychange", () => {
      if (document.hidden) { this.keys.clear(); this.stopFollowing(); }
      this.invalidate();
    });
    listen(this.reduced, "change", () => {
      this.setMotion(!this.reduced.matches);
      this.host.dispatchEvent(new CustomEvent("space-motion", { detail: this.motion }));
    });
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(host);
    this.intersectionObserver = new IntersectionObserver(([entry]) => {
      this.inViewport = entry.isIntersecting;
      if (!this.inViewport) { this.keys.clear(); this.stopFollowing(); }
      this.invalidate();
    });
    this.intersectionObserver.observe(host);
  }

  buildEnvironment(radius) {
    disposeGroup(this.environment);
    const size = Math.max(16, radius * 1.65);
    if (this.environmentStyle === "clean") return this.buildCleanEnvironment(radius);
    const positions = [];
    const bright = [];
    const segment = (array, a, b) => array.push(...a, ...b);
    // Receding rectangular chambers evoke the tesseract's repeated rooms.
    // This scaffold is atmospheric, deliberately separate from graph data.
    for (let plane = -7; plane <= 7; plane++) {
      const z = plane * 5;
      const target = plane % 3 === 0 ? bright : positions;
      segment(target, [-size, -size * .65, z], [size, -size * .65, z]);
      segment(target, [-size, size * .65, z], [size, size * .65, z]);
      segment(target, [-size, -size * .65, z], [-size, size * .65, z]);
      segment(target, [size, -size * .65, z], [size, size * .65, z]);
      for (let i = -8; i <= 8; i++) {
        const x = i * size / 8;
        segment(positions, [x, -size * .65, z], [x, -size * .65, z + 5]);
        segment(positions, [x, size * .65, z], [x, size * .65, z + 5]);
        const y = i * size * .65 / 8;
        segment(positions, [-size, y, z], [-size, y, z + 5]);
        segment(positions, [size, y, z], [size, y, z + 5]);
      }
    }
    for (let i = -8; i <= 8; i++) {
      const x = i * size / 8;
      segment(positions, [x, -size * .65, -35], [x, size * .65, -35]);
      const y = i * size * .65 / 8;
      segment(positions, [-size, y, -35], [size, y, -35]);
    }
    const lines = (vertices, color, opacity) => {
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", new THREE.Float32BufferAttribute(vertices, 3));
      this.environment.add(new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({ color, transparent: true, opacity, depthWrite: false })));
    };
    lines(positions, 0x729ca8, .065);
    lines(bright, 0xcaa274, .12);
    const filaments = [];
    for (let i = 0; i < 12; i++) {
      const x = -size + i * .13;
      segment(filaments, [x, -size * .65, -36], [x, size * .65, 36]);
      segment(filaments, [-x, -size * .65, -36], [-x, size * .65, 36]);
      segment(filaments, [-size, size * .65 - i * .11, -36], [size, size * .65 - i * .11, 36]);
    }
    lines(filaments, 0xe4b773, .07);
    const atmosphere = new THREE.Mesh(new THREE.SphereGeometry(145, 24, 16), new THREE.ShaderMaterial({
      side: THREE.BackSide, depthWrite: false,
      vertexShader: `varying vec3 vDirection;
        void main() { vDirection = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
      fragmentShader: `varying vec3 vDirection;
        void main() {
          vec3 ray = normalize(vDirection);
          float haze = pow(max(0.0, 1.0 - abs(ray.y + .08)), 8.0);
          float gold = exp(-pow((ray.x + ray.y * .7 - .58) * 3.0, 2.0));
          float shafts = pow(.5 + .5 * sin((ray.x + ray.y * .7) * 120.0), 12.0);
          vec3 color = vec3(.002, .004, .008) + vec3(.006, .022, .032) * haze;
          color += vec3(.025, .015, .007) * gold * (.6 + shafts * .4);
          gl_FragColor = vec4(color, 1.0);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }`,
    }));
    atmosphere.renderOrder = -1;
    this.environment.add(atmosphere);
    // The inner/outer cubes and corner bridges are a projected hypercube.
    const cube = new THREE.BoxGeometry(size * 1.6, size, size * 1.6);
    const edges = new THREE.EdgesGeometry(cube);
    cube.dispose();
    const cage = new THREE.LineSegments(edges, new THREE.LineBasicMaterial({ color: 0xc4a37e, transparent: true, opacity: .13 }));
    cage.rotation.set(.12, .25, .08);
    this.environment.add(cage);
    const innerCube = new THREE.BoxGeometry(size * .9, size * .56, size * .9);
    const innerEdges = new THREE.EdgesGeometry(innerCube);
    innerCube.dispose();
    const inner = new THREE.LineSegments(innerEdges, new THREE.LineBasicMaterial({ color: 0xb8cfda, transparent: true, opacity: .1 }));
    inner.rotation.copy(cage.rotation);
    this.environment.add(inner);
    const bridges = [];
    for (const x of [-1, 1]) for (const y of [-1, 1]) for (const z of [-1, 1]) {
      const outer = new THREE.Vector3(x * size * .8, y * size * .5, z * size * .8).applyEuler(cage.rotation);
      const inside = new THREE.Vector3(x * size * .45, y * size * .28, z * size * .45).applyEuler(cage.rotation);
      bridges.push(...outer.toArray(), ...inside.toArray());
    }
    lines(bridges, 0xc4a37e, .14);
    const dust = [];
    let seed = 73;
    const random = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);
    for (let i = 0; i < 360; i++) dust.push((random() - .5) * size * 3, (random() - .5) * size * 2, (random() - .5) * 90);
    const dustGeometry = new THREE.BufferGeometry();
    dustGeometry.setAttribute("position", new THREE.Float32BufferAttribute(dust, 3));
    this.environment.add(new THREE.Points(dustGeometry, new THREE.PointsMaterial({ color: 0xb4cbd2, size: .035, transparent: true, opacity: .5, depthWrite: false })));
  }

  // Only what helps reading the graph: a faint floor grid under it and a little dust for depth.
  // No chamber walls, tesseract cage or light shafts.
  buildCleanEnvironment(radius) {
    const extent = Math.max(14, radius * 1.4), floor = -Math.max(9, radius * .55), step = extent / 10;
    const grid = [];
    for (let i = -10; i <= 10; i++) {
      grid.push(-extent, floor, i * step, extent, floor, i * step, i * step, floor, -extent, i * step, floor, extent);
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(grid, 3));
    this.environment.add(new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({ color: 0x729ca8, transparent: true, opacity: .07, depthWrite: false })));
    const dust = [];
    let seed = 73;
    const random = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);
    for (let i = 0; i < 220; i++) dust.push((random() - .5) * extent * 2.4, (random() - .5) * extent * 1.4, (random() - .5) * extent * 2.4);
    const dustGeometry = new THREE.BufferGeometry();
    dustGeometry.setAttribute("position", new THREE.Float32BufferAttribute(dust, 3));
    this.environment.add(new THREE.Points(dustGeometry, new THREE.PointsMaterial({ color: 0xb4cbd2, size: .035, transparent: true, opacity: .4, depthWrite: false })));
  }

  setGraph(graph, state) {
    const graphChanged = this.graph !== graph;
    const filterKey = JSON.stringify([[...state.mutedNodes].sort(), [...state.mutedEdges].sort((a, b) => a - b)]);
    const selectionKey = JSON.stringify([state.selectedNode, state.selectedEdge]);
    const filterChanged = this.filterKey !== filterKey;
    const selectionChanged = this.selectionKey !== selectionKey;
    if (graphChanged) {
      this.route = null;
      this.hoverRoute = null;
      this.graph = graph;
      this.rebuild();
      this.reset(false);
    }
    this.state = state;
    if (graphChanged || filterChanged || selectionChanged || this.pendingRoute) {
      const commitPreview = !graphChanged && !filterChanged && this.pendingRoute;
      if (!this.stepping) this.stopFollowing();
      this.hovered = null;
      this.hoverEdge = undefined;
      this.hoverRoute = null;
      // Stepping through a pinned route must not pick a different branch at a
      // shared node. A new filter or graph invalidates that route immediately.
      const stillOnRoute = this.route && (state.selectedNode != null ? this.route.nodes.includes(state.selectedNode)
        : state.selectedEdge >= 0 && this.route.edges.includes(state.selectedEdge));
      if (commitPreview) this.route = this.pendingRoute;
      else if (graphChanged || filterChanged || !stillOnRoute) {
        this.route = traceFlow(graph, { ...state, nodeId: state.selectedNode, edgeIndex: state.selectedEdge });
      }
      this.routeStep = Math.max(0, state.selectedNode != null ? this.route?.nodes.indexOf(state.selectedNode) ?? 0
        : this.route?.edges.indexOf(state.selectedEdge) ?? 0);
      this.filterKey = filterKey;
      this.selectionKey = selectionKey;
    }
    this.pendingRoute = null;
    this.applyAppearance();
    this.emitFlow();
  }

  applyAppearance() {
    if (!this.state) return;
    const state = this.state;
    const flow = this.hoverRoute ?? this.route;
    this.flowNodes = new Set(flow?.nodes);
    this.flowEdges = new Set(flow?.edges);
    const focused = this.flowFocus && Boolean(flow);
    let length = 0;
    this.flowSegments = (flow?.edges ?? []).map(index => {
      const entry = this.edges.find(edge => edge.index === index);
      const start = length;
      length += entry.curve.getLength();
      return { ...entry, start, end: length };
    });
    this.flowLength = length;
    for (const entry of this.nodes) {
      const { node, mesh, halo, card, connector } = entry;
      const selected = state.selectedNode === node.id;
      const muted = state.mutedNodes.has(node.id);
      const onFlow = this.flowNodes.has(node.id);
      mesh.visible = !muted && (!this.isolated || !flow || onFlow);
      halo.visible = mesh.visible && (selected || onFlow);
      mesh.material.opacity = focused && !onFlow ? .18 : 1;
      const base = this.weighted && node.influence != null ? .55 + .8 * node.influence : .85;
      mesh.scale.setScalar(selected ? Math.max(1.35, base * 1.3) : onFlow ? Math.max(1.15, base * 1.15) : base);
      halo.material.opacity = selected ? .6 : onFlow ? .2 : .04;
      halo.scale.setScalar(selected ? 1.45 : 1);
      const step = flow?.nodes.indexOf(node.id) ?? -1;
      card.group.visible = mesh.visible && (!this.routeLabelsOnly || (!onFlow && (selected || this.hovered === node.id)));
      connector.visible = card.group.visible;
      const signature = `${step}/${selected}/${onFlow}`;
      if (card.signature !== signature) { card.paint(step, selected, onFlow); card.signature = signature; }
      card.group.children.forEach(face => { face.material.opacity = focused && !onFlow ? .48 : 1; });
      mesh.userData.evidenceId = state.nodeEvidence.get(node.id);
      card.faces.forEach(face => { face.userData.evidenceId = mesh.userData.evidenceId; });
    }
    this.edges.forEach(({ line, arrow, ribbon, index, share }) => {
      const selected = state.selectedEdge === index;
      const muted = state.mutedEdges.has(index);
      const onFlow = this.flowEdges.has(index);
      line.visible = !muted && (!this.isolated || !flow || onFlow);
      if (this.weighted) {
        // Every link stays visible; a stronger influence is thicker and brighter. The pinned flow stands out on top.
        arrow.visible = line.visible && (onFlow || (!focused && share > .35));
        ribbon.visible = line.visible;
        ribbon.material.opacity = onFlow ? .95 : (focused ? .06 + .3 * share : .1 + .6 * share);
        line.material.opacity = selected ? 1 : onFlow ? .85 : .05 + .25 * share;
        arrow.material.opacity = onFlow ? 1 : .2 + .5 * share;
        arrow.scale.setScalar(onFlow ? 1.6 : .7 + .6 * share);
        return;
      }
      ribbon.visible = line.visible && onFlow;
      arrow.visible = line.visible && (!focused || onFlow);
      line.material.opacity = selected ? 1 : onFlow ? .85 : focused ? .035 : .22;
      arrow.material.opacity = onFlow ? 1 : .35;
      arrow.scale.setScalar(onFlow ? 1.6 : 1);
      line.userData.evidenceId = state.edgeEvidence[index];
    });
    this.invalidate();
  }

  emitFlow() {
    this.onFlow?.({ graph: this.graph, route: this.route, preview: this.hoverRoute,
      hoveredNode: this.hovered, selectedNode: this.state?.selectedNode,
      previewing: this.hovered != null || this.hoverEdge != null,
      step: this.routeStep, following: Boolean(this.following), isolated: this.isolated,
      flowFocus: this.flowFocus, navigation: this.navigation, motion: this.motion });
  }

  preview(nodeId, edgeIndex) {
    if (!this.state || this.following || (this.hovered === nodeId && this.hoverEdge === edgeIndex)) return;
    this.hovered = nodeId;
    this.hoverEdge = edgeIndex;
    this.hoverRoute = nodeId != null || edgeIndex != null
      ? traceFlow(this.graph, { ...this.state, nodeId, edgeIndex: edgeIndex ?? -1 }) : null;
    this.applyAppearance();
    this.emitFlow();
  }

  chooseEvidence(id) {
    const hoveredEvidence = this.hovered != null ? this.state.nodeEvidence.get(this.hovered)
      : this.state.edgeEvidence[this.hoverEdge];
    if (this.hoverRoute && id === hoveredEvidence) this.pendingRoute = this.hoverRoute;
    this.onSelect(id);
  }

  setIsolation(enabled) {
    this.isolated = enabled;
    this.preview();
    this.applyAppearance();
    this.emitFlow();
  }

  setFlowFocus(enabled) {
    this.flowFocus = enabled;
    if (!enabled) this.isolated = false;
    this.applyAppearance();
    this.emitFlow();
  }

  visitStep(index, fromTour = false) {
    if (!this.route || index < 0 || index >= this.route.nodes.length) return;
    if (!fromTour) this.stopFollowing();
    const id = this.route.nodes[index];
    this.stepping = true;
    this.onSelect(this.state.nodeEvidence.get(id));
    this.stepping = false;
    this.routeStep = index;
    this.focus(id, fromTour);
    this.emitFlow();
  }

  selectFlowEdge(index) {
    if (!this.route || index < 0 || index >= this.route.edges.length) return;
    this.stopFollowing();
    this.onSelect(this.state.edgeEvidence[this.route.edges[index]]);
  }

  followPath() {
    if (this.following) { this.stopFollowing(); return; }
    if (!this.route?.edges.length || !this.motion) return;
    this.setNavigation("orbit");
    this.hoverRoute = null;
    this.following = { nextAt: performance.now() + 2200 };
    this.visitStep(0, true);
    this.invalidate();
    this.emitFlow();
  }

  stopFollowing() {
    if (!this.following) return;
    this.following = null;
    this.flight = null;
    this.emitFlow();
  }

  rebuild() {
    disposeGroup(this.graphGroup);
    this.nodes = [];
    this.edges = [];
    this.pickables = [];
    const layout = spatialLayout(this.graph);
    this.positions = new Map([...layout.points].map(([id, [x, y, z]]) => [id, new THREE.Vector3(x, y * this.depth, z * this.depth)]));
    this.radius = Math.max(7, ...[...this.positions.values()].map(position => position.length() + 2));
    this.buildEnvironment(this.radius);
    const sphere = new THREE.IcosahedronGeometry(.19, 2);
    const diamond = new THREE.OctahedronGeometry(.26);
    const ring = new THREE.TorusGeometry(.34, .009, 5, 48);
    for (const node of this.graph.nodes) {
      const color = palette[node.kind] ?? palette.feature;
      const material = new THREE.MeshBasicMaterial({ color, transparent: true });
      material.color.multiplyScalar(node.kind === "logit" ? 3 : 1.8);
      const mesh = new THREE.Mesh(node.kind === "embedding" ? diamond : sphere, material);
      mesh.position.copy(this.positions.get(node.id));
      if (node.kind === "logit") mesh.geometry = new THREE.IcosahedronGeometry(.33, 3);
      mesh.userData = { nodeId: node.id, description: this.describe(node) };
      const halo = new THREE.Mesh(ring, new THREE.MeshBasicMaterial({ color, transparent: true, opacity: .2, side: THREE.DoubleSide, depthWrite: false }));
      halo.position.copy(mesh.position);
      this.graphGroup.add(mesh, halo);
      const card = createNodeCard(node, color, this.cardFont);
      card.group.scale.setScalar(this.cardSize);
      card.group.position.copy(mesh.position).add(new THREE.Vector3(0, -.75 - .6 * this.cardSize, 0));
      card.faces.forEach(face => { face.userData = { ...mesh.userData }; });
      const connector = new THREE.Line(new THREE.BufferGeometry().setFromPoints([
        mesh.position.clone().add(new THREE.Vector3(0, -.28, 0)),
        mesh.position.clone().add(new THREE.Vector3(0, -.75, 0)),
      ]), new THREE.LineBasicMaterial({ color, transparent: true, opacity: .45 }));
      this.graphGroup.add(card.group, connector);
      this.nodes.push({ node, mesh, halo, card, connector });
      this.pickables.push(mesh, ...card.faces);
    }
    // Shared geometries may be unused (e.g. an empty input rank).
    if (!this.nodes.some(({ node }) => node.kind === "embedding")) diamond.dispose();
    if (!this.nodes.some(({ node }) => node.kind !== "embedding" && node.kind !== "logit")) sphere.dispose();
    if (!this.nodes.length) ring.dispose();
    const cone = new THREE.ConeGeometry(.075, .22, 6);
    const strongest = Math.max(1e-12, ...this.graph.edges.map(edge => Math.abs(edge.weight) || 0));
    this.graph.edges.forEach((edge, index) => {
      const share = Math.min(1, Math.abs(edge.weight) / strongest) || 0;
      const a = this.positions.get(edge.source_id);
      const b = this.positions.get(edge.target_id);
      if (!a || !b) return;
      const midX = (a.x + b.x) / 2;
      const curve = new THREE.CubicBezierCurve3(a, new THREE.Vector3(midX, a.y, a.z), new THREE.Vector3(midX, b.y, b.z), b);
      const geometry = new THREE.BufferGeometry().setFromPoints(curve.getPoints(32));
      const color = edge.weight < 0 ? 0xf1a083 : 0x8bdce5;
      const material = edge.weight < 0
        ? new THREE.LineDashedMaterial({ color, dashSize: .16, gapSize: .12, transparent: true, opacity: .4 })
        : new THREE.LineBasicMaterial({ color, transparent: true, opacity: .4 });
      const line = new THREE.Line(geometry, material);
      if (edge.weight < 0) line.computeLineDistances();
      line.userData = { description: `Contribution ${edge.weight > 0 ? "+" : ""}${edge.weight.toPrecision(3)}`, edgeIndex: index };
      const arrow = new THREE.Mesh(cone, new THREE.MeshBasicMaterial({ color, transparent: true, opacity: .5 }));
      arrow.position.copy(curve.getPoint(.8));
      arrow.quaternion.setFromUnitVectors(UP, curve.getTangent(.8).normalize());
      const ribbon = new THREE.Mesh(new THREE.TubeGeometry(curve, 32, this.weighted ? .012 + .05 * share : .025, 5, false), new THREE.MeshBasicMaterial({
        color, transparent: true, opacity: .85,
      }));
      // Preserve dashed negative edges even on the highlighted ribbon.
      if (edge.weight < 0) {
        ribbon.material.onBeforeCompile = shader => {
          shader.vertexShader = 'varying vec2 flowUv;\n' + shader.vertexShader.replace('#include <uv_vertex>', '#include <uv_vertex>\nflowUv = uv;');
          shader.fragmentShader = 'varying vec2 flowUv;\n' + shader.fragmentShader.replace('#include <clipping_planes_fragment>', '#include <clipping_planes_fragment>\nif (fract(flowUv.x * 24.0) > .58) discard;');
        };
        ribbon.material.customProgramCacheKey = () => "signed-flow-dashes";
      }
      ribbon.visible = false;
      this.graphGroup.add(line, arrow, ribbon);
      this.edges.push({ edge, index, line, curve, arrow, ribbon, share });
    });
    if (!this.edges.length) cone.dispose();
    const particles = new Float32Array(18);
    const colors = new Float32Array(18).fill(1);
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(particles, 3));
    geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    this.particles = new THREE.Points(geometry, new THREE.PointsMaterial({ size: .17, vertexColors: true, transparent: true, opacity: 1, depthWrite: false }));
    this.particles.frustumCulled = false;
    this.graphGroup.add(this.particles);
    this.resize();
  }

  pick(event) {
    if (!this.state) return null;
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointer.set((event.clientX - rect.left) / rect.width * 2 - 1, -(event.clientY - rect.top) / rect.height * 2 + 1);
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const node = this.raycaster.intersectObjects(this.pickables.filter(object => object.visible && object.parent.visible)).find(({ object }) => !this.state.mutedNodes.has(object.userData.nodeId));
    if (node) return node.object;
    // Small distant meshes are hard to point at. Allow a 14 CSS-pixel target
    // around their projected center, without moving or resizing the 3D node.
    let nearby;
    let closest = 14;
    for (const entry of this.nodes) {
      if (!entry.mesh.visible) continue;
      const projected = entry.mesh.position.clone().project(this.camera);
      if (projected.z <= -1 || projected.z >= 1) continue;
      const x = rect.left + (projected.x + 1) * rect.width / 2;
      const y = rect.top + (1 - projected.y) * rect.height / 2;
      const distance = Math.hypot(x - event.clientX, y - event.clientY);
      if (distance < closest) { closest = distance; nearby = entry.mesh; }
    }
    if (nearby) return nearby;
    return this.raycaster.intersectObjects(this.edges.map(({ line }) => line).filter(line => line.visible))
      .find(({ object }) => !this.state.mutedEdges.has(object.userData.edgeIndex))?.object;
  }

  reset(animate = true, fit = 1) {
    this.stopFollowing();
    this.setNavigation("orbit");
    this.framePoints([...this.positions.values()], animate, fit);
  }

  framePoints(points, animate = true, fit = 1) {
    if (!points.length) return;
    const box = new THREE.Box3().setFromPoints(points);
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const tangent = Math.tan(THREE.MathUtils.degToRad(23));
    // Include room for node labels and the top/bottom camera controls.
    const usableAspect = Math.max(.25, this.camera.aspect * .76);
    const distance = (Math.max(8, (size.y + 5) / (tangent * 1.35), (size.x + 5) / (2 * tangent * usableAspect)) + size.z / 2 + 2) * fit;
    this.controls.maxDistance = Math.max(120, distance * 2);
    this.travel(center.clone().add(new THREE.Vector3(distance * .28, distance * .22, distance)), center, animate);
  }

  focusPath() {
    this.stopFollowing();
    this.setNavigation("orbit");
    if (this.route) this.framePoints(this.route.nodes.map(id => this.positions.get(id)));
  }

  viewFromAbove() {
    if (!this.positions?.size) return;
    this.stopFollowing();
    this.setNavigation("orbit");
    const box = new THREE.Box3().setFromPoints([...this.positions.values()]);
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const tangent = Math.tan(THREE.MathUtils.degToRad(23));
    const distance = Math.max(10, (size.z + 5) / (tangent * 1.3),
      (size.x + 5) / (2 * tangent * Math.max(.25, this.camera.aspect * .76))) + size.y / 2 + 2;
    this.controls.maxDistance = Math.max(120, distance * 2);
    // A tiny offset keeps the camera's up axis well-defined at the pole.
    this.travel(center.clone().add(new THREE.Vector3(0, distance, .01)), center);
  }

  viewCrossSection() {
    if (!this.positions?.size) return;
    this.stopFollowing();
    this.setNavigation("orbit");
    const box = new THREE.Box3().setFromPoints([...this.positions.values()]);
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const tangent = Math.tan(THREE.MathUtils.degToRad(23));
    const distance = Math.max(10, (size.y + 5) / (tangent * 1.3),
      (size.z + 5) / (2 * tangent * Math.max(.25, this.camera.aspect * .76))) + size.x / 2 + 2;
    this.controls.maxDistance = Math.max(120, distance * 2);
    this.travel(center.clone().add(new THREE.Vector3(distance, 0, 0)), center);
  }

  travel(position, target, animate = true) {
    if (!animate || !this.motion || !this.active) {
      this.flight = null;
      this.camera.position.copy(position);
      this.controls.target.copy(target);
      this.controls.update();
      this.invalidate();
      return;
    }
    this.flight = { from: this.camera.position.clone(), to: position, targetFrom: this.controls.target.clone(), targetTo: target, start: performance.now() };
    this.invalidate();
  }

  focus(id = this.state?.selectedNode, fromTour = false) {
    if (!fromTour) this.stopFollowing();
    this.setNavigation("orbit");
    const position = this.positions?.get(id);
    if (!position) return;
    const offset = new THREE.Vector3(1, 1, 9);
    this.travel(position.clone().add(offset), position.clone());
  }

  setNavigation(mode) {
    if (this.navigation === mode) return;
    this.navigation = mode;
    this.keys.clear();
    this.flight = null;
    this.controls.enabled = mode === "orbit";
    if (mode === "fly") this.controls.target.copy(this.camera.position).add(this.camera.getWorldDirection(new THREE.Vector3()).multiplyScalar(6));
    this.host.dataset.navigation = mode;
    this.emitFlow();
    this.invalidate();
  }

  enterFlow() {
    const id = this.route?.nodes[this.routeStep] ?? this.state?.selectedNode;
    const point = this.positions?.get(id);
    this.stopFollowing();
    this.setNavigation("fly");
    if (point) this.travel(point.clone().add(new THREE.Vector3(2, 2, 7)), point.clone(), false);
  }

  look(yaw, pitch) {
    this.flight = null;
    const direction = this.camera.getWorldDirection(new THREE.Vector3());
    const spherical = new THREE.Spherical().setFromVector3(direction);
    spherical.theta += yaw;
    spherical.phi -= pitch;
    spherical.makeSafe();
    direction.setFromSpherical(spherical).normalize();
    this.controls.target.copy(this.camera.position).addScaledVector(direction, 6);
    this.camera.lookAt(this.controls.target);
    this.invalidate();
  }

  translate(delta) {
    this.flight = null;
    const before = this.camera.position.clone();
    this.camera.position.add(delta).clampLength(0, Math.max(80, this.radius * 3));
    this.controls.target.add(this.camera.position.clone().sub(before));
    this.invalidate();
  }

  moveKeyboard(delta) {
    if (!this.keys.size) return;
    const held = code => Number(this.keys.has(code));
    const forward = this.camera.getWorldDirection(new THREE.Vector3());
    const right = new THREE.Vector3().crossVectors(forward, UP).normalize();
    const movement = new THREE.Vector3().addScaledVector(forward, held("KeyW") - held("KeyS"))
      .addScaledVector(right, held("KeyD") - held("KeyA")).addScaledVector(UP, held("KeyE") - held("KeyQ"));
    const speed = this.keys.has("ShiftLeft") || this.keys.has("ShiftRight") ? 108 : 36;
    if (movement.lengthSq()) this.translate(movement.normalize().multiplyScalar(delta * speed));
    const yaw = (held("ArrowLeft") - held("ArrowRight")) * delta * 2;
    const pitch = (held("ArrowUp") - held("ArrowDown")) * delta * 2;
    if (yaw || pitch) this.look(yaw, pitch);
  }

  zoom(factor) {
    this.stopFollowing();
    this.flight = null;
    const offset = this.camera.position.clone().sub(this.controls.target);
    offset.setLength(THREE.MathUtils.clamp(offset.length() * factor, this.controls.minDistance, this.controls.maxDistance));
    this.camera.position.copy(this.controls.target).add(offset);
    this.controls.update();
    this.invalidate();
  }

  setDepth(depth) {
    this.depth = depth;
    if (!this.graph) return;
    this.rebuild();
    this.setGraph(this.graph, this.state);
  }

  setCardSize(size) {
    this.cardSize = size;
    for (const { card, mesh } of this.nodes ?? []) {
      card.group.scale.setScalar(size);
      card.group.position.copy(mesh.position).add(new THREE.Vector3(0, -.75 - .6 * size, 0));
    }
    this.invalidate();
  }

  setMotion(enabled) {
    this.motion = enabled;
    if (!enabled) { this.stopFollowing(); this.flight = null; }
    this.emitFlow();
    this.invalidate();
  }

  setActive(active) {
    if (this.active === active) return;
    this.active = active;
    this.renderer.domElement.hidden = !active;
    if (!active) { this.keys.clear(); this.stopFollowing(); cancelAnimationFrame(this.frame); this.frame = null; }
    else { this.resize(); this.invalidate(); }
  }

  resize() {
    if (!this.active || !this.host.clientWidth || !this.host.clientHeight) return;
    const width = this.host.clientWidth;
    const height = this.host.clientHeight;
    if (this.width === width && this.height === height) return;
    this.width = width;
    this.height = height;
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
    this.composer.setSize(width, height);
    this.invalidate();
  }

  invalidate() {
    if (!this.frame && this.active && this.inViewport && !document.hidden) {
      this.frame = requestAnimationFrame((time) => this.render(time));
    }
  }

  render(time) {
    this.frame = null;
    if (!this.active || !this.inViewport || document.hidden || !this.graph) return;
    const delta = Math.min((time - (this.lastTime || time)) / 1000, .05);
    this.lastTime = time;
    if (this.motion) this.time += delta;
    this.moveKeyboard(delta);
    if (this.following && time >= this.following.nextAt) {
      if (this.routeStep >= this.route.nodes.length - 1) this.stopFollowing();
      else {
        this.following.nextAt = time + 2200;
        this.visitStep(this.routeStep + 1, true);
      }
    }
    if (this.flight) {
      const progress = Math.min(1, (time - this.flight.start) / 300);
      const eased = 1 - (1 - progress) ** 3;
      this.camera.position.lerpVectors(this.flight.from, this.flight.to, eased);
      this.controls.target.lerpVectors(this.flight.targetFrom, this.flight.targetTo, eased);
      this.controls.update();
      if (progress === 1) this.flight = null;
    }
    const positions = this.particles.geometry.attributes.position;
    for (let i = 0; i < positions.count; i++) {
      const distance = ((this.time * 4 - i * .6) % this.flowLength + this.flowLength) % this.flowLength;
      const segment = this.flowSegments?.find(segment => distance >= segment.start && distance <= segment.end);
      if (!segment) { positions.setXYZ(i, 0, 0, -1000); continue; }
      const p = segment.curve.getPointAt((distance - segment.start) / Math.max(.0001, segment.end - segment.start));
      positions.setXYZ(i, p.x, p.y, p.z);
      const color = new THREE.Color(segment.edge.weight < 0 ? 0xffb993 : 0xd0faff).multiplyScalar(2);
      this.particles.geometry.attributes.color.setXYZ(i, color.r, color.g, color.b);
    }
    positions.needsUpdate = true;
    this.particles.geometry.attributes.color.needsUpdate = true;
    this.particles.visible = this.motion;
    this.nodes.forEach(({ halo }) => halo.quaternion.copy(this.camera.quaternion));
    this.camera.updateMatrixWorld();
    this.updateScreenLabels?.();
    try { this.composer.render(); }
    catch {
      this.setActive(false);
      this.onFailure("3D rendering is unavailable. Switched to the 2D graph.");
      return;
    }
    if (this.motion || this.flight || this.keys.size || this.following) this.invalidate();
  }

  dispose() {
    this.setActive(false);
    this.abort.abort();
    this.resizeObserver.disconnect();
    this.intersectionObserver.disconnect();
    this.controls.dispose();
    disposeGroup(this.graphGroup);
    disposeGroup(this.environment);
    this.composer.passes.forEach((pass) => pass.dispose?.());
    this.composer.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}
