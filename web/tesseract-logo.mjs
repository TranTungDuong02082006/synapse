// A projected 4D hypercube: 16 vertices and 32 real edges. SVG keeps the small
// brand mark sharp without creating another WebGL context beside the graph.
const SVG = "http://www.w3.org/2000/svg";

function mountTesseract(svg) {
  const vertices = Array.from({ length: 16 }, (_, index) =>
    Array.from({ length: 4 }, (_, axis) => index & (1 << axis) ? 1 : -1));
  const edges = [];
  for (let vertex = 0; vertex < 16; vertex++) {
    for (let axis = 0; axis < 4; axis++) {
      const neighbor = vertex ^ (1 << axis);
      if (vertex < neighbor) {
        const line = document.createElementNS(SVG, "line");
        line.setAttribute("stroke", "currentColor");
        line.setAttribute("stroke-width", "1.05");
        line.setAttribute("stroke-linecap", "round");
        edges.push({ source: vertex, target: neighbor, line });
      }
    }
  }
  svg.replaceChildren(...edges.map(edge => edge.line));
  const rotate = (point, a, b, angle) => {
    const first = point[a];
    const second = point[b];
    point[a] = first * Math.cos(angle) - second * Math.sin(angle);
    point[b] = first * Math.sin(angle) + second * Math.cos(angle);
  };
  function paint(time) {
    const points = vertices.map(vertex => {
      const point = [...vertex];
      rotate(point, 0, 3, time * .16);
      rotate(point, 1, 3, .25 + time * .11);
      const fourthDimension = 3 / (4 - point[3]);
      const spatial = point.slice(0, 3).map(value => value * fourthDimension);
      rotate(spatial, 0, 2, .58 + time * .25);
      rotate(spatial, 1, 2, .44);
      rotate(spatial, 0, 1, -.12);
      const perspective = 5 / (6 - spatial[2]);
      return { x: 24 + spatial[0] * perspective * 14,
        y: 24 + spatial[1] * perspective * 14, depth: spatial[2] };
    });
    const ordered = [...edges].sort((a, b) =>
      points[a.source].depth + points[a.target].depth - points[b.source].depth - points[b.target].depth);
    for (const { source, target, line } of ordered) {
      const a = points[source];
      const b = points[target];
      line.setAttribute("x1", a.x.toFixed(3));
      line.setAttribute("y1", a.y.toFixed(3));
      line.setAttribute("x2", b.x.toFixed(3));
      line.setAttribute("y2", b.y.toFixed(3));
      line.setAttribute("opacity", Math.min(1, Math.max(.28, .65 + (a.depth + b.depth) * .14)).toFixed(3));
      svg.append(line);
    }
  }
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  let visible = true;
  let frame;
  let elapsed = 0;
  let last;
  let paintedAt = 0;
  let disposed = false;
  const canAnimate = () => !disposed && visible && !document.hidden && !reduced.matches;
  function animate(now) {
    frame = undefined;
    if (!canAnimate()) { last = undefined; return; }
    if (last != null) elapsed += Math.min((now - last) / 1000, .05);
    last = now;
    if (now - paintedAt >= 32) { paint(elapsed); paintedAt = now; }
    frame = requestAnimationFrame(animate);
  }
  function sync() {
    if (canAnimate()) {
      if (!frame) frame = requestAnimationFrame(animate);
    } else {
      cancelAnimationFrame(frame);
      frame = undefined;
      last = undefined;
    }
  }
  const observer = new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; sync(); });
  observer.observe(svg);
  reduced.addEventListener("change", sync);
  document.addEventListener("visibilitychange", sync);
  const onPageHide = event => {
    if (event.persisted) return;
    disposed = true;
    sync();
    observer.disconnect();
    reduced.removeEventListener("change", sync);
    document.removeEventListener("visibilitychange", sync);
    window.removeEventListener("pagehide", onPageHide);
  };
  window.addEventListener("pagehide", onPageHide);
  paint(0);
  sync();
}

document.querySelectorAll("[data-tesseract-logo]").forEach(mountTesseract);
