// Adapter between the context debugger and the 3D attribution space built by the frontend branch.
// A case becomes a graph: turns of the conversation -> the strongest internal signals measured
// inside them -> the assistant's answer. Positions are display coordinates only.
import { AttributionSpace } from "./attribution-space.mjs";
import { caseGraph, describeNode } from "./ctx-scene.mjs";

export { caseGraph, describeNode };

export function createSpace(host, { onTurn, onFailure, onFlow }) {
  let graph = null, meta = null, state = null, current = null, counts = { total: 0, shown: 0 };
  let framed = null; // the camera as last placed automatically, to tell whether the user has moved it since
  const space = new AttributionSpace(host, {
    environment: "clean",
    weighted: true,
    onSelect: (evidence) => {
      if (!graph || !evidence) return;
      if (evidence.startsWith("n:")) {
        const id = evidence.slice(2);
        state = { ...state, selectedNode: id, selectedEdge: -1 };
        const entry = meta.get(id);
        onTurn?.(entry?.turn?.idx ?? null, describeNode(entry, current));
      } else {
        state = { ...state, selectedNode: null, selectedEdge: Number(evidence.slice(2)) };
      }
      space.setGraph(graph, state);
    },
    onFailure,
    onFlow: (snapshot) => onFlow?.({ ...snapshot, name: (id) => graph?.nodes.find((n) => n.id === id)?.caption ?? id, weight: (index) => graph?.edges[index]?.weight ?? 0 }),
    describe: (node) => `${node.caption}${node.subtitle ? ` — ${node.subtitle}` : ""}`,
  });
  space.setCardSize(1.05); // smaller labels: the scene holds many more nodes than the Analyze page
  return {
    space,
    nodeCount: () => graph?.nodes.length ?? 0,
    edgeCount: () => graph?.edges.length ?? 0,
    signals: () => counts,
    camera: () => ({ position: space.camera.position.toArray(), target: space.controls.target.toArray() }),
    /**
     * Draw a case. limit = how many of the strongest signals (default all).
     * keepView: if the user has moved the camera since it was last placed automatically, leave it where it is
     * (changing the number of signals must not throw their view away); otherwise frame what is drawn.
     */
    show(c, { limit = Infinity, keepView = false } = {}) {
      const cam = space.camera, target = space.controls.target;
      const moved = keepView && framed && (cam.position.distanceTo(framed.position) > 1e-3 || target.distanceTo(framed.target) > 1e-3);
      const saved = moved ? { position: cam.position.clone(), target: target.clone() } : null;
      current = c;
      const built = caseGraph(c, { limit });
      ({ graph, meta } = built);
      counts = { total: built.total, shown: built.shown };
      state = { mutedNodes: new Set(), mutedEdges: new Set(), selectedNode: null, selectedEdge: -1,
        nodeEvidence: new Map(graph.nodes.map((n) => [n.id, `n:${n.id}`])), edgeEvidence: graph.edges.map((_, i) => `e:${i}`) };
      space.setGraph(graph, state);
      space.reset(false, .72); // frame everything that is drawn; "Frame path" zooms to the pinned flow
      framed = { position: cam.position.clone(), target: target.clone() };
      if (saved) {
        cam.position.copy(saved.position);
        target.copy(saved.target);
        space.controls.update();
        space.invalidate();
      }
    },
    preview(idx) { if (graph) space.preview(idx == null ? undefined : `t${idx}`); },
    select(idx) {
      if (!graph || idx == null) return;
      state = { ...state, selectedNode: `t${idx}`, selectedEdge: -1 };
      space.setGraph(graph, state);
      space.focus(`t${idx}`);
      onTurn?.(idx, describeNode(meta.get(`t${idx}`), current));
    },
    dispose() { space.dispose(); },
  };
}
