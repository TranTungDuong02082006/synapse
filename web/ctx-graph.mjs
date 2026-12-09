// Influence map: every turn on the left, the internal signals measured inside it in the middle,
// and the assistant's answer on the right. A curve's width is how hard a signal pushed the answer.
// Solid green pushes toward the answer the assistant gave; dashed coral pushes against it.

const TOP_PER_TURN = 3;
const MIN_SHARE = 0.04; // a signal under 4% of the strongest one is not drawn

export function influenceMap(canvas, tooltip, { onPick } = {}) {
  const ctx = canvas.getContext("2d");
  const font = getComputedStyle(canvas).fontFamily;
  let data = null, hits = [], hover = null, box = { width: 0, height: 0 };
  const css = (name, fallback) => getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;

  function build(c, method) {
    const scored = c.turns.filter((t) => t.group !== "question");
    const all = scored.flatMap((t) => (t.features || []).map((f) => Math.abs(f.support)));
    const strongest = Math.max(1e-9, ...all);
    const turns = scored.map((t) => ({
      idx: t.idx, group: t.group, role: t.role, text: t.text,
      weight: Math.max(0, t.norm?.[method] ?? 0),
      features: (t.features || []).filter((f) => Math.abs(f.support) / strongest >= MIN_SHARE)
        .sort((a, b) => Math.abs(b.support) - Math.abs(a.support)).slice(0, TOP_PER_TURN)
        .map((f) => ({ ...f, share: Math.abs(f.support) / strongest })),
    }));
    return { turns, answer: c.reply, targetLabel: c.targetLabel, stale: c.chosen === "old", lead: c.verdict.lead_turn };
  }

  function layout() {
    const { width } = canvas.getBoundingClientRect();
    const rows = data.turns.length;
    const height = Math.max(260, rows * 46 + 36);
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    canvas.style.height = `${height}px`;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    box = { width, height };
    const narrow = width < 520;
    const nodeW = Math.min(narrow ? 128 : 290, width * 0.46);
    const answerW = Math.min(110, width * 0.2);
    hits = [];
    const step = (height - 36) / rows;
    data.turns.forEach((t, i) => {
      t.x = 8; t.y = 18 + step * i + step / 2; t.w = nodeW; t.h = Math.min(34, step - 6);
      t.features.forEach((f, j) => {
        const spread = Math.min(11, (step - 8) / (TOP_PER_TURN + 1));
        f.x = nodeW + 40 + j * 4;
        f.y = t.y + (j - (t.features.length - 1) / 2) * spread;
        f.r = 2.5 + 4.5 * Math.sqrt(f.share);
      });
    });
    data.answerBox = { x: width - answerW - 8, y: height / 2 - 22, w: answerW, h: 44 };
  }

  const same = (a, b) => a && b && a.idx === b.idx;
  const dim = (t) => hover && !same(hover, t);

  function draw() {
    if (!data) return;
    const green = css("--accent", "#dcfa9d"), coral = css("--warning", "#f2b59f");
    const ink = css("--ink", "#f3f2e7"), muted = css("--muted", "#a6bbb5"), line = css("--line", "#30423e"), surface = css("--surface", "#101c1d");
    ctx.clearRect(0, 0, box.width, box.height);
    ctx.font = `14px ${font}`;
    ctx.textBaseline = "middle";
    const a = data.answerBox, ax = a.x, ay = a.y + a.h / 2;
    hits = [];

    // links first, strongest last so the important ones sit on top
    const links = data.turns.flatMap((t) => t.features.map((f) => ({ t, f })));
    links.sort((p, q) => p.f.share - q.f.share);
    for (const { t, f } of links) {
      const faded = dim(t);
      const positive = f.support > 0;
      ctx.save();
      ctx.globalAlpha = faded ? 0.08 : 0.35 + 0.6 * f.share;
      ctx.strokeStyle = positive ? green : coral;
      ctx.lineWidth = 0.8 + 4.2 * f.share;
      ctx.setLineDash(positive ? [] : [6, 5]);
      ctx.lineCap = "round";
      if (!faded && f.share > 0.5) { ctx.shadowColor = positive ? green : coral; ctx.shadowBlur = 10; }
      const mid = (f.x + ax) / 2;
      ctx.beginPath();
      ctx.moveTo(f.x, f.y);
      ctx.bezierCurveTo(mid, f.y, mid, ay, ax, ay);
      ctx.stroke();
      ctx.restore();
      // short link from the turn to its signal
      ctx.save();
      ctx.globalAlpha = faded ? 0.06 : 0.45;
      ctx.strokeStyle = t.group === "old_source" ? coral : t.group === "correction" ? green : muted;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(t.x + t.w, t.y);
      ctx.lineTo(f.x, f.y);
      ctx.stroke();
      ctx.restore();
    }

    // signals
    for (const t of data.turns) for (const f of t.features) {
      ctx.save();
      ctx.globalAlpha = dim(t) ? 0.15 : 1;
      ctx.fillStyle = f.support > 0 ? green : surface;
      ctx.strokeStyle = f.support > 0 ? green : coral;
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(f.x, f.y, f.r, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.restore();
    }

    // turns
    for (const t of data.turns) {
      const edge = t.group === "old_source" ? coral : t.group === "correction" ? green : line;
      ctx.save();
      ctx.globalAlpha = dim(t) ? 0.35 : 1;
      ctx.fillStyle = surface;
      ctx.strokeStyle = edge;
      ctx.lineWidth = t.idx === data.lead ? 2.4 : 1.2;
      roundRect(t.x, t.y - t.h / 2, t.w, t.h, 5);
      ctx.fill(); ctx.stroke();
      ctx.fillStyle = ink;
      const label = `${t.idx + 1}  ${t.text}`;
      ctx.fillText(fit(label, t.w - 14), t.x + 8, t.y);
      ctx.restore();
      hits.push({ kind: "turn", turn: t, x: t.x, y: t.y - t.h / 2, w: t.w, h: t.h });
      for (const f of t.features) hits.push({ kind: "signal", turn: t, f, x: f.x - f.r - 3, y: f.y - f.r - 3, w: 2 * f.r + 6, h: 2 * f.r + 6 });
    }

    // answer
    ctx.save();
    ctx.fillStyle = surface;
    ctx.strokeStyle = data.stale ? coral : green;
    ctx.lineWidth = 2;
    roundRect(a.x, a.y, a.w, a.h, 6);
    ctx.fill(); ctx.stroke();
    ctx.fillStyle = muted; ctx.font = `12px ${font}`;
    ctx.fillText(data.targetLabel?.toUpperCase() ?? "ANSWER", a.x + 10, a.y + 13);
    ctx.fillStyle = ink; ctx.font = `600 14px ${font}`;
    ctx.fillText(fit(`“${data.answer}”`, a.w - 16), a.x + 10, a.y + 30);
    ctx.restore();
  }

  function fit(text, width) {
    if (ctx.measureText(text).width <= width) return text;
    let s = text;
    while (s.length > 1 && ctx.measureText(`${s}…`).width > width) s = s.slice(0, -1);
    return `${s}…`;
  }
  function roundRect(x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  function pick(event) {
    const r = canvas.getBoundingClientRect();
    const x = event.clientX - r.left, y = event.clientY - r.top;
    // signals sit on top of turns, so test them first
    return [...hits].reverse().find((h) => x >= h.x && x <= h.x + h.w && y >= h.y && y <= h.y + h.h) || null;
  }
  canvas.addEventListener("pointermove", (event) => {
    const h = pick(event);
    const next = h ? h.turn : null;
    canvas.style.cursor = h ? "pointer" : "default";
    if (!same(next, hover)) { hover = next; draw(); onPick?.(next?.idx ?? null, "hover"); }
    const rect = canvas.getBoundingClientRect();
    if (h?.kind === "signal") {
      const verb = h.f.support > 0 ? `pushes toward “${data.answer}”` : `pushes against “${data.answer}”`;
      tooltip.textContent = `A signal in turn ${h.turn.idx + 1} that ${verb}`;
      tooltip.style.left = `${Math.max(0, Math.min(event.clientX - rect.left + 12, box.width - 210))}px`;
      tooltip.style.top = `${event.clientY - rect.top + 12}px`;
      tooltip.hidden = false;
    } else tooltip.hidden = true;
  });
  canvas.addEventListener("pointerleave", () => { hover = null; tooltip.hidden = true; draw(); onPick?.(null, "hover"); });
  canvas.addEventListener("click", (event) => { const h = pick(event); if (h) onPick?.(h.turn.idx, "click"); });

  const observer = new ResizeObserver(() => { if (data) { layout(); draw(); } });
  observer.observe(canvas);
  document.fonts.addEventListener("loadingdone", draw);

  return {
    show(c, method) { data = build(c, method); hover = null; layout(); draw(); },
    highlight(idx) { hover = idx == null ? null : data?.turns.find((t) => t.idx === idx) ?? null; draw(); },
    summary() {
      if (!data) return "";
      const n = data.turns.reduce((s, t) => s + t.features.length, 0);
      return `Influence map: ${data.turns.length} turns, ${n} strongest internal signals, all leading to the ${data.targetLabel?.toLowerCase() ?? "answer"} “${data.answer}”.`;
    },
  };
}
