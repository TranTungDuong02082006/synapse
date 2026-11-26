# Synapse interface decisions

The authoritative specification is [DESIGN.md](../DESIGN.md). The live catalogue
is `web/design-system.html`. Reuse `web/tokens.css`, `web/components.css` and
`web/theme.js`; preserve the HTTP v1 contract.

- Direction: a quiet research workbench. Context → trace → evidence.
- Language: English, sentence case, short explanations of scientific measures.
- Signature: thin context rails shared by turns, paths and selected features.
- Palette: mineral canvas, graphite ink, teal actions/corrections, amber original
  information/uncertainty, red errors. Status always has a text label.
- Depth: fine borders and tonal surfaces only; no decorative shadows/gradients.
- Type: local UI font at 15px/1.6, mono IDs and tabular measurements. Page 32px,
  sections 20px, labels 14px, captions 12px.
- Spacing: 4px base; control height 44px; panel padding 24px / mobile 16px.
- Button: 44px minimum · 8px 16px padding · 8px radius · 14px/600.
- Panel: 24px padding · 12px radius · 1px semantic border.
- Badge: 4px 12px padding · full radius · 12px/600 · semantic label.
- Turn: 2px context rail · 12px 16px padding · labelled old/new treatment.
- Trace: ordered vertical path · 24px inset · feature buttons expose selection.
- Evidence: real data table, mono scores, explicit margin delta, uncertainty copy.
- Theme: System/Light/Dark; OS default, locally persisted override, no-JS CSS
  fallback. Controls remain native, keyboard accessible, visibly focused.
- Responsive: 1200px Timeline; 800px single-column breakpoint; catalogue sidebar
  becomes inline below 1000px. Long identifiers wrap within panels.
- Always distinguish illustrative examples, fixtures and measured results.
