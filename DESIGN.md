# Synapse design system

The current desktop workspace uses the same dark forest palette for the scene, transcript, inspector, reports and forms. The design catalogue opens in dark mode and retains its optional appearance previews. Shared type and surface values live in `web/foundations.css`; the debugger layout lives in `web/workbench.css`. Source Sans 3 is bundled locally for controls, prose and measurements. Georgia carries editorial headings. The case browser, graph and diagnosis/transcript inspector stay side by side. Try yours allocates more space to the graph when a trace or comparison is available. Study evidence and the atlas use aligned numeric tables. The historical Analyze URL forwards to Try yours. The notes below also document the earlier standalone Analyze and Timeline designs.

The Analyze workspace now has an intentionally separate **Attribution observatory**
direction in `web/attribution-space.css`: abyss `#05090e`, instrument `#101820`,
mist `#e9edf0`, input amber `#f5bc79`, feature cyan `#87dce5`, and unexplained-signal
violet `#c6a0db`. Local Segoe UI carries controls and text; the scene is the focal
point. `web/workspace-shell.mjs` organizes Analyze as a scene-first workspace;
`web/workspace-shell.css` owns its compact shell and contextual panels. The graph
uses the full content width. The answer token, selected-node navigator and pinned
flow remain visible. Transcript/composer, view settings and evidence live behind
Conversation, View settings and Inspector; only one panel opens at a time.
Search stays in the main toolbar. Secondary measurements, legend, keyboard guide
and signed flow weights use progressive disclosure. Original controls are moved,
not copied, keeping one source of state and preserving existing graph behavior.
Quiet blue-gray surfaces and one pale-cyan action distinguish controls from the
scene. Panel entry has a short eased transition; reduced motion disables it.
Independent height/depth slots fill a volume along the causal axis. Transcript
position groups context, while sparse internal ranks also receive distinct slots
instead of collapsing onto a central spine. Top and End views expose its spatial
extent; Expansion scales both transverse axes. Enter flow places the camera
inside beside the current step for keyboard exploration. A pinned
node's name stays on a fixed two-sided card in world space; cards never billboard
or run screen-space collision placement. Perspective and depth occlusion reveal
their relationship to the nodes as the camera moves. Name size is an explicit
world-space adjustment. A fixed navigator readout and searchable Find node panel
provide readable names at any camera distance and direct camera travel; these
panels stay in fixed screen locations rather than following individual nodes.
A 14-pixel pointing margin makes distant nodes easier to identify. A pinned
route leads the hierarchy: numbered nodes, signed edge weights, a directional
pulse, and a step strip. Hover previews do not replace the pinned route until
selection; isolation hides context without deleting data. The chamber, bloom and
unrelated edges stay subdued. Camera flight is explicit keyboard interaction,
and automatic route travel has a stop control and respects reduced motion.
The user-requested Interstellar/tesseract treatment supersedes the quiet/no-motion
guidance below for this workspace only. The Timeline and catalogue retain the
original system. Spatial geometry, chamber scaffolding and particle speed are
presentation, not new scientific evidence; raw identities and signed weights
remain unchanged. Animation is optional, respects reduced motion, and stops when
the scene is not visible.

Version 1.0 · English UI · Light, dark and system appearance

## Purpose and implementation plan

Help a hackathon judge or AI engineer understand a conversation failure, follow
an attribution path, and inspect the measured evidence without losing context.

1. Establish semantic tokens for both themes, typography, spacing and controls.
2. Build reusable HTML/CSS patterns and a working, API-independent catalogue.
3. Apply the same patterns to the existing Timeline, keeping HTTP v1 unchanged.
4. Check desktop/mobile layout, theme persistence, keyboard focus, contrast and
   the conversation → feature → related-case interaction using the v1 fixture.

The catalogue is `/design-system.html`. It uses clearly labelled illustrative
content. The Timeline uses its existing API; no model, graph or evidence values
are fabricated. A fixture preview is development evidence, not release evidence.

## Direction

**Domain:** conversation turns, corrections, attribution paths, feature identity,
knockout measurements, model uncertainty and evidence provenance.

**Color world:** graphite instruments, pale mineral work surfaces, white paper,
teal annotations, amber revision marks and red error indicators.

**Signature:** a thin context rail connects original information, a correction
and an answer. The same visual grammar appears in transcript turns, attribution
steps, selected features, related cases and the before/after evidence display.

Keep the workbench quiet: compact controls, generous reading space, fine borders,
no decorative gradients, no glass effects and no invented activity metrics.
The current case and its evidence lead. Navigation and metadata stay secondary.

## Language and scientific copy

- Use English for product text, accessible names and examples. Judges can follow
  the same interface shown in the submission video.
- Sentence case: “Attribution paths”, “Related conversations”, “Expected answer”.
- Prefer plain language, with a short explanation beside a specialist measure.
- “Attribution error share” is unexplained attribution, **not** an answer error
  rate, a confidence score or a probability that a conclusion is correct.
- A positive knockout delta means the new-versus-old logit margin increased. It
  does not by itself prove a mechanism or establish a population-level effect.
- Show `inconclusive` as “Inconclusive”. Do not turn it into “Confirmed”.
- Label precomputed measurements “Measured offline”. Missing data is “Not
  measured” or “No path available”, never a numeric zero.
- Preserve full precision in source artifacts. Round display values to three
  decimals; use an explicit plus sign for positive deltas.
- Retain raw feature identifiers in details. Do not invent semantic labels.

## Foundations

Source of truth: `web/tokens.css`. Components consume semantic tokens, never
hardcoded theme colors. Themes share geometry and meaning.

| Role | Light | Dark | Meaning |
| --- | --- | --- | --- |
| `--canvas` | `#f5f7f8` | `#101719` | Workspace background |
| `--surface` | `#ffffff` | `#172124` | Reading and evidence panels |
| `--surface-inset` | `#edf2f3` | `#111b1e` | Input and inset content |
| `--ink` | `#192b30` | `#e6eef0` | Primary text |
| `--ink-secondary` | `#4b6269` | `#a9bbc0` | Supporting text |
| `--ink-tertiary` | `#596e75` | `#91a6ad` | Metadata |
| `--accent` | `#08786f` | `#74d9cb` | Actions, correction, selected feature |
| `--warning` | `#825009` | `#f0c178` | Original information, uncertainty |
| `--danger` | `#b13e4b` | `#ffa5ae` | Incorrect answer, errors |

Use `--on-accent` on an accent-filled button, not the normal foreground.
Old/new and correct/incorrect always include text labels; color is supplementary.
Structural borders are subtle. Interactive control borders and focus indicators
have stronger contrast. No panel shadows: depth comes from surfaces and borders.

**Typography:** local UI fonts (`Segoe UI Variable Text`, platform equivalents)
keep the app readable and usable offline, with no remote font request. Use the
monospace stack only for IDs, tokens, code and measurements. Base 15px/1.6;
caption 12px, small 13px, label 14px, section 20px, page 32px, specimen display
40px. Weights 400/500/600/700. Measurements use tabular numerals. Body copy stays
within 68 characters where possible.

**Spacing:** a 4px base. Tokens: 4, 8, 12, 16, 20, 24, 32, 40, 48, 64px.
Controls are at least 44px tall. Panels use 24px desktop / 16px mobile padding.
Related items sit 8–12px apart; sections sit 32–48px apart. Radius: 4px small,
8px controls, 12px panels, full radius for compact status badges only.

**Layout:** Timeline content is at most 1200px wide. Transcript gets slightly
more width than paths. Below 800px the panels stack in reading order. Catalogue
navigation is 184px, becoming a wrapping inline list below 1000px. No required
hover interaction; long identifiers wrap. Data tables may scroll inside a named
region rather than making the page overflow.

## Component decisions

All patterns below share the palette, border-only depth, local typography and
4px spacing scale. Use native HTML controls and preserve visible focus.

| Pattern | Intent and focal point | Surface, hierarchy and geometry |
| --- | --- | --- |
| App header | Orient the investigator; case selection leads | Canvas, 72px minimum, subdued links, theme select |
| Button | Make one next action apparent | Accent primary; bordered secondary; text tertiary; 44px minimum, 8px radius |
| Field/select | Choose a case or appearance reliably | Inset background, visible label, strong control border; native select |
| Badge | Summarize a state without claiming more | Soft semantic fill, 12px/600 text; explicit status word |
| Panel | Group evidence for reading | Surface, fine border, 12px radius, 24px padding; 20px heading |
| Turn | Locate original and corrected information | Context rail, semantic tag, role and turn ID; 16px content padding |
| Trace step | Follow a directional attribution path | Connected rail, node kind and ID; feature is a real button |
| Measurement | Compare before/after, not decorate | Definition list/table, right-aligned mono values, labelled margin delta |
| Callout | Explain uncertainty or recover from errors | Inset/semantic surface, text heading, optional retry button |
| Empty/loading | Explain what is absent or pending | Quiet text; no fake zero, no fabricated results; status live region |

### States and accessibility

- Controls: default, hover, pressed, focus-visible, selected and disabled.
- Data: loading, populated, empty, unavailable and error with a recovery action.
- Selected feature uses `aria-pressed`; case changes clear that selection.
- Provide a skip link, landmark navigation and an `aria-live` status region.
- Text targets WCAG AA contrast (4.5:1 normal text). Focus indicators and
  control boundaries target 3:1 against adjacent surfaces. Never rely on color.
- Respect reduced motion. Optional loading animation stops in reduced-motion
  mode. No entrance animations, auto-scrolling or animated graph layouts.
- Theme is `system` initially; explicit light/dark choices persist locally.
  With storage blocked, switching still works for the current page. With JS
  disabled, CSS follows the operating system and the theme control stays hidden.

## Using the system

Load `theme.js` before styles to apply saved appearance before first paint:

```html
<script src="/theme.js"></script>
<link rel="stylesheet" href="/tokens.css">
<link rel="stylesheet" href="/components.css">
```

```html
<button class="button button--primary" type="button">Open conversation</button>
<span class="badge badge--warning">Inconclusive</span>
<section class="panel" aria-labelledby="example-heading">
  <h2 id="example-heading">Knockout evidence</h2>
</section>
```

Add a labelled native select with `data-theme-select` and options `system`,
`light`, `dark`. Wrap its label in `[data-theme-control]` with `hidden` so it
only appears when theme behavior is available.

Keep new tokens in `tokens.css`, shared patterns in `components.css`, and
screen-specific layout in `styles.css` or `design-system.css`. Extend a shared
pattern before introducing another slightly different button or panel.

## Scope and handoff

This delivery supplies the design system, live catalogue and its first Timeline
application. API v1, Relate schema, graph selection, model runs and measurements
retain their existing contracts. No UI framework or package installation is
required. Next: validate with the final measured cohort and the database team's
adapter; use the same patterns when genuine cross-case results become available.

Validation results and reproduction commands:
[design system validation](docs/04-design-system-validation.md).
