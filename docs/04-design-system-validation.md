# Design system validation

Date: 26 November 2026 (Asia/Saigon) · Delivery branch: `frontedn`

The initial checks ran on `feat/design-system`; the same source changes were
carried to `frontedn` for delivery. JavaScript syntax, fixture API smoke and the
Timeline browser flow were rechecked before committing that branch.

## Delivered

- English design specification and implementation plan: `DESIGN.md`.
- Shared semantic tokens, native HTML component styles and appearance behavior.
- Standalone catalogue at `/design-system.html`, including interactive examples.
- First application to the existing Timeline, using the unchanged HTTP v1 API.
- Persisted interface decisions in `.interface-design/system.md`.

## Passing checks

| Check | Evidence |
| --- | --- |
| JavaScript syntax | `node --check` for `web/app.js`, `web/theme.js`, `web/design-system.js` |
| Patch whitespace | `git diff --check` |
| Token contrast | 40 foreground/background checks across both themes. Normal text pairs meet 4.5:1; tested control boundaries/focus pairs meet 3:1. An inset metadata pair and light control boundary were darkened during verification. |
| Catalogue appearance | Light/dark selection, persisted dark after reload, System following dark OS, explicit light overriding dark OS |
| Catalogue interactions | Inspect/reset feature, empty/loading/error/ready, retry recovery |
| Theme fallbacks | No-JS page follows OS dark and hides the nonfunctional selector; blocked localStorage still permits session-only switching |
| Timeline fixture flow | Load incorrect case, verify displayed delta `+2.000`, select shared feature, open related correct case, show missing evidence |
| Timeline empty/error states | Empty related results, empty dataset, list 503 and detail 404 with successful retry; HTTP errors injected by Playwright routes |
| Responsive layout | Catalogue and Timeline at 1440px desktop and 390px/320px mobile, no page overflow; evidence table scrolls inside its labelled region |
| Keyboard | First Tab reaches the skip link with a visible focus outline; controls use native elements |
| Browser errors | No uncaught JavaScript errors during the Timeline interaction pass |
| Existing API smoke | `python ops/smoke/smoke.py --base http://127.0.0.1:8765` passed against the v1 fixture server |

Browser checks used one Playwright session. Local screenshots and QA snippets
are under `output/playwright/` (ignored by Git). Both themes and mobile screenshots
were visually inspected. Contrast checks are targeted token checks, not a full
WCAG or assistive-technology audit.

## Reproduce

Catalogue only, no dependencies or API required:

```sh
python -m http.server 8765 --bind 127.0.0.1 --directory web
```

Open `http://127.0.0.1:8765/design-system.html`.

Development fixture server for the complete UI interaction:

```sh
python ops/stub-api/server.py --host 127.0.0.1 --port 8765 \
  --fixture backend/contracts/http-v1.example.json --web-dir web
```

This is synthetic contract data. It is not a measured model run or a release
demo, even though it exercises the same HTTP response shapes.

## Material limits

- Relate CLI and `make` were not found on the local PATH, so native Relate-store
  integration was not rerun. No backend, schema or measured artifact was changed.
- Model/GPU runs and full Python regressions were not run; their dependency paths
  were unchanged. Existing fixture smoke and focused browser checks cover this UI
  change, not final scientific validity or release readiness.
- Real cross-case retrieval still depends on the AI/database team's measured
  cohort containing a shared feature on published paths.
- No merge or deployment was performed. The delivery commit belongs to `frontedn`.
