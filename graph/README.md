# Synapse graph database

DB-1 validates the v1 producer bundle and builds a private, read-only-verified
Relate staging store. DB-2 adds live paths, published feature membership and
the Backend adapter. Those checks gate release publication.

## Reproduce DB-1

Use Python 3.11 or newer with a compatible `relate-db==1.2.0` wheel. Run these
commands from the `database` checkout. The standalone checkout reuses producer
validators and fixtures directly from the approved backend snapshot.
Relate 1.2.0 publishes wheels for macOS arm64 and Linux x86-64/arm64.
[Relate 1.2.0 wheels](https://pypi.org/project/relate-db/1.2.0/#files)

```bash
handoff=$(mktemp -d)
git archive 60fe37b backend/contracts backend/artifacts/pilot backend/synapse_backend backend/tests backend/pyproject.toml backend/uv.lock | tar -x -C "$handoff"
export SYNAPSE_BACKEND_HANDOFF="$handoff/backend"
export PYTHONPATH="$SYNAPSE_BACKEND_HANDOFF"
uv sync --locked --project "$SYNAPSE_BACKEND_HANDOFF"
graph_python="$SYNAPSE_BACKEND_HANDOFF/.venv/bin/python"
uv pip install --python "$graph_python" 'relate-db==1.2.0'
(cd "$SYNAPSE_BACKEND_HANDOFF/artifacts/pilot" && shasum -a 256 -c SHA256SUMS)
"$graph_python" -m pytest -q graph/tests/test_contract.py
"$graph_python" -m pytest -q graph/tests/test_import.py
```

The handoff is pinned to `ai-backend@60fe37b` and the Relate version to
`deploy-server@f527105`. In an integration checkout, use its Backend
environment and coordinate the engine pin and lockfile update with Backend.

## Build the measured pilot

```bash
releases=$(mktemp -d)
"$graph_python" -m graph.importer \
  --bundle "$SYNAPSE_BACKEND_HANDOFF/artifacts/pilot" \
  --releases "$releases"
"$graph_python" -m graph.importer \
  --bundle "$SYNAPSE_BACKEND_HANDOFF/artifacts/pilot" \
  --releases "$releases"
```

The CLI prints the private staging directory. It contains `atlas.rl`,
`manifest.json`, and a `source/` directory with the exact verified input bytes.
The manifest records the source hashes, build recipe, graph counts and logical
fingerprint. Two runs on Linux x86-64 with Python 3.13.13 and Relate 1.2.0
produced the fingerprint
`85d04460a5ab17036def33e28fee1891e3cc9828fe5d55a7566aece23955375f`.
Each read-only reopen confirmed one correct case, 420 trace nodes, 24,304
directed attribution edges, 213 global features, 9,786 negative edges and
zero knockout records. Native store bytes may differ between builds. The pilot is
a real measurement on synthetic Update prompts. The two-case contract example
uses an explicit fixture profile and the measured importer rejects it.

Normalization uses every retained incoming edge in the export
(`retained_export_v1`). The proposed read policy uses at most six hops and
breaks equal costs by fewer hops, then by source-node-ID sequence. The Backend and Ops stub return an empty list for a known feature off the source
case's published paths. Unknown case and feature IDs return 404.

DB-1 review owner is TranTungDuong02082006. The reproducible review inputs are
the pinned handoff, both test commands, the two staging manifests and the
engine and Python versions.

## Measurement provenance and backend handoff

`measurements.json` is the canonical baseline log. Include exactly one trial for
each exported case, using `case_id` or the existing `candidate` identifier for
`update-<candidate>`. Keep the original decoded answer, predicted token ID, and
candidate logits. Add `input_token_ids`, `prediction_position`, `old_token_id`
and `new_token_id` from the original baseline inference. `prediction_position`
is the zero-based final input position. Add `dataset_sha256` after serializing
the final `dataset-v1.json`, using the digest of its exact bytes. The legacy
exception requires both file digests from the pinned `60fe37b` pilot.

The checksummed log at each evidence record's `log_ref` must include the
matching `knockouts` row and a `knockout_contexts` entry with `case_id`,
`evidence_id`, `turn_id` and the five binding fields listed above. Capture the
prediction context from the original-model knockout and attach the final dataset
digest at export. A separate evidence log may omit `trials`. Any trial it
declares for an exported case must reconcile with the canonical baseline,
including both candidate logits. Write `SHA256SUMS` after writing the final
dataset and logs. The public dataset and HTTP evidence records retain their v1
shape.

The pinned exporter predates the context fields. Backend review of the additive
log format and a producer-generated knockout imported into Relate remain DB-1
handoff checks. The graph suite exercises the format with synthetic evidence.

## DB-2 staging and Backend

With the pinned environment above, build a store with materialized path
membership. Before writing the verified manifest, staging reads each case
through the same read-only adapter as Backend, with one 10-second traversal
deadline shared by both facts:

```bash
stage=$("$graph_python" -m graph.importer --db2 \
  --bundle "$SYNAPSE_BACKEND_HANDOFF/artifacts/pilot" \
  --releases "$(mktemp -d)")
export SYNAPSE_STORE_PATH="$stage/atlas.rl"
export SYNAPSE_DATASET_ID=$("$graph_python" -c \
  'import os; from pathlib import Path; from graph import open_read_store
with open_read_store(Path(os.environ["SYNAPSE_STORE_PATH"])) as store:
    print(store.dataset_id())')
"$graph_python" -m pytest -q graph/tests
```

Run the Backend with its default `open_relate_store` factory and these two
environment variables. The adapter uses one read-only handle per request.
`--db2` selects six hops. `--db2 8` builds a separate store under the
eight-hop policy. Path ranking compares exact sums of stored binary64 edge
costs, then hop count and source-local node IDs. Displayed cost is rounded to
binary64 after ranking. Related cases require membership on a selected path in
both cases. A known off-path feature returns HTTP 200 with `[]`; an unknown case
or feature returns 404. The integrated demo uses eight hops. Tests cover both the path output and the
off-path HTTP response.

On Linux x86-64 with Python 3.13.13 and Relate 1.2.0, DB-2 staging of the
pinned pilot reproduced both six-hop reference winners:

| Fact | Source node IDs | Cost |
| --- | --- | ---: |
| Old | `n2162 → n3 → n116 → n2227` | 6.814326641620647 |
| New | `n2192 → n15 → n2227` | 5.512315678082731 |

The winning edges retained their signed source weights. `EXPLAIN` used
`Unwind → Expand → ProduceResults`. `PROFILE` confirmed an indexed start for
the first old-fact frontier in the fixture and pilot, with one and 19 neighbor
walks respectively. The frontier budget is 8,192 returned edges per statement.

## Eight-case release

`make demo` builds this release with DB-2. The eight-case `dataset-v1.json` retains its
original bytes. The supplementary prediction context in `measurements.json` was
reconstructed from the original paired dataset and log, with the original trial
outputs and all three knockout baseline logits cross-checked. The exporter used
the same recorded tokens and fact IDs for its original-model knockout. No new
measurements were run for this migration. The release test checks
`update-16 → feature 4532 → update-68 → knockout` through the HTTP adapter.

To reproduce the migration with the original release files:

```bash
original=$(mktemp -d)
git archive 031a553 backend/artifacts/delay-expanded | tar -x -C "$original"
PYTHONPATH=backend uv run --locked --project backend python -m synapse_backend.bind_measurements \
  "$original/backend/artifacts/delay-expanded" "$original/rebound"
cmp "$original/rebound/measurements.json" backend/artifacts/delay-expanded/measurements.json
cmp "$original/rebound/SHA256SUMS" backend/artifacts/delay-expanded/SHA256SUMS
```
