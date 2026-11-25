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
(`retained_export_v1`). The approved read policy uses at most six hops and
breaks equal costs by fewer hops, then by source-node-ID sequence. The graph
contract returns an empty list for a globally known feature off the source
case's published paths. The pinned Ops stub returns 404 for that condition.
Backend, frontend and Ops still need to reconcile that behavior in the
cross-branch contract test.

DB-1 review owner is TranTungDuong02082006. The reproducible review inputs are
the pinned handoff, both test commands, the two staging manifests and the
engine and Python versions.

## Knockout provenance

The pinned pilot has no knockout. For measured evidence, the checksummed log
must contain the producer's `knockouts` record and its original-model baseline
trial. Add a matching entry to the log's `knockout_contexts` array with
`case_id`, `evidence_id`, `turn_id`, `dataset_sha256`, `input_token_ids`,
`prediction_position`, `old_token_id` and `new_token_id`. Graph reconciles
these values, the decoded stale answer, and the logits and margin delta.
The pinned exporter predates these context fields. The producer must record
them for a future measured knockout bundle. The public dataset and HTTP
evidence records retain their v1 shape.
