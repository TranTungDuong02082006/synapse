# Synapse AI and backend

## Review the v1 contract

- [Dataset example](contracts/dataset-v1.example.json) and [JSON Schema](contracts/dataset-v1.schema.json) for Long Ha. Span offsets are zero-based half-open token ranges. Node IDs are local to a case. Feature IDs are stable across cases in one model/transcoder configuration. Attribution edges run from source to target, with signed weights.
- [HTTP examples](contracts/http-v1.example.json) for dk0z. Its `cases` array is the collection response. Each item in `details` and `related` is an example response for one case. For the related examples, use `feature-fixture-1-0`. A case with no paths or evidence returns an empty array for that field. Errors use `{ "code": "...", "message": "..." }`.
- Mingpham can use `GET /healthz` to check readiness. The API binds to the expected release via `SYNAPSE_DATASET_ID` and opens the store selected by `SYNAPSE_STORE_PATH`.

The examples are synthetic fixtures for contract review. Measured artifacts are generated with the offline runner.

## API and graph handoff

The repository supplies `graph.open_read_store(path: Path)` as a context manager over a Relate CLI v1.2.0 store. Queries run against the store in read-only mode. The context yields an object exposing:

| Method | Result |
| --- | --- |
| `dataset_id()` | ID from the opened store metadata |
| `list_cases()` | List of case summaries |
| `get_case(case_id)` | Case detail or `None` for an unknown case |
| `related_cases(case_id, feature_id)` | List of other matching cases, `[]` for no matches, `None` if the case or feature is unknown |

Map store-open and temporary availability errors to `RuntimeError` at the adapter boundary. Run `make demo` from the repository root to import the bundled pilot and start the API and Timeline together. Set `RELATE` when the executable is outside PATH. Set `STORE` and `DATASET_ID` together for a different artifact. To start the API against an existing store:

```sh
uv sync --locked --project backend
SYNAPSE_STORE_PATH=path/to/atlas.rl SYNAPSE_DATASET_ID=release-dataset-id \
  uv run --no-sync --project backend python -m uvicorn synapse_backend.api:create_app \
  --factory --app-dir backend --host 127.0.0.1
```

Run the API and contract tests:

```sh
uv run --locked --project backend pytest backend/tests -q
```

## Offline pilot

Use Python 3.12 on a CUDA machine with access to the Gemma weights. Install the AI dependencies in a separate environment from the API. On Kaggle, add Google's Gemma 3 1B IT **Transformers** version 1 as a model input and use the mounted directory containing `config.json` and the Safetensors shards. The mounted checkpoint can be loaded without an `HF_TOKEN`. The runner downloads the public Gemma Scope 2 transcoder separately.

```sh
cd backend
python -m pip install -r requirements-ai.txt
python -m synapse_backend.pilot \
  --model-dir "$GEMMA_CHECKPOINT_DIR" \
  --model-revision kaggle:google/gemma-3/transformers/gemma-3-1b-it/1 \
  --transcoder mwhanna/gemma-scope-2-1b-it/transcoder_all/width_16k_l0_small \
  --suite update --candidates 80 --max-graphs 2 --require-pair \
  --dataset-id synapse-update-cohort-v1 --output ../data/graphs/update-cohort-v1
```

Set `GEMMA_CHECKPOINT_DIR` to the path shown by Kaggle for the attached model. When downloading Gemma directly from Hugging Face, omit `--model-dir` and supply a token through the environment or the runtime's secret store.

The Update suite screens up to 80 deterministic combinations of color pairs and prompt variants. With `--require-pair`, the runner writes `measurements.json` and reports a failed run if either answer outcome is missing. It measures knockout on an observed stale answer and labels the one-case measurement inconclusive. To replay the original one-graph pilot, use `--suite baseline --candidates 12 --max-graphs 1` and drop `--require-pair`.

Use `--suite challenge` for 80 additional cases involving outdated profiles, stale assistant notes, quoted old answers and multiple updates. Give this run a distinct dataset ID and output directory.

Use `--suite delay` to vary the distance from the correction to the final question by 2, 4, 6 or 8 unrelated user/assistant exchanges. It keeps the corrected fact explicit and records the rendered prompt length. Both earlier challenge runs produced seven third-color answers in `quoted_answer`; the delay suite changes the distance while omitting that quote.

With `--suite delay --max-graphs 8 --require-pair`, the runner screens the full cohort, keeps the first observed stale/correct pair and prioritizes additional real cases with the same decoded answer text as the primary stale case. This is case selection for the demo, not a population-level result. After importing the artifact, use `PYTHONPATH=.:backend uv run --locked --project backend python -m graph.audit STORE.rl --require-shared` to test the shared-feature criterion directly in Relate.

Inspect `measurements.json` for candidate outputs and raw knockout logits. Inspect the dataset tracing metadata for runtime versions, time and peak CUDA memory. The runner records the mounted model version or resolves the downloaded model revision, and resolves the transcoder revision. To replay a measured run, pass the recorded source and revisions along with the seed and tracing settings. Verify the dataset with `SHA256SUMS`. The release still requires a stale-answer case, a correct-answer case, and a shared path feature verified by the Graph queries.

## Team handoff

See [handoff by branch](HANDOFF.md) and the [verified one-case artifact](artifacts/pilot/). From the repository root, verify the artifact before importing:

```sh
PYTHONPATH=backend uv run --locked --project backend python -m synapse_backend.verify_artifact backend/artifacts/pilot
```
