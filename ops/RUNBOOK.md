# Synapse operations

## Start and verify the demo

Follow the [judge setup](../README.md#run-the-judge-demo) to install uv and Relate CLI v1.2.0. If the CLI is installed outside PATH, pass `RELATE=/path/to/relate` to Make.

```sh
make check-env
make demo
```

Run `make verify` in another terminal. For a direct check of the DB-2 case API against the running demo, use:

```sh
python3 ops/smoke/smoke.py --base http://127.0.0.1:8000 --release
```

`make demo` serves the static web app and FastAPI on one origin. The study database lives at `data/graphs/ctxdebug/ctxdebug-v1.rl`. Use `make demo-store` to print the verified DB-2 staging directory, which contains `atlas.rl` and its manifest. See [the graph documentation](../graph/README.md#eight-case-release) for provenance.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Port 8000 is busy | Run `make demo PORT=9000`, then use `make verify PORT=9000`. |
| Relate is missing or the version differs | Install Relate CLI v1.2.0 and run `make check-env`. |
| The study API returns 503 | Check the output of `make demo-ctx-store` and the store path reported by the startup command. |
| Try yours reports that the worker is offline | Start the [live demo](../README.md#try-your-own-conversation) with the appropriate CUDA, MPS, or CPU device. |
| WebGL is unavailable | Select **Flat** in the Debugger to use the 2D graph. |

Use the [submission checklist](SUBMISSION_CHECKLIST.md) to verify the tagged release and links before submitting.
