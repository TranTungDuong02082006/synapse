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

## Serve live Gemma on a Modal T4

The Pages project keeps its recorded API on the VM. Live analysis goes to a
separate Modal Web Function using one NVIDIA T4 and the same Gemma and Gemma
Scope revisions as the local launcher. The worker keeps chat analysis sessions
in memory. After a restart, users may need to prepare their reply again.

1. In a Modal workspace with GPU access, set the monthly spend limit that you
   want on **Usage & Billing**. Install the Modal CLI and authenticate once.
   From the repository root run:

   ```sh
   python -m pip install modal
   modal setup
   modal deploy ops/synapse_modal.py
   modal workspace proxy-tokens create --name synapse-pages
   ```

2. In the existing Cloudflare Pages project `synapse`, set the following
   **Production** variables. Keep the token pair in encrypted secrets.

   | Name | Value |
   | --- | --- |
   | `SYNAPSE_LIVE_ORIGIN` | HTTPS Web Function origin printed by `modal deploy` |
   | `SYNAPSE_MODAL_KEY` | Modal Proxy Token ID |
   | `SYNAPSE_MODAL_SECRET` | Modal Proxy Token secret |
   | `SYNAPSE_API_ORIGIN` | Existing HTTPS origin for the recorded VM API |

   Use a named Cloudflare Tunnel with a stable hostname for the recorded VM API
   if its current origin is a temporary Quick Tunnel. From the repository root
   redeploy the existing Pages project:

   ```sh
   npx wrangler pages deploy web --project-name synapse --branch deployment
   ```

3. Send a request to `/healthz` on the Modal origin with the two proxy token
   headers `Modal-Key` and `Modal-Secret`. Expect `"live":true`,
   `"device":"cuda"`, and an NVIDIA T4 in `gpu`. An unauthenticated request
   should return 401. On Pages, check `/api/ctx/health` and
   `/api/v1/analysis/capabilities`, then open `/debug#try`, send a prompt,
   and trace a token. Repeat the chat on a fresh container to check cold-start
   behavior. The first trace also loads the transcoder.

The deployed HTTPS endpoint accepts requests while the laptop is off. The
default is zero warm containers, with a five-minute idle window after use.
Requests from the public Pages site can start the T4 while live is enabled.
For an always-warm T4, deploy with
`SYNAPSE_KEEP_T4_WARM=1 modal deploy ops/synapse_modal.py`. This reserves a
running GPU during idle periods and incurs ongoing charges. Deploy again
without that setting to return to scale-to-zero. See
[Modal pricing](https://modal.com/pricing) and
[spend limits](https://modal.com/docs/guide/budgets).

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Port 8000 is busy | Run `make demo PORT=9000`, then use `make verify PORT=9000`. |
| Relate is missing or the version differs | Install Relate CLI v1.2.0 and run `make check-env`. |
| The study API returns 503 | Check the output of `make demo-ctx-store` and the store path reported by the startup command. |
| Try yours reports that the worker is offline | Start the [live demo](../README.md#try-your-own-conversation) with the appropriate CUDA, MPS, or CPU device. |
| WebGL is unavailable | Select **Flat** in the Debugger to use the 2D graph. |

Use the [submission checklist](SUBMISSION_CHECKLIST.md) to verify the tagged release and links before submitting.
