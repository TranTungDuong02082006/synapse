# Synapse submission checklist

**Devpost deadline** · 11 December 2026 at 6:00 PM PST, or **12 December 2026 at 09:00 Vietnam time**. One registered team member submits one entry and lists the other participants. [Official rules](https://relate.devpost.com/rules) · [Schedule](https://relate.devpost.com/details/dates)

## Release and submission

| Item | Evidence or action |
| --- | --- |
| Public GitHub repository and required topic | [Synapse](https://github.com/TranTungDuong02082006/synapse) has the `relate` and `relate-neo4j-hackathon` topics. Keep the repo public with `relate` through the winner announcement. |
| Release revision and persistent graph | [`hackathon-2026`](https://github.com/TranTungDuong02082006/synapse/releases/tag/hackathon-2026) identifies the code and publishes `ctxdebug-v1.rl` and its checksum. The [checksummed bundle](../backend/artifacts/ctxdebug/SHA256SUMS) is the source for the study file. |
| Judge setup | [README](../README.md#run-the-judge-demo) explains how to install Relate CLI v1.2.0, run `make demo`, and inspect the graph. The recorded study runs without model weights or an API key. The live worker is optional and runs locally. |
| Project description and disclosures | Use the [project overview](../README.md), [Relate section](../README.md#how-synapse-uses-relate), and [AI and license disclosures](../README.md#ai-tool-disclosure) for the Devpost form. |
| Gallery image | [Debugger screenshot](../docs/media/synapse-debugger.jpg), captured with the recorded shipping example. |
| Video | The team supplies the video. Add its URL to Devpost, check that it is at most two minutes, and open it signed out to verify access. Use only audio and images the team can share. |
| Team entry | The designated submitter lists dk0z, Long Ha, Mingpham, and TranTungDuong02082006 in the single team entry. Save the Devpost confirmation URL after submitting. |

## Rehearsal and evidence

| Check | How to verify | Expected result |
| --- | --- | --- |
| Clean startup | From the release checkout, run `make demo`, then `curl -fsS http://127.0.0.1:8000/api/ctx/health`. | The study is ready and the store has 450 traced conversations. |
| Diagnosis and repair | Open the [shipping case](http://127.0.0.1:8000/debug.html#debugger?case=shipping_service-014). Open **Repairs** and follow a **Similar failures** link. | Expected reply is Ground, actual reply is Standard. The generic latest-information reminder fixed this case. The graph and removal result appear separately. |
| Relate traversal | Run the [read-only Cypher example](../README.md#how-synapse-uses-relate) against the published `.rl` file. | `shipping_service-089` is the first neighbour with eight shared features. The app reads these relationships from Relate. |
| Evidence and error handling | Run `make verify` with the demo running. | Tests cover the API, study numbers, expected failure responses, and opening related cases. |
| Live chat | Start the [optional local worker](../README.md#try-your-own-conversation). Send a short synthetic prompt, trace a reply token, then edit the prompt and compare the graphs. | Gemma generates both replies live. The comparison uses one target token across both contexts. If the worker is unavailable, use the recorded study. |
| Public access | Open GitHub, the release, and the final video link signed out. | Judges can access the code, the database and the video without the team's credentials. |

The study measurements, removal tests, and repair outcomes are recorded from model runs. The running demo queries Relate and renders the graph on demand. Try yours generates and traces new replies when a model worker is configured. The project uses synthetic study data and the team's Synapse branding.
