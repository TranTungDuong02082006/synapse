# Synapse — Devpost submission checklist

Owner: Mingpham (OPS-2) · Reviewer: TranTungDuong02082006 · Submitter: TranTungDuong02082006 (confirm at kickoff)

**Deadline:** 11/12/2026 6:00 PM PST = **09:00 on 12/12/2026, Vietnam time**. Internal target: **10/12**. 11/12 is the buffer.
Sources: [Devpost rules](https://relate.devpost.com/rules) · [Dates](https://relate.devpost.com/details/dates) · roadmap §5 · product proposal §15.

Each item needs evidence: `task · commit/dataset · command and result, or link · reviewer`.

## Release identity

| Field | Value |
|---|---|
| Release commit SHA | _TBD_ |
| Dataset package ID + checksum | `synapse-update-delay-expanded-v1` · [SHA256SUMS](../backend/artifacts/delay-expanded/SHA256SUMS) |
| Relate version | v1.2.0 (pinned, see RUNBOOK) |
| Demo URL | _TBD (hosting not decided)_ |
| Video URL (≤ 2 min) | _TBD (FE-3, dk0z)_ |

## 1. Repository

- [ ] Repo is **public**: kept private on purpose until it is ready; TranTungDuong02082006 switches it before submitting
- [ ] Topic `relate` present (required), plus `relate-neo4j-hackathon` (both already set)
- [ ] Stays public with the topic until results are announced (after 17/12)
- [ ] License Apache-2.0 at the root (present)
- [ ] README: title, what it does, why it is useful, install and run steps, demo/video link, screenshot or GIF

## 2. Runs from scratch (roadmap gate 1)

- [ ] Someone other than Mingpham runs `make demo` from a clean checkout by following the README only
- [ ] Environment, exact commands and output recorded
- [ ] Browser opens the app, the API reads the ingested Relate store, `/healthz` returns 200
- [ ] No GPU, model weights or API key needed

## 3. End-to-end flow (roadmap gate 2)

- [ ] Tester picks the failing case and sees the old fact and the correction turn
- [ ] Opens the attribution path and clicks a feature to reach at least one other case
- [ ] Sees the knockout result of the original case, labelled as pre-recorded
- [ ] Clip or checklist attached, plus the matching Cypher output

## 4. Evidence is traceable (roadmap gate 3)

- [ ] Displayed scores match the original model run logs
- [ ] Release data is the real versioned package, not the fixture
- [ ] Missing evidence displays as "insufficient evidence"
- [ ] All published artefacts are allowed to be published

## 5. Devpost form

- [ ] Project title and short description
- [ ] Link to the GitHub repo
- [ ] Install and run instructions
- [ ] Working demo link **or** a public video ≤ 2 minutes, viewable without login (checked in incognito)
- [ ] Video is made by the team; music and images are cleared for use
- [ ] Relate capabilities actually used (list only what ships: e.g. Cypher, path queries, Python `relate-db`, `relate serve`)
- [ ] Third-party tools and attribution: Gemma (Gemma Terms of Use), Gemma Scope (CC-BY-4.0), circuit-tracer (MIT), Neuronpedia data if used (check its licence)
- [ ] Rights to data and assets (all conversations are synthetic)
- [ ] Reused code and libraries declared; project started on or after 11/11/2026
- [ ] Significant AI use disclosed (Claude Code for development; any LLM used for feature labels)
- [ ] No Neo4j or Relate logos used in a way that suggests sponsorship

## 6. Team submission (roadmap gate 5)

- [ ] One submission for the whole team, made by the confirmed submitter's Devpost account
- [ ] All four members added: dk0z, Long Ha, Mingpham, TranTungDuong02082006
- [ ] Every link re-checked in an incognito window after submitting
- [ ] Submission link or confirmation recorded here before 09:00 on 12/12 (VN)
