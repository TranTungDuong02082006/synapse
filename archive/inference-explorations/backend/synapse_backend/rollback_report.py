"""Read the configured, immutable rollback report for the demo."""

import os
from pathlib import Path

from .ravel_rollback import METHODS, PROTOCOL, removal
from .shipping_policy import artifact_digest, read_artifact


def read_demo():
    configured = os.environ.get("SYNAPSE_ROLLBACK_DIR")
    if not configured:
        raise RuntimeError("SYNAPSE_ROLLBACK_DIR is missing")
    folder = Path(configured)
    selection, selection_file_hash = read_artifact(folder / "selection.json")
    evaluation_path = folder / "evaluation.json"
    evaluation = read_artifact(evaluation_path)[0] if evaluation_path.is_file() else None
    if selection.get("source") == "synthetic_cpu_network":
        return fixture_demo(selection, selection_file_hash, evaluation)
    if selection["protocol"] != PROTOCOL or selection["selection_split"] != "validation":
        raise ValueError("Unknown rollback report format")
    if evaluation is not None and (evaluation["source"] != "measured_ravel" or evaluation["split"] != "test"
                                  or evaluation["selection_sha256"] != artifact_digest(selection)
                                  or set(evaluation["results"]) != set(selection["selected"])):
        raise ValueError("Evaluation belongs to a different rollback selection")
    patches = []
    for target, patch in selection["selected"].items():
        choices = patch["choices"]
        data = evaluation["results"][target] if evaluation else None
        if data and (data["choices"] != choices or data["report"]["components"] != patch["components"]):
            raise ValueError(f"Inconsistent evaluation for {target}")
        report = data["report"] if data else None
        scores = {method: report["summary"][removal(choices[method])] for method in METHODS} if report else None
        cases = []
        if report:
            name = removal(choices["synapse_paths"])
            for row in report["cases"]:
                runs = row["runs"]
                if not row["baseline_known"] or runs["full"]["correct"] == runs["base"]["correct"]:
                    continue
                cases.append({"label": f"{row['base_entity']} · {row['attribute']}",
                              "cohort": "Repair" if row["metric"] == "cause" else "Regression",
                              "outputs": [runs[key]["output"] for key in ("base", "full", name)]})
        components = {item["layer"]: f"Layer {item['layer']} · Feature {item['feature']}" for item in patch["components"]}
        patches.append({"name": target, "choices": {method: components[layer] for method, layer in choices.items()},
                        "witnesses": patch["witnesses"], "scores": scores, "cases": cases})
    return {"source": "ravel", "split": "test" if evaluation else None, "model": selection["metadata"]["model"]["name"],
            "patches": patches, "excluded": selection["excluded"], "comparison": evaluation.get("comparison") if evaluation else None}


def fixture_demo(selection, selection_file_hash, evaluation):
    if evaluation is None or (evaluation["source"] != selection["source"]
                              or evaluation["selection_sha256"] != selection_file_hash):
        raise ValueError("Synthetic evaluation belongs to a different rollback selection")
    names = {"synapse_paths": "relate_paths", "relate_application": "application_trace",
             "activation_margin": "activation_margin", "direct_attribution": "direct_attribution"}
    choices = {method: selection["selected"][key] for method, key in names.items()}
    if evaluation["strategies"] != selection["selected"] or evaluation["evaluation_split"] != "holdout":
        raise ValueError("Inconsistent synthetic evaluation")
    variants = evaluation["holdout_variants"]
    scores = {}
    for method, choice in choices.items():
        row = variants[choice]
        scores[method] = {"repairs_retained": row["repairs_kept"], "full_repairs": row["full_patch_repairs"],
                          "regressions_restored": row["regressions_restored"], "full_regressions": row["full_patch_regressions"],
                          "remaining_or_new_regressions": row["remaining_or_new_regressions"]}
    cases = [{"label": row["case_id"], "cohort": row["cohort"].title(),
              "outputs": [row[key]["service"] for key in ("base", "full_patch", "partial_rollback")]}
             for row in variants[choices["synapse_paths"]]["cases"]]
    witnesses = [{"case_id": row["case_id"], "cohort": row["cohort"],
                  "path": [choices["synapse_paths"], row["relay"], row["output_pair"]],
                  "effect": row["delta_activation"] * row["first_weight"] * row["second_weight"] * row["correct_sign"]}
                 for row in selection["witnesses"] if row["relay"] is not None]
    patch = {"name": "Shipment booking", "choices": choices, "witnesses": witnesses, "scores": scores, "cases": cases}
    return {"source": "synthetic_cpu_network", "split": "holdout", "model": None, "patches": [patch],
            "excluded": {}, "comparison": None}
