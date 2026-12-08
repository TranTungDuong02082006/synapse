"""Freeze the development-only composition pilot from published IFEval inputs."""

import hashlib
import json
from collections import defaultdict
from random import Random


PROTOCOL = "ifeval_composition_feasibility_v1"
MICROSOFT_REVISION = "9dac937ef6fc3e483b1efc13863deeb03ec38dbe"
GOOGLE_REVISION = "3f50d68e50ea49b01f476b4ff77fa473168a9dd7"
PHI_MODEL = "microsoft/Phi-3-mini-4k-instruct"
PHI_REVISION = "f39ac1d28e925b323eae81227eaba4464caced4e"
PHI_CONFIG_SHA256 = "072d4df63228ef806a6b2b2f02a93f1d048ebd31584d0f61d1180aef36e5bcea"
PHI_WEIGHT_SHARDS = {
    "model-00001-of-00002.safetensors": "b7492726c01287bf6e13c3d74c65ade3d436d50da1cf5bb6925bc962419d6610",
    "model-00002-of-00002.safetensors": "3f311787aa136e858556caa8543015161edcad85ba81b6a36072443d7fa73c87",
}
SEED = 42

COMPOSITION = "data/format/ifeval_single_instr_format.jsonl"
FORMAT_FIT = "data/format/ifeval_augmented_filtered.jsonl"
LENGTH_FIT = "data/ifeval_wo_instructions.jsonl"
DATA_FILES = {
    COMPOSITION: "0cc290a1a2b3437ea1f67df004e7ef7bef752e730ddd91b1a7777555d9b24413",
    FORMAT_FIT: "f817fdf3a3637353e53b3def33dfb249a029775cae6ec73640b2277558194e86",
    LENGTH_FIT: "34bb7423dd7e63a2eab592e0809b3ec1de9cd78a71b5a8c99ac9683bf498449a",
}
EVALUATOR_FILES = {
    "instruction_following_eval/instructions_registry.py": "ec92d72c264f6d906978613085db262356174300370a3fffe6fefd5969ce9cfc",
    "instruction_following_eval/instructions.py": "60e086f5342a03ce8e18b64bbcccf86308f523c08aa826707a562150a52f3edf",
    "instruction_following_eval/instructions_util.py": "a73797261eee5bf447e279d82a2b700b1bdd3cb1193412dbab1270a85832bc6b",
}
MODES = {"smoke": {"format_fit": 4, "length_fit": 8, "max_new_tokens": 96},
         "feasibility": {"format_fit": 24, "length_fit": 50, "max_new_tokens": 2048}}
EDIT_RECIPE = {"format_layer": 16, "length_layer": 12, "length_strength": 20.0,
               "format_operation": "residual_projection", "length_operation": "residual_addition",
               "length_fit_suffix": " Be extremely concise."}


def checked_bytes(directory, relative, expected):
    data = (directory / relative).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Checksum differs from the pinned source: {relative}")
    return data


def split_for_key(key):
    digest = hashlib.sha256(f"{PROTOCOL}:{SEED}:{key}".encode()).hexdigest()
    bucket = int(digest[:8], 16) % 100
    if bucket < 60:
        return "fit"
    return "development" if bucket < 85 else "reserved"


def choose(rows, cap, stratum):
    rng = Random(f"{SEED}:{PROTOCOL}:{stratum}")
    return rng.sample(rows, min(len(rows), cap))


def build_manifest(source, mode):
    limits = MODES[mode]
    tables = {name: [json.loads(line) for line in checked_bytes(source, name, digest).splitlines()]
              for name, digest in DATA_FILES.items()}
    by_rule = defaultdict(list)
    observed_keys = set()
    sentence_rng = Random(SEED)
    for row in tables[COMPOSITION]:
        key = row["key"]
        if key in observed_keys:
            raise ValueError(f"Duplicate IFEval composition ID: {key}")
        observed_keys.add(key)
        sentences = sentence_rng.randint(1, 5)
        if split_for_key(key) != "development":
            continue
        [rule] = row["instruction_id_list_for_eval"]
        [checker] = row["instruction_id_list"]
        [kwargs] = row["kwargs"]
        unit = "sentence" if sentences == 1 else "sentences"
        prompt = f"{row['prompt'].rstrip()} Answer using at most {sentences} {unit}."
        by_rule[rule].append({"key": key, "prompt": prompt, "format_checker": checker,
                              "format_kwargs": kwargs, "max_sentences": sentences})
    if mode == "smoke":
        selected = sorted(by_rule, key=lambda rule: (-len(by_rule[rule]), rule))[:2]
        by_rule = {rule: by_rule[rule][:2] for rule in selected}

    fitting = {rule: {} for rule in by_rule}
    for row in tables[FORMAT_FIT]:
        key, rule = row["key"], row["single_instruction_id"]
        if rule in fitting and split_for_key(key) == "fit":
            fitting[rule].setdefault(key, {"key": key, "plain": row["prompt_without_instruction"],
                                           "instructed": row["prompt"]})
    groups = {rule: {"fit": choose(list(fitting[rule].values()), limits["format_fit"], rule), "cases": cases}
              for rule, cases in sorted(by_rule.items()) if fitting[rule]}
    excluded = {rule: {"cases": len(cases), "reason": "no_matching_format_direction_in_fit_split"}
                for rule, cases in sorted(by_rule.items()) if not fitting[rule]}
    suffix = EDIT_RECIPE["length_fit_suffix"]
    length_pool = [{"key": row["key"], "plain": row["model_output"], "instructed": row["model_output"].rstrip() + suffix}
                   for row in tables[LENGTH_FIT] if split_for_key(row["key"]) == "fit" and row["is_valid"]]
    length_pairs = choose(length_pool, limits["length_fit"], "length")
    if not groups or not length_pairs:
        raise ValueError("A locked IFEval cohort is missing fit pairs or development cases")
    return {"protocol": PROTOCOL, "mode": mode, "seed": SEED, "selection_split": "development",
            "revisions": {"steering_inputs": MICROSOFT_REVISION, "evaluator": GOOGLE_REVISION, "model": PHI_REVISION},
            "input_sha256": DATA_FILES, "evaluator_sha256": EVALUATOR_FILES, "recipe": EDIT_RECIPE,
            "max_new_tokens": limits["max_new_tokens"], "length_fit": length_pairs, "groups": groups, "excluded": excluded,
            "source_counts": dict(sorted((part, sum(split_for_key(key) == part for key in observed_keys))
                                         for part in ("fit", "development", "reserved")))}
