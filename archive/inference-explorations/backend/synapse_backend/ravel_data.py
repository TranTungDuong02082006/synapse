"""Lock a validation sample from the authors' original RAVEL city archive."""

import hashlib
import json
import re
import tarfile
import unicodedata
from random import Random


ARCHIVE_SHA256 = "b148f0ded1979cb0e17e301cfda41cb120517a109d3c758cc768e376946d96bc"
ARCHIVE_REVISION = "e421fc9e132b3613b1d0020f856d539217fb30ca"
ATTRIBUTES = ("Continent", "Country", "Language", "Latitude", "Longitude", "Timezone")
SAMPLE_SIZE = {"smoke": (2, 2), "validation": (24, 48)}
SEED = 41


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def aliases(attribute, value):
    values = value.split(",") if attribute == "Language" else [value]
    return sorted({normalize(item) for item in values if normalize(item)})


def matches_answer(output, labels):
    output = normalize(output)
    # The full label must appear at the beginning. Do not accept e.g. 4 for 40 or
    # Asia for Asian. Allow common punctuation following a completed answer.
    return any(re.match(re.escape(label) + r"(?=$|[\s,;:!?\"'\]}]|\.(?!\w))", output) for label in labels)


def render(template, entity):
    prefix, suffix = template.split("%s", 1)
    return {"text": prefix + entity + suffix, "entity_span": [len(prefix), len(prefix) + len(entity)]}


def sample_pairs(cities, labels, attribute, size, rng):
    bases = rng.sample(cities, size)
    # Keep distinct sources and bases within each attribute and split.
    base_cities = set(bases)
    sources = [city for city in cities if city not in base_cities]
    rng.shuffle(sources)
    for base in bases:
        base_values = set(aliases(attribute, labels[base][attribute]))
        index = next((i for i, source in enumerate(sources)
                      if base_values.isdisjoint(aliases(attribute, labels[source][attribute]))), None)
        if index is None:
            raise ValueError(f"Could not sample distinct labels for {attribute}")
        yield base, sources.pop(index)


def build_manifest(archive, mode):
    result = sample_archive(archive, zip(("train", "val"), SAMPLE_SIZE[mode], strict=True))
    return {"protocol": "ravel_city_interchange_v1", "mode": mode, **result}


def build_test_manifest(archive):
    return {"protocol": "ravel_city_interchange_v1", "mode": "test",
            **sample_archive(archive, (("test", SAMPLE_SIZE["validation"][1]),))}


def sample_archive(archive, split_sizes):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("RAVEL archive checksum differs from the pinned upstream revision")
    with tarfile.open(archive, "r:gz") as source:
        def read(name):
            with source.extractfile(f"data/ravel_city_{name}.json") as file:
                return json.load(file)

        labels = read("entity_attributes")
        entity_splits = read("entity_to_split")
        template_splits = read("prompt_to_split")
        templates = read("attribute_to_prompts")

    examples = {}
    for split, count in split_sizes:
        cities = sorted(city for city, group in entity_splits.items() if group == split)
        split_templates = {key: sorted(t for t in templates[key] if template_splits[t] == split) for key in ATTRIBUTES}
        examples[split] = {}
        for target in ATTRIBUTES:
            rng = Random(f"{SEED}:{split}:{target}")
            rows = []
            for index, (base, donor) in enumerate(sample_pairs(cities, labels, target, count, rng)):
                query_attributes = (target,) if split == "train" else ATTRIBUTES
                queries = [{"attribute": attribute, **render(rng.choice(split_templates[attribute]), base),
                            "base_labels": aliases(attribute, labels[base][attribute]),
                            "donor_labels": aliases(attribute, labels[donor][attribute])}
                           for attribute in query_attributes]
                rows.append({"pair_id": f"{split}/{target}/{index:03d}", "base_entity": base, "donor_entity": donor,
                             "donor": render(rng.choice(split_templates[target]), donor), "queries": queries})
            examples[split][target] = rows
    return {"seed": SEED, "revision": ARCHIVE_REVISION, "archive_sha256": ARCHIVE_SHA256, "examples": examples}
