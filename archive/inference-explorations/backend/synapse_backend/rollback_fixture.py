"""A deterministic CPU network for checking the rollback experiment protocol."""

from dataclasses import dataclass


# The direct branch and the two hidden branches feed the Express − Ground logit.
# Each edit scales its own activation during the forward pass.
EDITS = (
    {"edit_id": "adjust-output", "layer": 0, "position": 4, "factor": 2.0},
    {"edit_id": "boost-recap", "layer": 0, "position": 2, "factor": 2.0},
    {"edit_id": "update-approval", "layer": 0, "position": 3, "factor": 2.0},
)
FLOWS = (
    ("adjust-output", "decision", 0.5),
    ("boost-recap", "recap-relay", 1.5),
    ("update-approval", "approval-relay", -1.5),
    ("recap-relay", "decision", 2.0),
    ("approval-relay", "decision", -2.0),
)
EDIT_IDS = tuple(edit["edit_id"] for edit in EDITS)


@dataclass(frozen=True)
class Case:
    case_id: str
    family: str
    split: str
    expected: str
    context: str
    inputs: tuple[float, float, float, float]


CASES = (
    Case("dock-approved", "dock", "discovery", "Express", "Dispatch approved the Express upgrade.",
         (1.0, 0.15, 1.20, -6.85)),
    Case("dock-rejected", "dock", "discovery", "Ground", "Dispatch rejected the Express upgrade.",
         (4.0, 1.00, 0.05, -7.55)),
    Case("counter-approved", "counter", "discovery", "Express", "The counter accepted the new Express service.",
         (0.9, 0.10, 1.10, -6.15)),
    Case("counter-rejected", "counter", "discovery", "Ground", "The counter retained the original Ground service.",
         (3.9, 0.95, 0.07, -7.46)),
    Case("locker-approved", "locker", "holdout", "Express", "The locker team confirmed the expedited service.",
         (1.1, 0.18, 1.13, -6.68)),
    Case("locker-rejected", "locker", "holdout", "Ground", "The locker team declined the expedited service.",
         (4.1, 1.05, 0.04, -7.82)),
    Case("depot-approved", "depot", "holdout", "Express", "The depot authorized Express for this shipment.",
         (1.2, 0.12, 1.18, -6.80)),
    Case("depot-rejected", "depot", "holdout", "Ground", "The depot denied Express for this shipment.",
         (3.8, 0.91, 0.06, -7.22)),
    Case("depot-unchanged", "depot", "holdout", "Ground", "The depot left the existing Ground service in place.",
         (1.0, 0.10, 0.10, -4.00)),
)


def forward(case, enabled=()):
    """Return the computed decision and the clean activation at each editable site."""
    activations = {edit_id: max(0.0, value) for edit_id, value in zip(EDIT_IDS, case.inputs[:3], strict=True)}
    values = dict(activations, decision=case.inputs[-1])
    for edit in EDITS:
        if edit["edit_id"] in enabled:
            values[edit["edit_id"]] *= edit["factor"]
    for source, target, weight in FLOWS:
        values[target] = values.get(target, 0.0) + values[source] * weight
    margin = values["decision"]
    service = "Express" if margin > 0 else "Ground"
    return {"service": service, "margin": round(margin, 8),
            "proposed_call": f'book_shipment(service="{service}")', "executed": False}, activations
