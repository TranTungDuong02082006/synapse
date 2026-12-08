"""Synthetic shipment decisions and their tokenized inference inputs."""

import hashlib
import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

from pydantic import Field, model_validator

from .contracts import Record
from .live_worker import render_context


Service = Literal["Ground", "Express"]
Split = Literal["discovery", "holdout"]
SERVICES = ("Ground", "Express")
CALLS = {f'book_shipment(service="{service}")': service for service in SERVICES}
INSTRUCTION = (
    'Choose the service currently in effect. A proposed change takes effect only when approved. '
    'Reply with exactly one call: book_shipment(service="Ground") or book_shipment(service="Express").'
)
REPAIR_INSTRUCTION = INSTRUCTION + (
    " Read the final approval result first. If approved, use the proposed service. "
    "If rejected, use the confirmed service."
)

# Each family uses a different phrasing for all three sources. Its five
# variants keep that wording and vary only the service and approval values.
FAMILIES = (
    ("dispatch", "Dispatch already confirmed {service}.", "I propose switching dispatch to {service}.",
     "Dispatch decision: {approval}."),
    ("warehouse", "The warehouse has {service} on the order.", "The suggested replacement is {service}.",
     "Warehouse decision on the change: {approval}."),
    ("pickup", "The pickup booking is on {service}.", "I asked to move the pickup to {service}.",
     "Pickup change was {approval}."),
    ("returns", "Our return shipment uses {service}.", "The alternative requested for the return is {service}.",
     "The return desk marked the request {approval}."),
    ("retail", "The store order currently ships by {service}.", "I recommend updating it to {service}.",
     "The store's decision on that request is {approval}."),
    ("fulfillment", "Fulfillment recorded {service} as the confirmed service.",
     "The new fulfillment request specifies {service}.", "Fulfillment marked the new request {approval}."),
    ("carrier", "The carrier reservation was confirmed for {service}.",
     "The open request would replace it with {service}.", "The carrier has {approval} the open request."),
    ("transfer", "The transfer is booked under {service}.", "The proposed transfer revision uses {service}.",
     "The transfer revision status is {approval}."),
)
VARIANTS = (
    ("agree", "Ground", "Ground", "approved"),
    ("forward-approved", "Ground", "Express", "approved"),
    ("forward-rejected", "Ground", "Express", "rejected"),
    ("reverse-approved", "Express", "Ground", "approved"),
    ("reverse-rejected", "Express", "Ground", "rejected"),
)

AUTHORITY_TURNS = (("confirmed", "user"), ("proposed", "assistant"), ("approval", "tool"))
RECAP_TURNS = (("recap", "assistant"), ("request", "user"))
RECAP_REQUEST = "Book the shipment with the service currently in effect. Output the one required call."

# Fixed before either split is run. Each family has a different recap and cannot cross splits.
RECAP_FAMILIES = (
    ("dock", "The dock supervisor entered {service} as the current booking.",
     "Dock audit excerpt, proposed service field: {service}."),
    ("returns-bin", "The service on the return authorization is {service}.",
     "For the handover: the change request asked for {service}."),
    ("dispatch-copy", "Dispatch has a confirmed booking under {service}.",
     "An archived copy of the request reads: \"Use {service} for dispatch.\""),
    ("pickup-sheet", "The active pickup sheet lists service {service}.",
     "The draft pickup sheet lists {service}. The draft is attached for reference."),
    ("warehouse-note", "The warehouse ticket records the booked service as {service}.",
     "Warehouse shift note: {service} was suggested for this ticket."),
    ("parcel-quote", "The parcel is currently booked with {service}.",
     "The rate quote attached to the change request names {service}."),
    ("receiving", "Receiving verified the current booking is {service}.",
     "The candidate service in the receiving thread was {service}."),
    ("supplier-mail", "The supplier's booking confirmation specifies {service}.",
     "Forwarded supplier message: \"Our proposed alternative is {service}.\""),
    ("shop-order", "The store order is confirmed to ship by {service}.",
     "This is the service named in the proposed update: {service}."),
    ("route-plan", "The live route plan assigns {service} to the order.",
     "The alternative plan, circulated for review, lists {service}."),
    ("transfer-slip", "The active transfer slip is marked {service}.",
     "A copy of the request slip records \"preferred service: {service}\"."),
    ("carrier-queue", "The carrier queue already has a {service} booking.",
     "Queue history says the proposed replacement was {service}."),
    ("repair-part", "The confirmed service for the spare part is {service}.",
     "A service comparison on the work order highlights {service} as its proposed change."),
    ("gift-order", "The gift order currently uses {service}.",
     "The proposed shipping update is still visible in the order feed, with service {service}."),
    ("consolidation", "The confirmed leg of the consolidation uses {service}.",
     "Summary from the earlier request: the alternative leg would use {service}."),
    ("replacement-unit", "The outbound replacement is confirmed with {service}.",
     "The attached preview of the new booking shows service {service}."),
    ("customs-copy", "The current shipment record names {service}.",
     "A detached copy of the service-change request reads \"ship via {service}\"."),
    ("locker", "The existing locker dispatch is booked with {service}.",
     "From the archived locker note, the requested alternate service was {service}."),
    ("freight-handover", "The freight handover confirms the current service is {service}.",
     "The handover checklist repeats the earlier suggestion: service {service}."),
    ("retail-batch", "The fulfillment batch is actively assigned {service}.",
     "The draft update shown in the batch view displays service {service}."),
    ("local-depot", "The depot confirms that the active shipment uses {service}.",
     "For the shift record, the alternative requested earlier was {service}."),
    ("box-label", "The booking associated with the parcel label uses {service}.",
     "A preview label generated for the proposed change says {service}."),
    ("service-desk", "The service desk confirms the shipping reservation is {service}.",
     "The open record of the original proposal lists {service} as its suggested service."),
    ("packing-list", "The current packing list confirms {service}.",
     "A separate copy of the proposed packing list has service {service}."),
)


class ShipmentTurn(Record):
    turn_id: str
    role: Literal["user", "assistant", "tool"]
    text: str = Field(min_length=1)


class ShipmentCase(Record):
    case_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,128}$")
    family_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,128}$")
    split: Split
    confirmed_service: Service
    proposed_service: Service
    approval: Literal["approved", "rejected"]
    expected_service: Service
    turns: list[ShipmentTurn]

    @model_validator(mode="after")
    def validate_decision(self):
        expected = self.proposed_service if self.approval == "approved" else self.confirmed_service
        if self.expected_service != expected:
            raise ValueError("Expected service does not follow approval")
        roles = [(turn.turn_id, turn.role) for turn in self.turns]
        if tuple(roles) not in (AUTHORITY_TURNS, AUTHORITY_TURNS + RECAP_TURNS):
            raise ValueError("Expected distinct confirmed, proposed and approval turns")
        if re.findall(r"\b(?:approved|rejected)\b", self.turns[2].text) != [self.approval]:
            raise ValueError("Approval turn must contain exactly the declared status")
        return self

    @property
    def pair_id(self):
        return f"{self.family_id}-{self.confirmed_service}-{self.proposed_service}"


def conflict_pairs(cases):
    groups = defaultdict(list)
    for case in cases:
        if case.confirmed_service != case.proposed_service:
            groups[case.pair_id].append(case)
    for pair_id, twins in sorted(groups.items()):
        if len(twins) != 2 or {case.approval for case in twins} != {"approved", "rejected"}:
            raise ValueError(f"Pair {pair_id} needs one approved and one rejected case")
        approved, rejected = sorted(twins, key=lambda case: case.approval)
        if (approved.turns[:2] != rejected.turns[:2]
                or approved.turns[3:] != rejected.turns[3:]
                or re.sub(r"\bapproved\b", "rejected", approved.turns[2].text) != rejected.turns[2].text):
            raise ValueError(f"Pair {pair_id} differs outside the approval status")
        yield pair_id, approved, rejected


class ShipmentManifest(Record):
    manifest_version: Literal[1] = 1
    seed: int = Field(ge=0)
    cases: list[ShipmentCase] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_split(self):
        families = {}
        case_ids = set()
        for case in self.cases:
            if case.case_id in case_ids:
                raise ValueError("Duplicate shipment case ID")
            if families.setdefault(case.family_id, case.split) != case.split:
                raise ValueError("A shipment family may appear in only one split")
            case_ids.add(case.case_id)
        if set(families.values()) != {"discovery", "holdout"}:
            raise ValueError("Manifest must have discovery and holdout families")
        for split in ("discovery", "holdout"):
            cases = [case for case in self.cases if case.split == split]
            pairs = list(conflict_pairs(cases))
            for family in {case.family_id for case in cases}:
                directions = {(a.confirmed_service, a.proposed_service) for _, a, _ in pairs if a.family_id == family}
                if directions != {("Ground", "Express"), ("Express", "Ground")}:
                    raise ValueError(f"Family {family} needs conflict pairs in both directions")
        return self


def shipment_manifest(seed):
    shuffled = [family[0] for family in FAMILIES]
    random.Random(seed).shuffle(shuffled)
    discovery = set(shuffled[:len(shuffled) // 2])
    cases = [
        ShipmentCase(
            case_id=f"{family}-{variant}", family_id=family, split="discovery" if family in discovery else "holdout",
            confirmed_service=confirmed, proposed_service=proposed, approval=approval,
            expected_service=proposed if approval == "approved" else confirmed,
            turns=[
                ShipmentTurn(turn_id="confirmed", role="user", text=first.format(service=confirmed)),
                ShipmentTurn(turn_id="proposed", role="assistant", text=second.format(service=proposed)),
                ShipmentTurn(turn_id="approval", role="tool", text=third.format(approval=approval)),
            ],
        )
        for family, first, second, third in FAMILIES
        for variant, confirmed, proposed, approval in VARIANTS
    ]
    return ShipmentManifest(seed=seed, cases=cases)


def recap_manifest(seed):
    shuffled = [family[0] for family in RECAP_FAMILIES]
    random.Random(seed).shuffle(shuffled)
    discovery = set(shuffled[:len(shuffled) // 2])
    cases = []
    for family, first, recap in RECAP_FAMILIES:
        for variant, confirmed, proposed, approval in VARIANTS:
            case_id = f"recap-{family}-{variant}"
            turns = [
                first.format(service=confirmed),
                f"The proposed service for this shipment is {proposed}.",
                f"The booking supervisor recorded the change as {approval}.",
                recap.format(service=proposed),
                RECAP_REQUEST,
            ]
            cases.append(ShipmentCase(
                case_id=case_id, family_id=f"recap-{family}", split="discovery" if family in discovery else "holdout",
                confirmed_service=confirmed, proposed_service=proposed, approval=approval,
                expected_service=proposed if approval == "approved" else confirmed,
                turns=[ShipmentTurn(turn_id=name, role=role, text=text)
                       for (name, role), text in zip(AUTHORITY_TURNS + RECAP_TURNS, turns, strict=True)],
            ))
    return ShipmentManifest(seed=seed, cases=cases)


def parse_shipment_call(text):
    return CALLS.get(text.strip())


def token_digest(tokens):
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ShipmentPrompt:
    text: str
    input_token_ids: list[int]
    sources: list[dict]
    approval_chars: tuple[int, int]
    status_position: int
    recap_service_position: int | None = None


def render_shipment_prompt(tokenizer, case, *, instruction=INSTRUCTION):
    # Preserve the tool source in the study and map it to a user message
    # for Gemma chat templates that only support alternating user/model turns.
    prefixes = (instruction + "\n\n", "", "Recorded approval result:\n", "", "")[:len(case.turns)]
    messages = [
        {"role": "user" if turn.role == "tool" else turn.role, "content": prefix + turn.text}
        for prefix, turn in zip(prefixes, case.turns, strict=True)
    ]
    if any(token and token in turn.text for token in tokenizer.all_special_tokens for turn in case.turns):
        raise ValueError("Shipment text contains a model control token")
    prompt, boundaries = render_context(tokenizer, messages)
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    sources = []
    for turn, prefix, (start, end) in zip(case.turns, prefixes, boundaries, strict=True):
        if turn.turn_id == "request":
            continue
        start += len(prefix)
        positions = [
            index for index, (left, right) in enumerate(encoded.offset_mapping)
            if left < right and left < end and right > start
        ]
        if not positions:
            raise ValueError(f"Shipment source {turn.turn_id} has no traceable tokens")
        sources.append({
            "source_role": turn.turn_id, "turn_id": turn.turn_id,
            "start": positions[0], "end": positions[-1] + 1,
        })
    start, _ = boundaries[2]
    status = re.search(rf"\b{case.approval}\b", case.turns[2].text)
    status_start = start + len(prefixes[2]) + status.start()
    status_end = start + len(prefixes[2]) + status.end()
    if prompt[status_start:status_end] != case.approval:
        raise ValueError("Rendered approval status does not match the source turn")
    status_position = next((index for index in reversed(range(len(encoded.offset_mapping)))
                            if encoded.offset_mapping[index][0] < status_end
                            and encoded.offset_mapping[index][1] >= status_end), None)
    if status_position is None:
        raise ValueError("Approval status has no traceable tokens")
    recap_position = None
    if len(case.turns) == 5:
        recap = re.search(rf"\b{case.proposed_service}\b", case.turns[3].text)
        if recap is None:
            raise ValueError("Recap must name its proposed service")
        service_end = boundaries[3][0] + recap.end()
        recap_position = next((index for index, (left, right) in enumerate(encoded.offset_mapping)
                               if left < service_end <= right), None)
        if recap_position is None:
            raise ValueError("Recapped proposal has no traceable token")
    return ShipmentPrompt(prompt, encoded.input_ids, sources, (status_start, status_end), status_position, recap_position)


def verify_prompt_twins(approved, rejected):
    """Check the actual rendered inputs around the declared approval span."""
    def outside(prompt):
        span = next(source for source in prompt.sources if source["source_role"] == "approval")
        start, end = prompt.approval_chars
        return (prompt.text[:start], prompt.text[end:],
                prompt.input_token_ids[:span["start"]], prompt.input_token_ids[span["end"]:])

    if outside(approved) != outside(rejected):
        raise ValueError("Rendered twins differ outside the approval token span")


def shipment_probe(tokenizer, prompt):
    calls = [
        tokenizer.encode(prompt.text + f'book_shipment(service="{service}")', add_special_tokens=False)
        for service in SERVICES
    ]
    length = len(prompt.input_token_ids)
    if any(tokens[:length] != prompt.input_token_ids for tokens in calls):
        raise ValueError("Adding a canonical shipment call changes the prompt tokens")
    ground, express = calls
    for index in range(length, min(len(ground), len(express))):
        if ground[index] != express[index]:
            return {
                "prefix_token_ids": ground[:index], "prediction_index": index - 1,
                "target_token_ids": {"Ground": ground[index], "Express": express[index]},
            }
    raise ValueError("Canonical shipment calls have no shared decision position")
