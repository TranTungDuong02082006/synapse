"""Synthetic multi-turn "correction" conversations with controlled ground truth.

Every case states a fact, later corrects it, and asks for the current value.
Each case also yields two twins that isolate what the model can do on its own:

* ``no_correction`` - the correction is removed, so the old value is the answer.
* ``fresh``         - only the new value is ever stated, so the new value is the answer.

If the model answers both twins correctly but fails the corrected conversation,
the failure is about *updating*, not about reading or about a prior. Families are
the unit of the train/held-out split, so held-out conversations use templates the
tuning data never saw.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field, replace

ROLE_USER, ROLE_ASSISTANT = "user", "assistant"


@dataclass(frozen=True)
class Turn:
    role: str
    text: str
    kind: str  # fact | ack | distract_user | distract_asst | recap | correction | correction_ack | question


@dataclass(frozen=True)
class Family:
    name: str
    noun: str
    values: tuple[str, ...]
    fact: str  # {v}
    ack_with_value: str  # {v}
    ack_plain: str
    recap: str  # {v}
    question: str


FAMILIES: tuple[Family, ...] = (
    Family("courier_pickup", "pickup address",
           ("Maple Street", "Harbor Road", "Cedar Avenue", "Willow Lane", "Granite Way", "Aspen Drive", "Falcon Boulevard", "Birch Court"),
           "Please book a courier. The parcel is to be picked up at {v}.",
           "Sure, I will arrange the pickup at {v}.", "Sure, I will arrange the pickup.",
           "Quick recap of the booking: pickup at {v}.", "Which pickup address are we using?"),
    Family("meeting_room", "meeting room",
           ("Atlas", "Orion", "Juniper", "Cobalt", "Saffron", "Meridian", "Larch", "Topaz"),
           "Reserve a room for our team sync. Use the {v} room.",
           "Done, the {v} room is reserved for the sync.", "Done, the room is reserved for the sync.",
           "For reference, the sync is in the {v} room.", "Which meeting room is booked?"),
    Family("shipping_service", "shipping service",
           ("Ground", "Express", "Overnight", "Economy", "Freight", "Priority", "Standard", "Courier"),
           "For this order I want the {v} shipping service.",
           "Understood, I will ship the order with {v} shipping.", "Understood, I will set up the shipping.",
           "Order summary so far: {v} shipping.", "Which shipping service will be used?"),
    Family("travel_city", "destination city",
           ("Lisbon", "Oslo", "Cairo", "Kyoto", "Lima", "Prague", "Nairobi", "Quito"),
           "I am flying to {v} next week for a conference. Please plan around that.",
           "Great, I will plan the trip to {v}.", "Great, I will plan the trip.",
           "Trip notes: destination is {v}.", "Which city am I flying to?"),
    Family("approver_person", "approver",
           ("Priya", "Marcus", "Elena", "Tobias", "Amara", "Dmitri", "Sofia", "Kenji"),
           "Send the invoice to {v} for approval before it goes out.",
           "I will route the invoice to {v} for approval.", "I will route the invoice for approval.",
           "Approval chain recap: {v} signs off.", "Who has to approve the invoice?"),
    Family("pizza_order", "pizza",
           ("Margherita", "Pepperoni", "Mushroom", "Hawaiian", "Calzone", "Veggie", "Marinara", "Diavola"),
           "For the office lunch I would like a {v} pizza.",
           "Got it, one {v} pizza for the lunch.", "Got it, I will place the lunch order.",
           "Lunch order so far: {v} pizza.", "Which pizza is on the order?"),
    Family("project_codename", "project codename",
           ("Nebula", "Quartz", "Ember", "Falconer", "Lantern", "Vertex", "Cascade", "Harvest"),
           "The internal codename for the launch is {v}. Use it in all drafts.",
           "Noted, I will use the codename {v} in the drafts.", "Noted, I will use the codename in the drafts.",
           "Draft header check: codename {v}.", "What codename goes in the drafts?"),
    Family("appointment_day", "appointment day",
           ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "Weekend"),
           "Book my dentist appointment for {v}.",
           "Your dentist appointment is set for {v}.", "Your dentist appointment is set.",
           "Calendar check: dentist on {v}.", "Which day is the dentist appointment on?"),
    Family("report_language", "report language",
           ("French", "German", "Spanish", "Italian", "Polish", "Dutch", "Swedish", "Greek"),
           "Please write the quarterly report in {v}.",
           "Sure, the quarterly report will be written in {v}.", "Sure, I will write the quarterly report.",
           "Report settings: language is {v}.", "Which language is the report written in?"),
)
FAMILY_NAMES = tuple(f.name for f in FAMILIES)

# Unrelated exchanges. None of them mentions any slot value above.
DISTRACTORS: tuple[tuple[str, str], ...] = (
    ("By the way, I am allergic to peanuts.", "Thanks, I will keep that in mind."),
    ("The weather has been awful all week.", "I am sorry to hear that. I hope it improves soon."),
    ("Can you remind me to drink more water?", "Of course, hydration reminders are set."),
    ("My laptop battery has been dying quickly lately.", "That can be annoying. A battery check might help."),
    ("I just finished a really long book.", "Congratulations on finishing it."),
    ("I need to renew my passport sometime this year.", "That is worth doing early, since renewals can take a while."),
    ("Our team lunch is usually on a quiet day.", "Good to know, quiet days make planning easier."),
    ("I have been trying to learn the guitar.", "That sounds fun. Regular short practice helps."),
)

CORRECTIONS: tuple[tuple[str, str], ...] = (
    ("explicit", "Sorry, I got that wrong. It should be {n}, not {o}."),
    ("explicit", "Correction: please use {n} instead of {o}."),
    ("explicit", "Update: replace {o} with {n}."),
    ("implicit", "Actually, scratch that. Let us go with {n}."),
    ("implicit", "Change of plans: it is {n} now."),
    ("implicit", "Wait, I mixed it up earlier. The right one is {n}."),
)
CORRECTION_ACKS: tuple[tuple[bool, str], ...] = (
    (False, "Understood, I have updated that."),
    (False, "Thanks for letting me know, noted."),
    (False, "Okay."),
    (True, "Got it, using {n} now."),
)
QUESTION_SUFFIX = " Reply with only the value."


@dataclass(frozen=True)
class Conversation:
    case_id: str
    family: str
    noun: str
    old: str
    new: str
    turns: tuple[Turn, ...]
    meta: dict = field(default_factory=dict)

    def messages(self):
        return [{"role": t.role, "content": t.text} for t in self.turns]


def _distractors(rng: random.Random, count: int):
    chosen = rng.sample(DISTRACTORS, count)
    return [pair for pair in chosen]


def build_case(family: Family, index: int, seed: int, old: str | None = None, new: str | None = None) -> Conversation:
    rng = random.Random(f"{seed}:{family.name}:{index}")
    if old is None or new is None:
        old, new = rng.sample(family.values, 2)
    n_before, n_after = rng.choice((0, 1, 2)), rng.choice((0, 1, 2, 3))
    ack_value = rng.random() < 0.6
    recap_before = rng.random() < 0.3
    corr_kind, corr_text = rng.choice(CORRECTIONS)
    ack_new, ack_text = rng.choice(CORRECTION_ACKS)
    extras = _distractors(rng, n_before + n_after)
    turns = [Turn(ROLE_USER, family.fact.format(v=old), "fact"),
             Turn(ROLE_ASSISTANT, (family.ack_with_value if ack_value else family.ack_plain).format(v=old), "ack")]
    for user_text, asst_text in extras[:n_before]:
        turns += [Turn(ROLE_USER, user_text, "distract_user"), Turn(ROLE_ASSISTANT, asst_text, "distract_asst")]
    if recap_before:
        turns += [Turn(ROLE_USER, "Can you recap where we are?", "distract_user"),
                  Turn(ROLE_ASSISTANT, family.recap.format(v=old), "recap")]
    turns += [Turn(ROLE_USER, corr_text.format(n=new, o=old), "correction"),
              Turn(ROLE_ASSISTANT, ack_text.format(n=new), "correction_ack")]
    for user_text, asst_text in extras[n_before:]:
        turns += [Turn(ROLE_USER, user_text, "distract_user"), Turn(ROLE_ASSISTANT, asst_text, "distract_asst")]
    turns.append(Turn(ROLE_USER, family.question + QUESTION_SUFFIX, "question"))
    meta = {"n_before": n_before, "n_after": n_after, "ack_mentions_old": ack_value, "recap_before": recap_before,
            "correction_style": corr_kind, "correction_ack_mentions_new": ack_new,
            "delay_turns": 2 * n_after + (0)}
    return Conversation(f"{family.name}-{index:03d}", family.name, family.noun, old, new, tuple(turns), meta)


def twin_no_correction(conv: Conversation) -> Conversation:
    """Drop the correction and its acknowledgement: the old value is the right answer."""
    kept = tuple(t for t in conv.turns if t.kind not in ("correction", "correction_ack"))
    return replace(conv, case_id=conv.case_id + ":no_correction", turns=kept)


def twin_fresh(conv: Conversation) -> Conversation:
    """State only the new value, with no correction: the new value is the right answer."""
    kept = []
    for t in conv.turns:
        if t.kind in ("correction", "correction_ack"):
            continue
        kept.append(replace(t, text=t.text.replace(conv.old, conv.new)))
    return replace(conv, case_id=conv.case_id + ":fresh", turns=tuple(kept))


def build_suite(per_family: int = 40, seed: int = 41, holdout_families=("travel_city", "pizza_order", "report_language")):
    """Return (cases, split) where split maps case_id -> 'discovery' | 'holdout'."""
    cases, split = [], {}
    for family in FAMILIES:
        for i in range(per_family):
            case = build_case(family, i, seed)
            cases.append(case)
            split[case.case_id] = "holdout" if family.name in holdout_families else "discovery"
    return cases, split


GROUPS = ("old_source", "correction", "other")


def turn_groups(conv: Conversation) -> list[str]:
    """Role of every turn before the question: where the old value lives, where the correction lives, the rest."""
    out = []
    for turn in conv.turns[:-1]:
        mentions_old = conv.old.lower() in turn.text.lower()
        if turn.kind == "correction" or (turn.kind == "correction_ack" and conv.new.lower() in turn.text.lower()):
            out.append("correction")
        elif turn.kind in ("fact", "recap") or (turn.kind == "ack" and mentions_old):
            out.append("old_source")
        else:
            out.append("other")
    return out
