import pytest

from synapse_backend.ctxdebug.tasks import (FAMILIES, build_case, build_suite, turn_groups, twin_fresh,
                                            twin_no_correction)


def test_suite_is_deterministic_and_split_by_family():
    a, split_a = build_suite(5, 41)
    b, _ = build_suite(5, 41)
    assert [c.turns for c in a] == [c.turns for c in b]
    held = {c.family for c in a if split_a[c.case_id] == "holdout"}
    seen = {c.family for c in a if split_a[c.case_id] == "discovery"}
    assert held and seen and not held & seen


def test_turn_structure_alternates_and_ends_with_question():
    for case in build_suite(8, 7)[0]:
        roles = [t.role for t in case.turns]
        assert roles[0] == "user" and roles[-1] == "user"
        assert all(x != y for x, y in zip(roles, roles[1:]))
        assert case.turns[-1].kind == "question" and case.old != case.new


def test_twins_isolate_what_the_model_can_do():
    case = build_case(FAMILIES[0], 3, 41)
    no_corr = twin_no_correction(case)
    fresh = twin_fresh(case)
    assert not any(t.kind in ("correction", "correction_ack") for t in no_corr.turns + fresh.turns)
    assert any(case.old in t.text for t in no_corr.turns) and not any(case.new in t.text for t in no_corr.turns)
    assert any(case.new in t.text for t in fresh.turns) and not any(case.old in t.text for t in fresh.turns)


def test_groups_cover_every_turn_before_the_question():
    case = build_case(FAMILIES[2], 0, 41)
    groups = turn_groups(case)
    assert len(groups) == len(case.turns) - 1
    assert groups[0] == "old_source" and "correction" in groups
    assert all(g == "other" for g, t in zip(groups, case.turns) if t.kind.startswith("distract"))


def test_distractors_never_mention_a_slot_value():
    values = {v.lower() for f in FAMILIES for v in f.values}
    from synapse_backend.ctxdebug.tasks import DISTRACTORS
    for user_text, assistant_text in DISTRACTORS:
        words = {w.strip(".,").lower() for w in (user_text + " " + assistant_text).split()}
        assert not words & values


def test_signed_influence_matches_hand_computation():
    torch = pytest.importorskip("torch")
    from synapse_backend.ctxdebug.synapse_trace import signed_influence

    # nodes: 0 embed, 1 feature, 2 logit_new, 3 logit_old.  feature = 2*embed; new = 3*feature; old = 1*feature
    a = torch.zeros(4, 4)
    a[1, 0] = 2.0
    a[2, 1] = 3.0
    a[3, 1] = 1.0
    readout = torch.tensor([0.0, 0.0, 1.0, -1.0])
    influence = signed_influence(a, readout)
    # shares: feature<-embed 1.0; new<-feature 1.0; old<-feature 1.0, so every chain is 1 and the readout is 1 - 1 = 0
    assert influence[1].item() == pytest.approx(0.0)
    # an independent embedding that only feeds `new` has positive influence, and one feeding only `old` negative
    b = torch.zeros(5, 5)
    b[3, 0] = 1.0
    b[3, 1] = 1.0
    b[4, 2] = 1.0
    out = signed_influence(b, torch.tensor([0.0, 0.0, 0.0, 1.0, -1.0]))
    assert out[0].item() == pytest.approx(0.5) and out[1].item() == pytest.approx(0.5)
    assert out[2].item() == pytest.approx(-1.0)
