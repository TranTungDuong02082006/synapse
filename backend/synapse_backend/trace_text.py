"""Attach observed text to trace nodes without assigning feature meanings."""

import re


def turn_text(turn):
    return turn.get("content", turn.get("text", ""))


def align_tokens(offsets, boundaries):
    """Clip tokenizer character offsets to the original message text."""
    spans = {}
    for turn_index, (start, end) in enumerate(boundaries):
        for position, (left, right) in enumerate(offsets):
            left, right = max(left, start), min(right, end)
            if left < right:
                spans[position] = (turn_index, left - start, right - start)
    return spans


def anchor_text(node, turns, spans):
    if node.position is None or node.kind == "logit":
        return None
    aligned = spans.get(node.position)
    if aligned is not None:
        turn_index, start, end = aligned
        text = turn_text(turns[turn_index])
        piece = text[start:end]
        first_word_char = end - len(piece.lstrip())
        boundaries = [0, *(match.end() for match in re.finditer(r"[.!?]+(?=\s|$)|\n+", text)), len(text)]
        left = max(index for index in boundaries if index <= first_word_char)
        right = min(index for index in boundaries if index >= end)
        phrase = text[left:right].strip()
        if not phrase or len(phrase) > 72:
            words = list(re.finditer(r"\S+", text[left:right]))
            nearby = [i for i, word in enumerate(words) if word.start() + left < end and word.end() + left > start]
            if nearby:
                a, b = words[max(0, nearby[0] - 2)].start(), words[min(len(words) - 1, nearby[-1] + 2)].end()
                phrase = text[left + a:left + b]
            else:
                phrase = piece
        return {"turn_index": turn_index, "start": start, "end": end,
                "text": piece, "phrase": phrase}
    for turn_index, turn in enumerate(turns):
        if turn["span"]["start"] <= node.position < turn["span"]["end"]:
            text = turn_text(turn)
            if text:
                return {"turn_index": turn_index, "phrase": text[:72]}
    return None


def node_context(node, turns, spans, answer, *, reply_piece=None):
    result = {
        "anchor": anchor_text(node, turns, spans),
        "token_id": node.token_id, "feature_index": node.feature_index,
        "feature_id": node.feature_id, "layer": node.layer, "position": node.position,
    }
    if node.kind == "logit":
        result["token_text"] = answer
    elif node.kind == "embedding" and result["anchor"] and "text" in result["anchor"]:
        result["token_text"] = result["anchor"]["text"]
    elif node.kind == "embedding" and reply_piece is not None:
        result["token_text"] = reply_piece
        result["reply_prefix"] = True
    return result
