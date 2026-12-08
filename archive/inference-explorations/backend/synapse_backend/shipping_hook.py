"""Apply a per-layer Gemma Scope feature at a verified token."""

from contextlib import ExitStack, contextmanager
from math import isfinite
from random import Random

from .shipping_policy import RULE


def matched_features(norms, reference, excluded, seeds, *, case_id):
    low = reference * (1 - RULE["random_norm_tolerance"])
    high = reference * (1 + RULE["random_norm_tolerance"])
    pool = sorted(key for key, value in norms.items()
                  if key not in excluded and isfinite(value) and value > 0 and low <= value <= high)
    selected = {}
    for seed in seeds:
        selected[seed] = pool.pop(Random(f"{seed}:{case_id}").randrange(len(pool))) if pool else None
    return selected


class GemmaFeatureHook:
    def __init__(self, model, transcoders):
        self.model = model
        self.layers = model.model.layers if model.config.model_type == "gemma3_text" else model.model.language_model.layers
        if (transcoders.feature_input_hook, transcoders.feature_output_hook) != ("mlp.hook_in", "hook_mlp_out"):
            raise ValueError("Transcoder hook names do not match the locked Gemma tensor")
        if len(self.layers) != len(transcoders):
            raise ValueError("Transcoder must cover every language-model layer")
        self.transcoders = transcoders

    @contextmanager
    def capture(self, layer_index, position, prefix_length, *, feature=None, factor=1.0, decode_prefix=None):
        """Patch at one prefill site or at a verified prefix in cached decoding."""
        layer = self.layers[layer_index]
        transcoder = self.transcoders[layer_index]
        limit = len(decode_prefix) if decode_prefix is not None else prefix_length
        if not 0 <= position < limit or (feature is not None and not 0 <= feature < transcoder.d_transcoder):
            raise ValueError("Feature or prefill position is outside the model")
        if decode_prefix is not None and not prefix_length <= position == limit - 1:
            raise ValueError("A decision-prefix hook must resolve at a generated token")
        result = {}
        captured = None
        actual_prefix = []
        local_position = None
        collecting = True

        def observe_tokens(_module, _inputs, kwargs):
            nonlocal local_position, collecting
            local_position = None
            if not collecting:
                return
            ids = kwargs.get("input_ids")
            expected = 1 if actual_prefix else prefix_length
            if ids is None or ids.shape != (1, expected):
                raise RuntimeError("Expected one cached decoding token after the locked input")
            actual_prefix.extend(ids[0].tolist())
            if actual_prefix != decode_prefix[:len(actual_prefix)]:
                collecting = False
            elif len(actual_prefix) == limit:
                local_position = expected - 1
                collecting = False

        def token_index(output):
            if decode_prefix is not None:
                return local_position
            if output.shape[:2] == (1, prefix_length):
                return position
            if not result or output.shape[:2] != (1, 1):
                raise RuntimeError("Unexpected decoding shape for the locked prefill hook")
            return None

        def capture_input(_module, _inputs, output):
            nonlocal captured
            index = token_index(output)
            if index is not None:
                if captured is not None:
                    raise RuntimeError("Feature hook encountered a second full prefill")
                captured = output[0, index]

        def update_output(_module, _inputs, output):
            index = token_index(output)
            if index is None:
                return None
            if captured is None:
                raise RuntimeError("Output hook ran before its paired transcoder input")
            activations = transcoder.encode(captured)
            original = output[0, index]
            if feature is None:
                result.update(activations=activations, original=original)
                return None
            activation = float(activations[feature])
            delta = self.updated_value(original, transcoder, activations, feature, factor)
            norm = float((delta.float() - original.float()).norm())
            if not all(isfinite(value) for value in (activation, norm)):
                raise ValueError("Non-finite activation or change at the hook site")
            result.update(layer=layer_index, position=position, feature_index=feature,
                          activation=activation, delta_norm=norm)
            if norm == 0:
                return None
            patched = output.clone()
            patched[0, index] = delta
            return patched

        with ExitStack() as stack:
            if decode_prefix is not None:
                stack.callback(self.model.register_forward_pre_hook(observe_tokens, with_kwargs=True).remove)
            stack.callback(layer.pre_feedforward_layernorm.register_forward_hook(capture_input).remove)
            stack.callback(layer.post_feedforward_layernorm.register_forward_hook(update_output).remove)
            yield result
            if not result:
                if decode_prefix is None:
                    raise RuntimeError("Expected hook never observed the locked prefill")
                result["guard"] = "decision_prefix_not_reached"

    @staticmethod
    def updated_value(original, transcoder, activations, feature, factor):
        decoder = transcoder._get_decoder_vectors(feature).to(original.device)
        return (original.float() + (factor - 1) * activations[feature].float() * decoder.float()).to(original.dtype)

    def norms(self, layer, position, tokens, forward, targets, factor):
        with self.capture(layer, position, len(tokens)) as snapshot:
            forward(tokens, targets)
        activations, original = snapshot["activations"], snapshot["original"]
        active = activations.nonzero().flatten()
        if not active.numel():
            return {}
        # Measure after casting back to the dtype used at the hook, in one batch.
        decoder = self.transcoders[layer]._get_decoder_vectors(active).to(original.device).float()
        updated = (original.float() + ((factor - 1) * activations[active].float()).unsqueeze(1) * decoder)
        norms = (updated.to(original.dtype).float() - original.float()).norm(dim=1)
        return dict(zip(active.tolist(), norms.tolist(), strict=True))

    def match_amplifications(self, layer, position, tokens, forward, targets, features, *, max_factor, tolerance):
        """Match measured post-cast L2 changes at one token using a shared prefill probe."""
        with self.capture(layer, position, len(tokens)) as snapshot:
            forward(tokens, targets)
        activations, original = snapshot["activations"], snapshot["original"]
        transcoder = self.transcoders[layer]

        def norm(feature, factor):
            updated = self.updated_value(original, transcoder, activations, feature, factor)
            return float((updated.float() - original.float()).norm())

        available = {feature: norm(feature, max_factor) for feature in features}
        if not available or any(not isfinite(value) or value <= 0 for value in available.values()):
            return None
        target = min(available.values())
        matched = {}
        for feature, at_cap in available.items():
            best = (max_factor, at_cap)
            if at_cap != target:
                low, high = 1.0, max_factor
                for _ in range(14):
                    factor = (low + high) / 2
                    measured = norm(feature, factor)
                    if not isfinite(measured):
                        return None
                    if measured > 0 and abs(measured - target) < abs(best[1] - target):
                        best = factor, measured
                    if measured < target:
                        low = factor
                    else:
                        high = factor
            matched[feature] = {"factor": best[0], "norm": best[1]}
        norms = [value["norm"] for value in matched.values()]
        return matched if max(norms) - min(norms) <= tolerance * max(norms) else None
