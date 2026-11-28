"""Small, deterministic verifiers. Expected answers are never sent to the policy."""
import json
import math
import re
import unicodedata


def final_answer(text):
    text = text.strip()
    if "<think>" in text:
        if text.count("<think>") != 1 or text.count("</think>") != 1:
            return None
        if text.index("</think>") < text.index("<think>") or text.split("<think>")[0].strip():
            return None
        text = text.split("</think>", 1)[1].strip()
    elif "</think>" in text:
        return None
    return unicodedata.normalize("NFKC", text).strip()


def validate_verifier(spec):
    kind = spec.get("type")
    if kind not in {"exact", "number", "json"} or "answer" not in spec:
        raise ValueError("Verifier needs type=exact|number|json and an answer")
    if kind == "exact" and not isinstance(spec["answer"], str):
        raise ValueError("Exact verifier answer must be a string")
    if kind == "number":
        answer, tolerance = float(spec["answer"]), float(spec.get("atol", 1e-8))
        if not math.isfinite(answer) or not math.isfinite(tolerance) or not 0 <= tolerance <= 1:
            raise ValueError("Numeric answer/tolerance must be finite; 0 <= atol <= 1")


def verify(text, spec, terminated=True):
    validate_verifier(spec)
    answer = final_answer(text)
    if answer is None or not terminated:
        return 0.0
    expected = spec["answer"]
    if spec["type"] == "exact":
        return float(answer == unicodedata.normalize("NFKC", expected).strip())
    if spec["type"] == "number":
        if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", answer):
            return 0.0
        value = float(answer)
        return float(math.isfinite(value) and math.isclose(value, float(expected), rel_tol=0,
                                                         abs_tol=float(spec.get("atol", 1e-8))))
    try:
        def pairs(items):
            result = {}
            for key, value in items:
                if key in result:
                    raise ValueError("Duplicate JSON key")
                result[key] = value
            return result
        def reject_constant(value):
            raise ValueError(f"Nonfinite JSON value: {value}")
        value = json.loads(answer, object_pairs_hook=pairs, parse_constant=reject_constant)
        # JSON identity must not treat True as the integer 1.
        return float(json.dumps(value, sort_keys=True, ensure_ascii=False) ==
                     json.dumps(expected, sort_keys=True, ensure_ascii=False))
    except (ValueError, TypeError):
        return 0.0


def read_episodes(path):
    episodes = []
    with open(path, encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not row.get("turns") or not isinstance(row.get("system", ""), str):
                    raise ValueError("Episode needs a nonempty turns list and string system")
                for turn in row["turns"]:
                    if not isinstance(turn.get("user"), str) or not turn["user"].strip():
                        raise ValueError("Each turn needs nonempty user text")
                    validate_verifier(turn["verifier"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            episodes.append(row)
    if not episodes:
        raise ValueError("No RL episodes found")
    return episodes
