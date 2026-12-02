"""verl custom reward function for the order -> IDoc task.

Set `custom_reward_function.path=<this repository>/reward.py`
(the default `custom_reward_function.name` is `compute_score`).

score = 1.0 iff all checker rules pass. The checker sees only the model output
and the order text. `ground_truth` (the gold IDoc) is used ONLY for the
evaluation metrics field_acc and swap_rate, never for score or feedback.
Every call returns the same keys: verl stacks them per key and matches the
feedback to samples by position.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from orders.checker import RULES, check, feedback  # noqa: E402
from orders.fields import compare  # noqa: E402


def compute_score(data_source=None, solution_str: str = "", ground_truth: str | None = None,
                  extra_info: dict | None = None, hints: bool = False, assignment: bool = False, party: bool = False,
                  **kwargs) -> dict:
    order_text = (extra_info or {}).get("problem")
    res = check(solution_str, order_text, assignment=assignment, party=party)
    score = 1.0 if res.all_passed else 0.0

    out = {
        "score": score,
        "acc": score,
        "feedback": feedback(res, hints=hints),
        "n_problems": float(sum(len(r.messages) for r in res.rules if r.passed is False)),
    }
    for r in res.rules:
        out[f"r_{r.rule}"] = 1.0 if r.passed else 0.0

    field_acc, swap_rate = 0.0, 0.0
    if ground_truth:
        try:
            cmp = compare(ground_truth, solution_str)
            field_acc, swap_rate = cmp["field_acc"], cmp["swap_rate"]
        except Exception:  # eval metric must never crash training
            pass
    out["field_acc"] = float(field_acc)
    out["swap_rate"] = float(swap_rate)
    return out


def compute_score_hints(data_source=None, solution_str: str = "", ground_truth: str | None = None,
                        extra_info: dict | None = None, **kwargs) -> dict:
    """Same reward, instructive feedback (v2). Use custom_reward_function.name=compute_score_hints."""
    return compute_score(data_source, solution_str, ground_truth, extra_info, hints=True, **kwargs)


def compute_score_v3(data_source=None, solution_str: str = "", ground_truth: str | None = None,
                     extra_info: dict | None = None, **kwargs) -> dict:
    """Feedback v3: hints + messages that name the fix instead of quoting the wrong value, and a
    lenient parse so a raw '&' does not hide the other errors. Score and per-rule metrics are
    unchanged (strict check). Use custom_reward_function.name=compute_score_v3."""
    out = compute_score(data_source, solution_str, ground_truth, extra_info, hints=True, **kwargs)
    if out["feedback"]:
        res = check(solution_str, (extra_info or {}).get("problem"), lenient=True)
        out["feedback"] = feedback(res, hints=True, style="v3")
    return out


def compute_score_v4(data_source=None, solution_str: str = "", ground_truth: str | None = None,
                     extra_info: dict | None = None, **kwargs) -> dict:
    """Feedback v4 = v3 with arithmetic messages that name no value (see checker._rewrite_v4).
    Score and per-rule metrics unchanged. Use custom_reward_function.name=compute_score_v4."""
    out = compute_score(data_source, solution_str, ground_truth, extra_info, hints=True, **kwargs)
    if out["feedback"]:
        res = check(solution_str, (extra_info or {}).get("problem"), lenient=True)
        out["feedback"] = feedback(res, hints=True, style="v4")
    return out


def compute_score_v5(data_source=None, solution_str: str = "", ground_truth: str | None = None,
                     extra_info: dict | None = None, **kwargs) -> dict:
    """Feedback v5 = v4 + reminders of the conventions this order text calls for (orders.checker.reminders),
    stated whether or not the output violates them, so the slowly moving EMA teacher keeps already-learned
    conventions. Score and metrics unchanged. Use custom_reward_function.name=compute_score_v5."""
    out = compute_score(data_source, solution_str, ground_truth, extra_info, hints=True, **kwargs)
    if out["feedback"]:
        order_text = (extra_info or {}).get("problem")
        res = check(solution_str, order_text, lenient=True)
        out["feedback"] = feedback(res, hints=True, style="v5", order_text=order_text)
    return out


def compute_score_v6(data_source=None, solution_str: str = "", ground_truth: str | None = None,
                     extra_info: dict | None = None, **kwargs) -> dict:
    """Feedback v6 = v5, but the item-arithmetic message localises the wrong field via values found in the
    order text (orders.checker._rewrite_v6) and the PEINH reminder is conditioned on the order text.
    Score and metrics unchanged. Use custom_reward_function.name=compute_score_v6."""
    out = compute_score(data_source, solution_str, ground_truth, extra_info, hints=True, **kwargs)
    if out["feedback"]:
        order_text = (extra_info or {}).get("problem")
        res = check(solution_str, order_text, lenient=True)
        out["feedback"] = feedback(res, hints=True, style="v6", order_text=order_text)
    return out


def compute_score_v7(data_source=None, solution_str: str = "", ground_truth: str | None = None,
                     extra_info: dict | None = None, **kwargs) -> dict:
    """Feedback v7 = v5 + rule 6 'field assignment' (orders/assignment.py: material-number side, position
    numbers, street, name, postal code as partner number; order text + general knowledge only, undecidable
    cases are not checked). Rule 6 counts for the score. Use custom_reward_function.name=compute_score_v7."""
    out = compute_score(data_source, solution_str, ground_truth, extra_info, hints=True, assignment=True, **kwargs)
    if out["feedback"]:
        order_text = (extra_info or {}).get("problem")
        res = check(solution_str, order_text, lenient=True, assignment=True)
        out["feedback"] = feedback(res, hints=True, style="v7", order_text=order_text)
    return out


def compute_score_v8(data_source=None, solution_str: str = "", ground_truth: str | None = None,
                     extra_info: dict | None = None, **kwargs) -> dict:
    """Feedback v8 = v7 with cleaned feedback text: no v2 hints, each convention stated exactly once (in the
    standing reminders, which are skipped when a message already states them), uniform <TAG> notation, one
    wording per message type, and the '&' message quotes only the words around the '&'. Same score as v7.
    Without the reminders the teacher's prior pulls '&amp;' back to a raw '&' (token test: 89 % vs 33 %),
    so they stay. Use custom_reward_function.name=compute_score_v8."""
    out = compute_score(data_source, solution_str, ground_truth, extra_info, hints=False, assignment=True, **kwargs)
    if out["feedback"]:
        order_text = (extra_info or {}).get("problem")
        res = check(solution_str, order_text, lenient=True, assignment=True)
        out["feedback"] = feedback(res, hints=False, style="v8r", order_text=order_text)
    return out


EXPECTED_KEYS = {"score", "acc", "feedback", "n_problems", "field_acc", "swap_rate",
                 *(f"r_{name}" for name, _ in RULES)}
EXPECTED_KEYS_V7 = EXPECTED_KEYS | {"r_assignment"}
def compute_score_v9(data_source=None, solution_str: str = "", ground_truth: str | None = None,
                     extra_info: dict | None = None, **kwargs) -> dict:
    """Feedback v9: the conventions are part of the task (system prompt, variant xml_example_pce_spec_rules), so
    the feedback lists only the errors of this output: v8 text without standing reminders, plus rule 6. The user
    prompt is the order text only. Use custom_reward_function.name=compute_score_v9."""
    order_text = (extra_info or {}).get("problem")
    out = compute_score(data_source, solution_str, ground_truth, extra_info, hints=False, assignment=True, **kwargs)
    if out["feedback"]:
        res = check(solution_str, order_text, lenient=True, assignment=True)
        out["feedback"] = feedback(res, hints=False, style="v8", order_text=order_text)
    return out


def compute_score_v9p(data_source=None, solution_str: str = "", ground_truth: str | None = None,
                      extra_info: dict | None = None, **kwargs) -> dict:
    """XML with exactly the checker of the JSON run: compute_score_v9 plus the party check (customer vs. supplier,
    from labels and the letterhead). Use custom_reward_function.name=compute_score_v9p."""
    order_text = (extra_info or {}).get("problem")
    out = compute_score(data_source, solution_str, ground_truth, extra_info, hints=False, assignment=True, party=True,
                        **kwargs)
    if out["feedback"]:
        res = check(solution_str, order_text, lenient=True, assignment=True, party=True)
        out["feedback"] = feedback(res, hints=False, style="v8", order_text=order_text)
    return out


def compute_score_json_errors_only(data_source=None, solution_str: str = "", ground_truth: str | None = None,
                                   extra_info: dict | None = None, **kwargs) -> dict:
    """compute_score_json without the standing reminders: the feedback lists only this output's errors."""
    from orders import jsonfeedback
    old, jsonfeedback.REMINDERS = jsonfeedback.REMINDERS, False
    try:
        return compute_score_json(data_source, solution_str, ground_truth, extra_info, **kwargs)
    finally:
        jsonfeedback.REMINDERS = old


EXPECTED_KEYS_JSON = EXPECTED_KEYS_V7 | {"r_json"}


def compute_score_json(data_source=None, solution_str: str = "", ground_truth: str | None = None,
                       extra_info: dict | None = None, **kwargs) -> dict:
    """JSON run: the model writes the order as JSON (orders/prompt.py JSON_SCHEMA). A JSON that parses, is
    schema-valid and can be written as an IDoc (orders.jsoncontrol.json_to_idoc; r_json = 1) is written as
    the IDoc and checked by the v8 checker (rules 1-6), rule 6 with the party check (customer/supplier
    swapped). score = 1.0 iff all rules pass. Feedback in JSON terms (orders/jsonfeedback.py): JSON paths
    instead of IDoc tags, v8r reminders. Otherwise score 0 and the JSON problems are the feedback.
    field_acc / swap_rate compare the written IDoc with the gold (evaluation only).
    Use custom_reward_function.name=compute_score_json."""
    from orders.jsoncontrol import check_json, json_to_idoc
    from orders.jsonfeedback import RENDER_FAILED, check_messages, compose, schema_messages, value_problems

    order_text = (extra_info or {}).get("problem")
    out = {k: 0.0 for k in EXPECTED_KEYS_JSON}
    out["feedback"] = ""
    solution_str = solution_str if isinstance(solution_str, str) else ""

    try:
        parses, valid, obj, errs = check_json(solution_str)
    except Exception:  # e.g. RecursionError on absurdly nested input
        parses, valid, obj, errs = False, False, None, ["JSON parse error: unreadable"]
    idoc = None
    if valid:
        # dates json_to_idoc rejects, non-finite / absurdly large numbers and characters XML cannot hold
        # (these would make json_to_idoc or the checker raise) are JSON problems
        msgs = value_problems(obj)
        if not msgs:
            try:
                idoc = json_to_idoc(obj)
            except Exception:
                msgs = [RENDER_FAILED]
    else:
        msgs = schema_messages(solution_str, errs)
    if idoc is None:
        out["n_problems"] = float(len(msgs))
        out["feedback"] = compose([("json", m) for m in msgs], order_text)
        return out

    out["r_json"] = 1.0
    try:
        res = check(idoc, order_text, assignment=True, party=True)
        score = 1.0 if res.all_passed else 0.0
        out["score"] = out["acc"] = score
        out["n_problems"] = float(sum(len(r.messages) for r in res.rules if r.passed is False))
        for r in res.rules:
            out[f"r_{r.rule}"] = 1.0 if r.passed else 0.0
        if not res.all_passed:
            lines, _ = check_messages(res, obj)
            out["feedback"] = compose(lines, order_text)
    except Exception:  # the reward must never crash training: an output the checker cannot handle scores 0
        for k in out:
            if k.startswith("r_") and k != "r_json":
                out[k] = 0.0
        out["score"] = out["acc"] = 0.0
        out["n_problems"] = 1.0
        out["feedback"] = compose([("json", RENDER_FAILED)], order_text)

    if ground_truth:
        try:
            cmp = compare(ground_truth, idoc)
            out["field_acc"], out["swap_rate"] = float(cmp["field_acc"]), float(cmp["swap_rate"])
        except Exception:  # eval metric must never crash training
            pass
    return out
