from typing import Any, Dict


def decide_task_result(task_result: Dict[str, Any]) -> Dict[str, Any]:
    """
    Decide whether this generation's evidence should be kept, rejected, or revised.

    keep:
        Evidence is valid and can be used for the next generation.
    reject:
        Evidence is unreliable and should not guide the next generation.
    revise:
        Evidence is valid, but some part of the setup or execution needs adjustment.
    """

    validity = task_result.get("validity", {})
    metrics = task_result.get("metrics", {})
    diagnosis = task_result.get("diagnosis", {})

    reasons = []
    next_action = "use_result_for_next_generation"

    # 1. Evidence validity check
    if not validity.get("valid", False):
        return {
            "decision": "reject",
            "reasons": validity.get("reject_reasons", ["invalid_evidence"]),
            "next_action": "do_not_use_result_for_feedback",
        }

    fallback_rate = float(validity.get("fallback_rate", 0.0) or 0.0)
    generation_rate = float(validity.get("generation_rate", 1.0) or 1.0)

    if fallback_rate > 0.3:
        return {
            "decision": "reject",
            "reasons": ["too_much_global_fallback"],
            "next_action": "fix_sampling_before_using_result",
        }

    if generation_rate < 0.8:
        reasons.append("low_episode_generation_rate")

    # 2. Difficulty mismatch check
    difficulty_gap = abs(float(metrics.get("difficulty_gap", 0.0) or 0.0))
    if difficulty_gap > 1.0:
        reasons.append("large_difficulty_gap")
        next_action = "revise_difficulty_or_sampling"

    # 3. Rollout / agent execution check
    primary_failure = str(diagnosis.get("primary_failure_mode", "") or "")

    if "llm_error" in primary_failure:
        reasons.append("agent_llm_error")
        next_action = "inspect_rollout_or_llm_response"

    if "wave_exception" in primary_failure or "exception" in primary_failure:
        reasons.append("rollout_execution_exception")
        next_action = "inspect_rollout_execution"

    # 4. Performance-based curriculum hint
    sr = float(metrics.get("SR", 0.0) or 0.0)

    if sr > 0.8:
        reasons.append("task_may_be_too_easy")
        next_action = "increase_task_challenge"
    elif sr < 0.2 and not reasons:
        reasons.append("low_success_rate")
        next_action = "hold_or_reduce_task_challenge"

    # 5. Final decision
    if reasons:
        decision = "revise"
    else:
        decision = "keep"
        reasons.append("valid_and_interpretable_evidence")

    return {
        "schema_version": "decision.v0.1",
        "generation": task_result.get("generation"),
        "task_name": task_result.get("task_name"),
        "decision": decision,
        "reasons": reasons,
        "next_action": next_action,
    }
