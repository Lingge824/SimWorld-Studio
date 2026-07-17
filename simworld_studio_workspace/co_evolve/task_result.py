from collections import Counter
from typing import Any, Dict


def _count(items, key):
    c = Counter()
    for x in items:
        c[str(x.get(key, "unknown"))] += 1
    return dict(c)


def _main_failure(counts):
    failures = {k: v for k, v in counts.items() if k != "success"}
    if not failures:
        return None
    return max(failures.items(), key=lambda x: x[1])[0]


def build_task_result(gen_record: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert one generation's raw result into a standard framework-level result.

    This does not change the experiment.
    It only makes the result easier to validate, compare, and feed into the next generation.
    """

    sampler_stats = gen_record.get("sampler_stats", {})
    episodes = gen_record.get("episode_results", [])

    requested = sampler_stats.get("requested", gen_record.get("n_episodes", len(episodes)))
    generated = sampler_stats.get("generated", len(episodes))
    fallback = sampler_stats.get("fallback_without_bounds", 0)

    fallback_rate = fallback / generated if generated else 1.0
    generation_rate = generated / requested if requested else 0.0

    # validity: can we trust this generation's evidence?
    reject_reasons = []
    revise_reasons = []

    if generated == 0:
        reject_reasons.append("no_generated_episodes")

    if generation_rate < 0.5:
        reject_reasons.append("too_few_generated_episodes")
    elif generation_rate < 0.8:
        revise_reasons.append("some_episode_generation_failures")

    if fallback_rate > 0.3:
        reject_reasons.append("too_much_global_fallback")
    elif fallback_rate > 0:
        revise_reasons.append("some_global_fallback")

    validity = {
        "valid": len(reject_reasons) == 0,
        "requested_episodes": requested,
        "generated_episodes": generated,
        "generation_rate": round(generation_rate, 3),
        "fallback_rate": round(fallback_rate, 3),
        "reject_reasons": reject_reasons,
        "revise_reasons": revise_reasons,
        "sampler_stats": sampler_stats,
    }

    # metrics: what happened numerically?
    sr = gen_record.get("sr", gen_record.get("SR", 0.0))
    spl = gen_record.get("spl", gen_record.get("SPL", 0.0))

    spec_diff = gen_record.get("spec_difficulty", gen_record.get("difficulty_score", 0.0))
    sampled_diff = gen_record.get("sampled_avg_difficulty", spec_diff)
    difficulty_gap = spec_diff - sampled_diff

    metrics = {
        "SR": round(float(sr), 4),
        "SPL": round(float(spl), 4),
        "spec_difficulty": round(float(spec_diff), 4),
        "sampled_avg_difficulty": round(float(sampled_diff), 4),
        "difficulty_gap": round(float(difficulty_gap), 4),
    }

    # diagnosis: why did it happen?
    failure_counts = gen_record.get("failure_diagnosis_counts")
    if failure_counts is None:
        failure_counts = _count(episodes, "failure_diagnosis")

    sampling_counts = _count(episodes, "sampling_mode")

    primary_failure = _main_failure(failure_counts)

    diagnosis = {
        "failure_diagnosis_counts": failure_counts,
        "primary_failure_mode": primary_failure,
        "sampling_mode_counts": sampling_counts,
    }

    # short feedback for the next generation
    summary_parts = []

    if validity["valid"]:
        summary_parts.append(
            f"Evidence is valid: {generated}/{requested} episodes generated, "
            f"fallback_rate={fallback_rate:.2f}."
        )
    else:
        summary_parts.append(
            "Evidence may be unreliable: "
            + ", ".join(reject_reasons)
            + "."
        )

    summary_parts.append(
        f"Performance: SR={float(sr):.2f}, SPL={float(spl):.3f}."
    )

    summary_parts.append(
        f"Difficulty gap: intended={float(spec_diff):.2f}, "
        f"sampled={float(sampled_diff):.2f}, "
        f"gap={float(difficulty_gap):.2f}."
    )

    if primary_failure:
        summary_parts.append(f"Main failure mode: {primary_failure}.")

    return {
        "schema_version": "task_result.v0.1",
        "generation": gen_record.get("generation"),
        "task_name": gen_record.get("task_type", "pointnav"),
        "validity": validity,
        "metrics": metrics,
        "diagnosis": diagnosis,
        "feedback_summary": " ".join(summary_parts),
    }
