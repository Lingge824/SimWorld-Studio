"""Global context manager for co-evolution.

Manages the information flow between coding agent and embodied agent:
  - Coding agent sees: nav agent's L2/L3 memory + performance history
  - Nav agent sees: only its own memory (L1/L2/L3)
  - Each agent's memory is independent but the context manager
    provides a unified view for the coding agent's prompt.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)


class CoEvolveContextManager:
    """Aggregates context from both agents for prompt construction."""

    def __init__(self):
        self.gen_results: List[Dict[str, Any]] = []
        self._all_episode_results: List[Dict[str, Any]] = []

    def add_generation(self, gen_record: Dict[str, Any]):
        self.gen_results.append(gen_record)
        self._all_episode_results.extend(gen_record.get("episode_results", []))

    def get_nav_context_for_coding_agent(self, nav_memory) -> Dict[str, str]:
        """Extract nav agent's memory state for the coding agent to see.

        Returns dict with keys: strategies, l3_skills, performance_summary
        """
        strategies = []
        l3_section = ""

        if hasattr(nav_memory, 'query'):
            strategies = nav_memory.query("", k=10)

        if hasattr(nav_memory, 'get_system_prompt_section'):
            l3_section = nav_memory.get_system_prompt_section()

        # Build performance summary — LAST EPOCH ONLY (no historical context).
        # The coding agent should react to fresh evidence; cumulative history
        # was causing it to anchor on stale failure narratives.
        perf_lines = []
        if self.gen_results:
            r = self.gen_results[-1]
            sr = r.get("sr", 0)
            spl = r.get("spl", 0)
            diff = r.get("difficulty_score", 0)
            scene = r.get("scene_id", "?")
            spec_diff = r.get("spec_difficulty", diff)
            sampled_diff = r.get("sampled_avg_difficulty", None)
            sampler = r.get("sampler_stats") or {}
            bounded_attempts = int(sampler.get("bounded_attempts", 0) or 0)
            bounded_successes = int(sampler.get("bounded_successes", 0) or 0)
            fallback_without_bounds = int(sampler.get("fallback_without_bounds", 0) or 0)
            episode_gen_failed = int(sampler.get("episode_gen_failed", 0) or 0)
            generated = int(sampler.get("generated", r.get("n_episodes", 0)) or 0)

            diff_text = f"spec_diff={float(spec_diff):.2f}"
            if sampled_diff is not None:
                gap = float(spec_diff) - float(sampled_diff)
                diff_text += f" sampled_avg={float(sampled_diff):.2f} gap={gap:+.2f}"

            dense_attempts = int(sampler.get("dense_bounded_attempts", 0) or 0)
            dense_successes = int(sampler.get("dense_bounded_successes", 0) or 0)
            expanded_attempts = int(sampler.get("expanded_bounds_attempts", 0) or 0)
            expanded_successes = int(sampler.get("expanded_bounds_successes", 0) or 0)

            sampler_text = (
                f"sampler: bounded_success={bounded_successes}/{bounded_attempts}, "
                f"dense_success={dense_successes}/{dense_attempts}, "
                f"expanded_success={expanded_successes}/{expanded_attempts}, "
                f"fallback_without_bounds={fallback_without_bounds}, "
                f"generated={generated}, gen_failed={episode_gen_failed}"
            )

            perf_lines.append(
                f"Epoch {r.get('generation','?')}: SR={sr:.0%} SPL={spl:.3f} "
                f"diff={diff:.1f} scene={scene} "
                f"path={r.get('min_path_cm',0):.0f}-{r.get('max_path_cm',0):.0f}cm; "
                f"{diff_text}; {sampler_text}"
            )

        # Rolling / EMA SR — coding agent sees smoothed signal, not a single noisy datapoint.
        # With n=4 eps/gen, a single SR has only 5 possible values; any one reading is
        # mostly noise. EMA over last 5 epochs gives the coding agent a stable feedback
        # signal to act on.
        rolling_sr = 0.0
        ema_sr = 0.0
        if self.gen_results:
            recent = self.gen_results[-5:]
            rolling_sr = sum(r.get("sr", 0) for r in recent) / len(recent)
            alpha = 0.4
            ema_sr = self.gen_results[0].get("sr", 0)
            for r in self.gen_results[1:]:
                ema_sr = alpha * r.get("sr", 0) + (1 - alpha) * ema_sr

        # How many consecutive epochs has rolling SR been out of the ZPD band?
        ZPD_LO, ZPD_HI = 0.5, 0.75
        out_of_band_streak = 0
        last_sr_in_band = None
        for r in reversed(self.gen_results):
            sr_i = r.get("sr", 0)
            in_band = ZPD_LO <= sr_i <= ZPD_HI
            if last_sr_in_band is None:
                last_sr_in_band = in_band
            if in_band == last_sr_in_band:
                if not in_band:
                    out_of_band_streak += 1
            else:
                break

        # Scene stability — how many epochs on current scene
        current_scene_streak = 0
        if self.gen_results:
            last_scene = self.gen_results[-1].get("scene_id", "?")
            for r in reversed(self.gen_results):
                if r.get("scene_id", "?") == last_scene:
                    current_scene_streak += 1
                else:
                    break

        if self.gen_results:
            last_sr = self.gen_results[-1].get("sr", 0)
            rolling_summary = (
                f"Rolling-5 SR={rolling_sr:.2f}, EMA SR={ema_sr:.2f}, "
                f"last-epoch SR={last_sr:.2f}. "
                f"Out-of-ZPD streak={out_of_band_streak}. "
                f"Current scene kept for {current_scene_streak} epoch(s)."
            )
        else:
            rolling_summary = "(no data yet)"

        # Diagnosis-level failure analysis for the coding agent.
        recent_eps = self._all_episode_results[-12:]
        failures = [e for e in recent_eps if e.get("SR", 0) == 0]
        fail_lines = [f"{len(failures)}/{len(recent_eps)} recent episodes failed"]

        if self.gen_results:
            last = self.gen_results[-1]

            decision = last.get("decision") or {}
            task_result = last.get("task_result") or {}

            if decision:
                fail_lines.append(
                    "Framework decision: "
                    f"{decision.get('decision', 'unknown')} "
                    f"reasons={decision.get('reasons', [])} "
                    f"next_action={decision.get('next_action', 'unknown')}."
                )

            feedback_summary = task_result.get("feedback_summary")
            if feedback_summary:
                fail_lines.append(f"Task result summary: {feedback_summary}")

            sampler = last.get("sampler_stats") or {}
            if sampler:
                fail_lines.append(
                    "Sampler reliability: "
                    f"bounded_success={int(sampler.get('bounded_successes', 0) or 0)}/"
                    f"{int(sampler.get('bounded_attempts', 0) or 0)}, "
                    f"fallback_without_bounds={int(sampler.get('fallback_without_bounds', 0) or 0)}, "
                    f"dense_success={int(sampler.get('dense_bounded_successes', 0) or 0)}/"
                    f"{int(sampler.get('dense_bounded_attempts', 0) or 0)}, "
                    f"expanded_success={int(sampler.get('expanded_bounds_successes', 0) or 0)}/"
                    f"{int(sampler.get('expanded_bounds_attempts', 0) or 0)}, "
                    f"fallback_successes={int(sampler.get('fallback_successes', 0) or 0)}, "
                    f"episode_gen_failed={int(sampler.get('episode_gen_failed', 0) or 0)}."
                )

            counts = last.get("failure_diagnosis_counts") or {}
            if counts:
                counts_text = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
                fail_lines.append(f"Failure diagnosis counts: {counts_text}.")

            spec_diff = last.get("spec_difficulty", last.get("difficulty_score", 0))
            sampled_diff = last.get("sampled_avg_difficulty", None)
            if sampled_diff is not None:
                gap = float(spec_diff) - float(sampled_diff)
                fail_lines.append(
                    f"Difficulty control: spec_difficulty={float(spec_diff):.2f}, "
                    f"sampled_avg_difficulty={float(sampled_diff):.2f}, "
                    f"spec_minus_sampled={gap:+.2f}."
                )

        if failures:
            avg_steps = sum(e.get("steps", 0) for e in failures) / len(failures)
            avg_path = sum(float(e.get("path_length_cm", 0) or 0) for e in failures) / len(failures)
            fail_lines.append(
                f"Failed episodes averaged {avg_steps:.0f} steps and {avg_path:.0f}cm walked."
            )

            # Episode-level examples, capped to keep prompt compact.
            for e in failures[:5]:
                fail_lines.append(
                    f"- {e.get('episode_id', '?')}: diagnosis={e.get('failure_diagnosis', 'unknown')}, "
                    f"sample={e.get('sampling_mode', 'unknown')}, "
                    f"ended={e.get('ended_reason', 'unknown')}, "
                    f"steps={e.get('steps', 0)}, "
                    f"PLR={float(e.get('PLR', 0) or 0):.2f}, "
                    f"path_walked={float(e.get('path_length_cm', 0) or 0):.0f}cm."
                )

        fail_summary = "\n".join(fail_lines)

        return {
            "strategies": "\n".join(f"  {i+1}. {s}" for i, s in enumerate(strategies)) if strategies else "(none)",
            "l3_skills": l3_section or "(none)",
            "performance_history": "\n".join(perf_lines) if perf_lines else "(no data)",
            "rolling_summary": rolling_summary,
            "rolling_sr": rolling_sr,
            "ema_sr": ema_sr,
            "out_of_band_streak": out_of_band_streak,
            "current_scene_streak": current_scene_streak,
            "failure_summary": fail_summary,
        }

    def get_recent_episodes(self, n: int = 8) -> List[Dict[str, Any]]:
        return self._all_episode_results[-n:]
