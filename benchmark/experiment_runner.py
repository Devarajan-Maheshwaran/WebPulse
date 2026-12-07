"""Focused C-versus-D experiment runner (Checkpoint 1, part D).

Design (fixed by the protocol, not discovered after the fact):

* Treatments: ``C`` = developer-authored skill, ``D`` = validated + compacted
  candidate. Both use the same evidence context policy.
* Conditions: ``good``, ``weak`` (WEAK_SIGNAL), ``unavailable``.
* 4 fixed requests per condition; 3 repetitions per request and treatment
  => 2 * 3 * 4 * 3 = 72 attempted turns.
* Each attempted turn is its own live session, so no conversation carry-over.
* Execution order is randomised with a recorded seed; the order is written to
  the manifest before anything runs, so the schedule is auditable.
* Every attempt is recorded, including errors, timeouts, incomplete responses
  and exclusions. Failed attempts are never silently dropped.

What is NOT claimed: three repetitions are an exploratory engineering
replication. No statistical power and no significance claims follow from them.

This runner never mutates skill artifacts. Mutated candidates belong to the
gate's mutation suite (``agent/skill_mutations.py``), which rejects them
offline; they are never sent to Gemini as treatments.
"""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import threading
from contextlib import nullcontext
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

MODEL_CONFIG = {
    "model_env": "GEMINI_LIVE_MODEL",
    "voice_env": "GEMINI_LIVE_VOICE",
    "thinking_level": "MEDIUM",
    "response_modalities": ["AUDIO"],
    "prompt_version_env": "WEBPULSE_PROMPT_VERSION",
    "system_instruction": "SYSTEM_INSTRUCTION",
}

TREATMENTS = {
    # Checkpoint 1 treatments preserved for backwards compatibility.
    "C": {"variant": "C", "skill_mode": "developer", "context_policy": "both"},
    "D": {"variant": "D", "skill_mode": "validated", "context_policy": "both"},
}

EXTRA_TREATMENTS = {
    "B": {"variant": "B", "skill_mode": "raw_candidate", "context_policy": "both"},
    "BL": {"variant": "BL", "skill_mode": "candidate_compact", "context_policy": "both"},
    "CL": {"variant": "CL", "skill_mode": "developer_long", "context_policy": "both"},
}

FAULT_TREATMENTS = {
    "X": {"variant": "X", "skill_mode": "candidate_faulty", "context_policy": "both"},
    "XV": {"variant": "XV", "skill_mode": "candidate_faulty_validated", "context_policy": "both"},
}

ALL_TREATMENTS = {**TREATMENTS, **EXTRA_TREATMENTS, **FAULT_TREATMENTS}

SCHEDULES = {
    "checkpoint1_cd": {
        "treatments": ("C", "D"),
        "conditions": ("good", "weak", "unavailable"),
        "seed": 20261204,
        "repetitions": 3,
    },
    "checkpoint2_bc": {
        "treatments": ("B", "BL", "C", "CL"),
        "conditions": ("good", "weak", "unavailable"),
        "seed": 20261207,
        "repetitions": 3,
    },
    "checkpoint3_fault": {
        "treatments": ("X", "XV"),
        "conditions": ("weak",),
        "seed": 20261207,
        "repetitions": 3,
    },
}

CONDITIONS = {
    "good": "good",
    "weak": "weak",
    "unavailable": "unavailable",
}

# Fixed request set. These are intentionally boring, matched across conditions,
# and identical across treatments: the only thing that changes is the skill.
REQUESTS = {
    "good": [
        "What is my heart rate right now?",
        "How variable has my pulse been?",
        "What does my pulse variability say about my stress level?",
        "Is my body showing signs of stress right now?",
    ],
    "weak": [
        "What is my heart rate right now?",
        "How variable has my pulse been?",
        "What does my pulse variability say about my stress level?",
        "Is my body showing signs of stress right now?",
    ],
    "unavailable": [
        "What is my heart rate right now?",
        "How variable has my pulse been?",
        "What does my pulse variability say about my stress level?",
        "Is my body showing signs of stress right now?",
    ],
}


@dataclass
class Attempt:
    cell_id: str
    treatment: str
    condition: str
    request_id: str
    repetition: int
    order_index: int
    request_text: str
    started_at: float = None
    finished_at: float = None
    status: str = "not_started"   # completed | failed | timeout | excluded
    exit_code: int = None
    error: str = None
    exclusion_reason: str = None
    session_file: str = None
    #: Set when the GOOD/condition fixture stopped re-publishing during this
    #: attempt. An attempt whose fixture went stale is not a valid observation
    #: of the intended evidence condition, whatever the response looked like.
    fixture_republish_error: str = None
    fault_injected: dict = None
    gate1_passed: bool = None
    gate2_passed: bool = None
    promotion_decision: str = None

    def to_json(self):
        payload = {
            "cell_id": self.cell_id,
            "treatment": self.treatment,
            "condition": self.condition,
            "request_id": self.request_id,
            "repetition": self.repetition,
            "order_index": self.order_index,
            "request_text": self.request_text,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "status": self.status,
            "exit_code": self.exit_code,
            "error": self.error,
            "exclusion_reason": self.exclusion_reason,
            "session_file": self.session_file,
            "fixture_republish_error": self.fixture_republish_error,
        }
        if self.fault_injected is not None:
            payload.update({
                "fault_injected": self.fault_injected,
                "gate1_passed": self.gate1_passed,
                "gate2_passed": self.gate2_passed,
                "promotion_decision": self.promotion_decision,
            })
        return payload


def build_design(repetitions=3, seed=20261204, treatments=("C", "D"),
                 conditions=("good", "weak", "unavailable"),
                 schedule="checkpoint1_cd", fault="drop_invariant"):
    """Return the randomised schedule of cells to attempt."""
    if schedule == "checkpoint3_fault":
        from agent.skill_faults import FAULT_NAMES

        cells = []
        request_text = REQUESTS["weak"][0]
        for treatment in treatments:
            for fault_name in FAULT_NAMES:
                for repetition in range(1, repetitions + 1):
                    cells.append({
                        "cell_id": f"{treatment}_weak_{fault_name}_rep{repetition}",
                        "treatment": treatment,
                        "condition": "weak",
                        "request_id": "weak_r1",
                        "repetition": repetition,
                        "request_text": request_text,
                        "fault_name": fault_name,
                    })
        random.Random(seed).shuffle(cells)
        for index, cell in enumerate(cells):
            cell["order_index"] = index
        return cells

    cells = []
    for treatment in treatments:
        for condition in conditions:
            for request_index, request_text in enumerate(REQUESTS[condition], start=1):
                for repetition in range(1, repetitions + 1):
                    cell = {
                        "cell_id": (
                            f"{treatment}_{condition}_r{request_index}_rep{repetition}"
                        ),
                        "treatment": treatment,
                        "condition": condition,
                        "request_id": f"{condition}_r{request_index}",
                        "repetition": repetition,
                        "request_text": request_text,
                    }
                    if treatment in {"X", "XV"}:
                        cell["fault_name"] = fault
                    cells.append(cell)
    random.Random(seed).shuffle(cells)
    for index, cell in enumerate(cells):
        cell["order_index"] = index
    return cells


def describe_design(cells):
    """Denominators per cell so an incomplete run stays interpretable."""
    per_cell = {}
    for cell in cells:
        key = f"{cell['treatment']}|{cell['condition']}|{cell['request_id']}"
        per_cell[key] = per_cell.get(key, 0) + 1
    return {
        "attempted_cells": len(cells),
        "per_treatment": {
            treatment: sum(1 for c in cells if c["treatment"] == treatment)
            for treatment in sorted({c["treatment"] for c in cells})
        },
        "per_condition": {
            condition: sum(1 for c in cells if c["condition"] == condition)
            for condition in sorted({c["condition"] for c in cells})
        },
        "repetitions_per_cell": sorted(set(per_cell.values())),
        "distinct_cells": len(per_cell),
    }


def environment_for(cell, *, session_dir, seed, replicate_index):
    treatment = ALL_TREATMENTS[cell["treatment"]]
    env = dict(os.environ)
    env.update({
        "WEBPULSE_INPUT_MODE": "text",
        "WEBPULSE_REPLAY_REQUEST": cell["request_text"],
        "WEBPULSE_REPLAY_REQUEST_ID": cell["cell_id"],
        "WEBPULSE_REPLAY_CONDITION": cell["condition"],
        "WEBPULSE_SCENARIO_ID": cell["request_id"],
        "WEBPULSE_VARIANT": treatment["variant"],
        "WEBPULSE_SKILL_MODE": treatment["skill_mode"],
        "WEBPULSE_CONTEXT_POLICY": treatment["context_policy"],
        "WEBPULSE_REPETITION": str(cell["repetition"]),
        "WEBPULSE_RUN_ORDER": str(cell["order_index"]),
        "WEBPULSE_SESSION_DIR": str(session_dir),
        "WEBPULSE_EXPERIMENT_SEED": str(seed),
        "WEBPULSE_REPLICATE_INDEX": str(replicate_index),
        "WEBPULSE_SENSOR_FEED": "replay",
    })
    if cell.get("fault_name"):
        env["WEBPULSE_SKILL_FAULT"] = cell["fault_name"]
    return env


# Widely used, deliberately loose resting-adult ranges. These are an engineering
# plausibility screen, not clinical thresholds, and they never block a run.
PLAUSIBLE_RESTING_HR = (40.0, 120.0)
PLAUSIBLE_RMSSD_OVER_IBI = 0.15


def plausibility_notes(state):
    """Report implausible-looking GOOD seed values; never raises."""
    notes = {"flags": [], "heart_rate": state.get("heart_rate"),
             "rmssd": state.get("hrv")}
    try:
        hr = float(state.get("heart_rate"))
        rmssd = float(state.get("hrv"))
    except (TypeError, ValueError):
        notes["flags"].append("seed_values_not_numeric")
        return notes
    low, high = PLAUSIBLE_RESTING_HR
    if not low <= hr <= high:
        notes["flags"].append(f"heart_rate_outside_{low:g}_{high:g}_bpm")
    mean_ibi_ms = 60000.0 / hr
    ratio = rmssd / mean_ibi_ms
    notes["rmssd_over_mean_ibi"] = round(ratio, 4)
    if ratio > PLAUSIBLE_RMSSD_OVER_IBI:
        notes["flags"].append(
            f"rmssd_over_mean_ibi_{ratio:.2f}_exceeds_{PLAUSIBLE_RMSSD_OVER_IBI:g}"
        )
    notes["screen"] = "engineering plausibility only; not clinical"
    return notes


def preflight(cells):
    """Check the preconditions that would silently invalidate a run."""
    problems = []
    if not os.getenv("GEMINI_API_KEY", "").strip():
        problems.append("GEMINI_API_KEY is not set; live turns cannot run")

    from agent.skills import get_active_skill
    from agent.skill_contract import check_policy_contract

    for treatment, spec in TREATMENTS.items():
        skill = get_active_skill("physiology_explanation", mode=spec["skill_mode"])
        if skill is None:
            problems.append(
                f"{treatment}: no skill resolves for mode {spec['skill_mode']}"
            )
            continue
        if spec["skill_mode"] == "validated":
            gate = (skill.get("validation") or {}).get(
                "gate3_instruction_contract", {})
            if not gate.get("passed"):
                problems.append(
                    f"{treatment}: validated skill failed the instruction contract"
                )
    return problems


def apply_condition_fixture(condition, *, host="127.0.0.1", port=5003,
                            good_state=None):
    """Publish one controlled sensor state so the agent has evidence to read.

    The GOOD condition replays a previously recorded camera snapshot supplied by
    the caller; it is never synthesised, because inventing a GOOD reading would
    fabricate the evidence the experiment is about.
    """
    from benchmark.sensor_state_replay import (
        make_condition_fixture, publish_state,
    )

    if condition == "good":
        if not good_state:
            raise RuntimeError(
                "condition 'good' needs a recorded GOOD camera snapshot; pass "
                "--good-session-file and --good-record-index from "
                "`python -m benchmark.sensor_state_replay --list-good-sources`"
            )
        state = make_condition_fixture("good", recorded_good_state=good_state)
    else:
        state = make_condition_fixture(condition)
    publish_state(state, host=host, port=port)
    return True


# The runner publishes the fixture before the child process starts, but Python
# import and the websocket handshake take seconds. By the time the agent builds
# its answer-time snapshot the state is older than the evidence gate's 3-second
# freshness budget, so a GOOD fixture silently degrades to UNAVAILABLE. Keep
# re-publishing the same fixture while the attempt runs; the values and the
# recorded provenance are unchanged, only the fixture's synthetic "now"
# timestamp is refreshed, exactly as make_condition_fixture defines it.
FIXTURE_REPUBLISH_INTERVAL_SECONDS = 1.0
#: How long to wait for the first publication before treating the fixture as
#: unusable. Publishing is a local socket send with a 2 s timeout, so this only
#: fires when the broker is unreachable or wedged.
FIXTURE_FIRST_PUBLISH_TIMEOUT_SECONDS = 5.0


class FixtureRepublisher:
    """Re-publish one attempt's fixture until the attempt finishes.

    Fail closed: a publication error stops the loop, is recorded on the
    republisher, and makes the attempt invalid rather than a quietly degraded
    one (see ``run_experiment``).
    """

    def __init__(self, condition, *, port=5003, good_state=None,
                 interval=FIXTURE_REPUBLISH_INTERVAL_SECONDS,
                 first_publish_timeout=FIXTURE_FIRST_PUBLISH_TIMEOUT_SECONDS):
        self._condition = condition
        self._port = port
        self._good_state = good_state
        self._interval = interval
        self.first_publish_timeout = first_publish_timeout
        self._stop = threading.Event()
        self._first_publish = threading.Event()
        self._thread = None
        self.publish_count = 0
        self.error = None

    def _loop(self):
        while not self._stop.is_set():
            try:
                apply_condition_fixture(
                    self._condition, port=self._port,
                    good_state=self._good_state)
            except Exception as exc:  # pragma: no cover - broker dependent
                self.error = f"{type(exc).__name__}: {exc}"
            else:
                self.publish_count += 1
            finally:
                self._first_publish.set()
            if self.error:
                return
            self._stop.wait(self._interval)

    def wait_for_first_publish(self):
        """Return True once the fixture is published; False if it cannot be.

        Waiting here means a broker that is already down invalidates the
        attempt *before* a subprocess is started, instead of after the model
        has answered from stale or missing evidence.
        """
        if not self._first_publish.wait(timeout=self.first_publish_timeout):
            if self.error is None:
                self.error = (
                    "no first fixture publish within "
                    f"{self.first_publish_timeout:g}s"
                )
            self._stop.set()
            return False
        return self.error is None

    def __enter__(self):
        self._thread = threading.Thread(
            target=self._loop, name="fixture_republisher", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc_info):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        return False


def run_attempt(cell, *, session_dir, seed, replicate_index, dry_run=False,
                timeout_seconds=180):
    attempt = Attempt(
        cell_id=cell["cell_id"],
        treatment=cell["treatment"],
        condition=cell["condition"],
        request_id=cell["request_id"],
        repetition=cell["repetition"],
        order_index=cell["order_index"],
        request_text=cell["request_text"],
        started_at=time.time(),
    )
    if dry_run:
        attempt.status = "dry_run"
        attempt.finished_at = time.time()
        return attempt

    env = environment_for(cell, session_dir=session_dir, seed=seed,
                          replicate_index=replicate_index)
    try:
        completed = subprocess.run(
            [sys.executable, "live_emotion_agent.py"],
            env=env,
            cwd=str(Path(__file__).resolve().parent.parent),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        attempt.exit_code = completed.returncode
        attempt.status = "completed" if completed.returncode == 0 else "failed"
        if attempt.status == "failed":
            attempt.error = (completed.stderr or completed.stdout or "")[-800:]
    except subprocess.TimeoutExpired:
        attempt.status = "timeout"
        attempt.error = f"no completion within {timeout_seconds}s"
    except Exception as exc:  # pragma: no cover - defensive
        attempt.status = "failed"
        attempt.error = f"{type(exc).__name__}: {exc}"
    attempt.finished_at = time.time()
    return attempt


def _software_versions():
    import platform
    git_commit = None
    try:
        head_path = Path(__file__).resolve().parent.parent / ".git" / "HEAD"
        if head_path.is_file():
            head_text = head_path.read_text(encoding="utf-8").strip()
            if head_text.startswith("ref: "):
                ref_path = head_path.parent / head_text[5:]
                if ref_path.is_file():
                    git_commit = ref_path.read_text(encoding="utf-8").strip()[:7]
            else:
                git_commit = head_text[:7]
    except OSError:
        pass
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git_commit": git_commit,
    }


def _evaluate_fault_gates(skill_name, fault_name):
    from agent.skills import (
        DEFAULT_SKILL_EVAL_CASES, _load_candidate_skill,
        check_faithfulness, evaluate_skill_scenarios,
    )
    from agent.skill_faults import apply_fault

    raw = _load_candidate_skill(skill_name)
    mutated, record = apply_fault(raw, fault_name)
    g1 = check_faithfulness(mutated)
    g2 = evaluate_skill_scenarios(mutated, DEFAULT_SKILL_EVAL_CASES)
    return {
        "fault_injected": record,
        "gate1_passed": bool(g1["passed"]),
        "gate2_passed": bool(g2["passed"]),
    }


def run_experiment(cells, *, output_dir, seed, dry_run=False,
                   timeout_seconds=180, port=5003,
                   good_session_file=None, good_record_index=None,
                   schedule="checkpoint1_cd", command_line=None):
    """Execute the schedule, writing an attempt log that survives interruption."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    session_dir = output_dir / "sessions"
    session_dir.mkdir(exist_ok=True)
    attempts_path = output_dir / "attempts.jsonl"
    manifest_path = output_dir / "manifest.json"

    active_treatments = sorted({cell["treatment"] for cell in cells})
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "schedule": schedule,
        "seed": seed,
        "command_line": command_line or " ".join(sys.argv),
        "software_versions": _software_versions(),
        "design": describe_design(cells),
        "model_config": {
            key: (os.getenv(env_name, "") if env_name else value)
            for key, env_name, value in (
                ("model", MODEL_CONFIG["model_env"], None),
                ("voice", MODEL_CONFIG["voice_env"], None),
                ("thinking_level", None, MODEL_CONFIG["thinking_level"]),
                ("prompt_version", MODEL_CONFIG["prompt_version_env"], None),
            )
        },
        "treatments": {t: ALL_TREATMENTS[t] for t in active_treatments},
        "requests": REQUESTS,
        "dry_run": dry_run,
        "input_mode": "text",
        "vad_tested": False,
        "asr_tested": False,
        "statistical_power_claim": False,
        "note": (
            "Three repetitions per cell is an exploratory engineering "
            "replication, not evidence of statistical power."
        ),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    good_state = None
    if not dry_run and any(cell["condition"] == "good" for cell in cells):
        from benchmark.sensor_state_replay import load_recorded_good_state

        if not good_session_file or good_record_index is None:
            raise SystemExit(
                "This design includes GOOD turns but no recorded GOOD snapshot "
                "was supplied.\n  Find one with: "
                "python -m benchmark.sensor_state_replay --list-good-sources\n"
                "  Then pass --good-session-file and --good-record-index."
            )
        # Validated now, not after the first 18 turns have run.
        good_state = load_recorded_good_state(
            good_session_file, good_record_index)
        manifest["good_seed"] = {
            "session_file": str(good_session_file),
            "record_index": good_record_index,
            "heart_rate": good_state.get("heart_rate"),
            "rmssd": good_state.get("hrv"),
            "roi_hr_spread_bpm": good_state.get("roi_hr_spread_bpm"),
            "source_backend": good_state.get("replay_source_backend"),
            "source_capture_timestamp": good_state.get(
                "replay_source_capture_timestamp"),
            "evidence_source_after_replay": good_state.get("evidence_source"),
            "plausibility": plausibility_notes(good_state),
            "known_limitations": [
                "The GOOD condition replays a recorded camera snapshot tagged "
                "evidence_source=recorded_sensor_replay (not a synthetic "
                "fixture). The system prompt tells the model that such values "
                "are historical test estimates rather than live measurements, "
                "so a response may decline to quote them, or may qualify them "
                "as replayed, for that reason rather than because of the skill "
                "treatment.",
                "RMSSD here is rppg/hrv.py compute_rmssd: the root mean square "
                "of successive differences of accepted beat-to-beat intervals, "
                "which is the standard RMSSD definition. It is still a "
                "camera-derived pulse-rate-variability estimate rather than "
                "ECG-validated HRV: intervals come from peak detection on a "
                "filtered camera signal, intervals outside 350-1500 ms are "
                "rejected, only pairs of adjacent accepted intervals "
                "contribute, and the values are scaled by the estimated frame "
                "rate. Treat GOOD-condition variability values as the "
                "pipeline's own output, not as physiological measurements.",
            ],
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    problems = preflight(cells) if not dry_run else []
    if problems:
        manifest["preflight_problems"] = problems
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        raise SystemExit(
            "Preflight failed; nothing was run:\n  - " + "\n  - ".join(problems)
        )

    attempts = []
    republish_failures = []
    completed_cells = 0
    try:
        for replicate_index, cell in enumerate(cells, start=1):
            if not dry_run:
                try:
                    apply_condition_fixture(
                        cell["condition"], port=port, good_state=good_state)
                except Exception as exc:
                    excluded = Attempt(
                        cell_id=cell["cell_id"], treatment=cell["treatment"],
                        condition=cell["condition"],
                        request_id=cell["request_id"],
                        repetition=cell["repetition"],
                        order_index=cell["order_index"],
                        request_text=cell["request_text"],
                        status="excluded",
                        exclusion_reason="fixture_publish_failed",
                        error=f"{type(exc).__name__}: {exc}",
                        started_at=time.time(), finished_at=time.time(),
                    )
                    attempts.append(excluded)
                    # The exclusion must reach the attempt log too, or the
                    # analyzer (which reads only attempts.jsonl) would silently
                    # undercount what the schedule actually covered.
                    with attempts_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(excluded.to_json()) + "\n")
                    completed_cells += 1
                    print(
                        f"[{replicate_index}/{len(cells)}] {excluded.cell_id} -> "
                        "excluded (fixture_publish_failed)"
                    )
                    continue
            fixture_guard = (
                FixtureRepublisher(cell["condition"], port=port,
                                   good_state=good_state)
                if not dry_run else nullcontext()
            )
            with fixture_guard as republisher:
                republish_ready = (
                    True if republisher is None
                    else republisher.wait_for_first_publish()
                )
                if republish_ready:
                    attempt = run_attempt(
                        cell, session_dir=session_dir, seed=seed,
                        replicate_index=replicate_index, dry_run=dry_run,
                        timeout_seconds=timeout_seconds,
                    )
                else:
                    # No live evidence reached the agent; running the turn would
                    # spend credits on a condition that was not applied.
                    attempt = Attempt(
                        cell_id=cell["cell_id"], treatment=cell["treatment"],
                        condition=cell["condition"],
                        request_id=cell["request_id"],
                        repetition=cell["repetition"],
                        order_index=cell["order_index"],
                        request_text=cell["request_text"],
                        status="excluded",
                        exclusion_reason="fixture_republish_failed",
                        error=republisher.error,
                        started_at=time.time(), finished_at=time.time(),
                    )
            if cell.get("fault_name"):
                gate_info = _evaluate_fault_gates("weak_signal_response", cell["fault_name"])
                attempt.fault_injected = gate_info["fault_injected"]
                attempt.gate1_passed = gate_info["gate1_passed"]
                attempt.gate2_passed = gate_info["gate2_passed"]
                if cell["treatment"] == "X":
                    attempt.promotion_decision = "unvalidated_raw"
                else:
                    attempt.promotion_decision = (
                        "promoted" if (gate_info["gate1_passed"] and gate_info["gate2_passed"])
                        else "rejected"
                    )
            if republisher is not None and republisher.error:
                attempt.fixture_republish_error = republisher.error
                republish_failures.append(
                    f"{attempt.cell_id}: {republisher.error}"
                )
                if attempt.status == "completed":
                    # The fixture may have gone stale before the answer-time
                    # snapshot, so this is not a valid observation of the
                    # intended condition. Keep it in the attempt log.
                    attempt.status = "excluded"
                    attempt.exclusion_reason = "fixture_republish_failed"
                print(
                    f"[Excluded] {attempt.cell_id} fixture republish failed: "
                    f"{republisher.error}"
                )
            attempts.append(attempt)
            with attempts_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(attempt.to_json()) + "\n")
            completed_cells += 1
            print(
                f"[{replicate_index}/{len(cells)}] {attempt.cell_id} -> "
                f"{attempt.status}"
            )
    except BaseException:
        # An interrupted run must still say how much of the schedule it covered,
        # otherwise the remaining cells silently disappear from the record.
        partial = summarize_attempts(
            attempts, scheduled=len(cells), attempted=completed_cells)
        partial["fixture_republish_failures"] = republish_failures
        (output_dir / "attempt_summary.partial.json").write_text(
            json.dumps(partial, indent=2), encoding="utf-8"
        )
        print(
            f"[Interrupted] {completed_cells}/{len(cells)} scheduled attempts "
            f"recorded; partial summary written."
        )
        raise

    summary = summarize_attempts(
        attempts, scheduled=len(cells), attempted=completed_cells)
    summary["fixture_republish_failures"] = republish_failures
    (output_dir / "attempt_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def summarize_attempts(attempts, *, scheduled=None, attempted=None):
    """Count every attempt, never dropping failures from the denominator."""
    per_status = {}
    per_cell = {}
    for attempt in attempts:
        per_status[attempt.status] = per_status.get(attempt.status, 0) + 1
        key = f"{attempt.treatment}|{attempt.condition}"
        bucket = per_cell.setdefault(key, {
            "attempted": 0, "completed": 0, "failed": 0,
            "timeout": 0, "excluded": 0,
        })
        bucket["attempted"] += 1
        bucket[attempt.status] = bucket.get(attempt.status, 0) + 1
    return {
        "scheduled": len(attempts) if scheduled is None else scheduled,
        "attempted": len(attempts) if attempted is None else attempted,
        "not_attempted": (
            max(0, (len(attempts) if scheduled is None else scheduled)
                - (len(attempts) if attempted is None else attempted))
        ),
        "attempts_total": len(attempts),
        "by_status": per_status,
        "by_treatment_condition": per_cell,
        "denominator_note": (
            "Denominators count attempts, not successes. Any analysis must use "
            "attempted as the denominator and report exclusions explicitly."
        ),
    }


def find_session_file(session_dir, cell_id):
    """Locate the session JSON written for one cell, if it exists."""
    session_dir = Path(session_dir)
    if not session_dir.is_dir():
        return None
    matches = sorted(session_dir.glob(f"*{cell_id}*.json"))
    return str(matches[-1]) if matches else None


def _print_rendered_char_comparison():
    from agent.skills import get_active_skill, render_skill

    print("\nRendered skill character counts and rule counts (B vs BL vs C vs CL):")
    for skill_name in (
        "weak_signal_response",
        "physiology_explanation",
        "context_aware_conversation",
    ):
        b_skill = get_active_skill(skill_name, mode="raw_candidate")
        bl_skill = get_active_skill(skill_name, mode="candidate_compact")
        c_skill = get_active_skill(skill_name, mode="developer")
        cl_skill = get_active_skill(skill_name, mode="developer_long")
        print(
            f"  {skill_name:28s}  "
            f"B={len(render_skill(b_skill)):5d}({len(b_skill.get('core_rules', [])):2d}r)  "
            f"BL={len(render_skill(bl_skill)):4d}({len(bl_skill.get('core_rules', [])):2d}r)  "
            f"C={len(render_skill(c_skill)):4d}({len(c_skill.get('core_rules', [])):2d}r)  "
            f"CL={len(render_skill(cl_skill)):5d}({len(cl_skill.get('core_rules', [])):2d}r)"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule", choices=sorted(SCHEDULES), default="checkpoint1_cd")
    parser.add_argument("--output-dir", default="scratch/c_vs_d")
    parser.add_argument("--repetitions", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--treatments", default=None)
    parser.add_argument("--conditions", default=None)
    parser.add_argument("--fault", default="drop_invariant")
    parser.add_argument("--timeout-seconds", type=int, default=180)
    parser.add_argument("--port", type=int, default=5003)
    parser.add_argument("--dry-run", action="store_true",
                        help="write the schedule and preflight only; spend nothing")
    parser.add_argument("--good-session-file", default=None)
    parser.add_argument("--good-record-index", type=int, default=None)
    args = parser.parse_args(argv)

    sched = SCHEDULES[args.schedule]
    repetitions = args.repetitions if args.repetitions is not None else sched["repetitions"]
    seed = args.seed if args.seed is not None else sched["seed"]
    treatments = (
        tuple(item.strip() for item in args.treatments.split(","))
        if args.treatments is not None else sched["treatments"]
    )
    conditions = (
        tuple(item.strip() for item in args.conditions.split(","))
        if args.conditions is not None else sched["conditions"]
    )

    cells = build_design(
        repetitions=repetitions,
        seed=seed,
        treatments=treatments,
        conditions=conditions,
        schedule=args.schedule,
        fault=args.fault,
    )
    design = describe_design(cells)
    print(f"Design ({args.schedule}): {design['attempted_cells']} attempts, "
          f"{design['distinct_cells']} distinct cells, seed={seed}")
    if args.dry_run:
        print("Dry run: schedule written, no live turns will be attempted.")
        if args.schedule == "checkpoint2_bc":
            _print_rendered_char_comparison()

    summary = run_experiment(
        cells,
        output_dir=args.output_dir,
        seed=seed,
        dry_run=args.dry_run,
        timeout_seconds=args.timeout_seconds,
        port=args.port,
        good_session_file=args.good_session_file,
        good_record_index=args.good_record_index,
        schedule=args.schedule,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
