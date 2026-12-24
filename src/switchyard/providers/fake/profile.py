"""The fake-model profile schema (design section 10.7).

A profile plants a skill per task in each fake model, which is the chance it
answers an item with a gold answer correctly, and sets how verbose, slow,
loaded and unreliable it is. Unset fields take the defaults below, so a
profile only states what differs.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Verbosity(_Strict):
    mean_tokens: float = 120.0
    sd_tokens: float = 40.0


class LatencyProfile(_Strict):
    ttft_ms_base: float = 40.0
    prefill_tps: float = 20_000.0
    tpot_ms: float = 8.0
    jitter_sigma: float = 0.2


class CapacityProfile(_Strict):
    max_num_seqs: int = 32
    decode_slowdown_per_seq: float = 0.03
    kv_tokens: int = 200_000


class FailureProfile(_Strict):
    error_rate: float = 0.0
    rate_limit_rate: float = 0.0
    timeout_rate: float = 0.0
    midstream_drop_rate: float = 0.0
    early_drop_rate: float = 0.0
    retry_after_s: float = 1.0
    hang_s: float = 3600.0
    slow_s: float = 2.0


class SleepProfile(_Strict):
    wake_ms: float = 1500.0


class JudgeProfile(_Strict):
    accuracy: float = 0.75
    first_position_bias: float = 0.0
    # The share of sessions that this model, asked whether their work is done, calls unfinished,
    # which is planted, because a fake cannot know.
    unfinished_rate: float = 0.1


class FakeModelProfile(_Strict):
    skills: dict[str, float] = Field(default_factory=lambda: {"default": 0.5})
    verbosity: Verbosity = Field(default_factory=Verbosity)
    json_error_rate: float = 0.0
    latency: LatencyProfile = Field(default_factory=LatencyProfile)
    capacity: CapacityProfile = Field(default_factory=CapacityProfile)
    failures: FailureProfile = Field(default_factory=FailureProfile)
    sleep: SleepProfile = Field(default_factory=SleepProfile)
    judge: JudgeProfile = Field(default_factory=JudgeProfile)
    logprob_signal: float = 1.2
    reasoning: bool = False
    # The day that the list of models gives for it, or None for a list that gives no day.
    created: date | None = None

    def skill(self, task: str) -> float:
        return self.skills.get(task, self.skills.get("default", 0.5))


class FakeProfile(_Strict):
    models: dict[str, FakeModelProfile]
    time_scale: float = 1.0
    seed: int = 1234


def load_profile(path: str | Path) -> FakeProfile:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    return FakeProfile.model_validate(cast(dict[str, Any], raw))
