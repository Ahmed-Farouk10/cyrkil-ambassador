"""Typed, versioned STT events. Bump SCHEMA_VERSION on any breaking field change."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, TypeAdapter

SCHEMA_VERSION = 1


class _Event(BaseModel):
    schema_version: Literal[1] = SCHEMA_VERSION
    stream_id: str
    speaker_id: str  # per-participant track id for now (ADR 0002)
    engine: str
    seq: int  # segment number within the stream
    start_s: float  # audio time
    end_s: float


class SegmentPartial(_Event):
    type: Literal["segment_partial"] = "segment_partial"
    stable_text: str  # LocalAgreement-2 prefix: agreed by two consecutive hypotheses
    unstable_text: str


class SegmentCommitted(_Event):
    type: Literal["segment_committed"] = "segment_committed"
    text: str
    language: str | None
    language_prob: float | None
    confidence: float | None  # mean exp(avg_logprob) for Whisper
    asr_ms: float  # engine compute time for the final hypothesis
    latency_ms: float | None  # end of speech -> committed transcript (wall clock)
    forced_cut: bool = False


SttEvent = Annotated[SegmentPartial | SegmentCommitted, Field(discriminator="type")]
parse_event = TypeAdapter(SttEvent).validate_json
