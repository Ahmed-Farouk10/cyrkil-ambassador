"""Typed, versioned STT events. Bump SCHEMA_VERSION on any breaking field change
(adding an optional field or a new event type is not breaking)."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, TypeAdapter

SCHEMA_VERSION = 1


class _Event(BaseModel):
    schema_version: Literal[1] = SCHEMA_VERSION
    stream_id: str
    speaker_id: str  # per-participant track id for now (ADR 0002)
    engine: str


class _SegmentEvent(_Event):
    seq: int  # segment number within the stream
    start_s: float  # audio time
    end_s: float


class SegmentPartial(_SegmentEvent):
    type: Literal["segment_partial"] = "segment_partial"
    stable_text: str  # LocalAgreement-2 prefix: agreed by two consecutive hypotheses
    unstable_text: str


class SegmentCommitted(_SegmentEvent):
    type: Literal["segment_committed"] = "segment_committed"
    text: str  # empty when every part was dropped by the hallucination guards
    language: str | None
    language_prob: float | None
    confidence: float | None  # mean exp(avg_logprob) of kept Whisper segments
    asr_ms: float  # model time for the final hypothesis
    endpointing_ms: float | None  # last speech audio arrived -> segment closed (VAD silence)
    compute_ms: float | None  # segment closed -> committed (queueing + asr)
    latency_ms: float | None  # endpointing_ms + compute_ms
    forced_cut: bool = False
    dropped: list[str] = []  # hallucination-guard reasons for removed parts


class StreamLagging(_Event):
    """Emitted when the backlog crosses the high-water mark (lagging=True) and when it has
    drained below half of it again (lagging=False). Partials pause while lagging."""

    type: Literal["stream_lagging"] = "stream_lagging"
    lagging: bool
    backlog_s: float
    high_water_s: float


SttEvent = Annotated[SegmentPartial | SegmentCommitted | StreamLagging, Field(discriminator="type")]
parse_event = TypeAdapter(SttEvent).validate_json
