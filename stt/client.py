"""CLI: stream a file or a microphone to the STT service and print events.

uv run python -m stt.client --file talk.wav --stream-id meetingA
uv run python -m stt.client --device 1 --stream-id meetingB
uv run python -m stt.client --list-devices
"""

import argparse
import asyncio
import json
from urllib.parse import urlencode

import numpy as np
import websockets

from capture.audio import load_file, microphone, paced


async def run(url: str, source, show_partials: bool) -> None:
    async with websockets.connect(url, max_size=None) as ws:

        async def send():
            async for chunk in source:
                await ws.send((np.clip(chunk, -1, 1) * 32767).astype(np.int16).tobytes())
            await ws.send("end")

        sender = asyncio.create_task(send())
        async for msg in ws:
            ev = json.loads(msg)
            if ev["type"] == "segment_committed":
                lat = f"{ev['latency_ms']:.0f}ms" if ev["latency_ms"] is not None else "-"
                conf = f"{ev['confidence']:.2f}" if ev["confidence"] is not None else "-"
                head = f"{ev['stream_id']} #{ev['seq']} {ev['start_s']:.1f}-{ev['end_s']:.1f}s"
                lang = f"{ev['language']}:{ev['language_prob']:.2f}"
                print(f"[{head} {lang} conf={conf} lat={lat}] {ev['text']}", flush=True)
            elif show_partials:
                print(f"  ~ {ev['stable_text']} | {ev['unstable_text']}", flush=True)
        await sender


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="ws://127.0.0.1:8010/ws/transcribe")
    p.add_argument("--stream-id", default="s1")
    p.add_argument("--speaker-id")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--file")
    src.add_argument("--device", help="sounddevice index or name")
    src.add_argument("--list-devices", action="store_true")
    p.add_argument("--partials", action="store_true", help="also print LocalAgreement partials")
    a = p.parse_args()

    if a.list_devices:
        import sounddevice as sd

        print(sd.query_devices())
        return
    if a.file:
        source = paced(load_file(a.file))
    else:
        source = microphone(int(a.device) if a.device.isdigit() else a.device)
    url = (
        a.url
        + "?"
        + urlencode({"stream_id": a.stream_id, "speaker_id": a.speaker_id or a.stream_id})
    )
    asyncio.run(run(url, source, a.partials))


if __name__ == "__main__":
    main()
