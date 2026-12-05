"""CLI: stream a file or a microphone to the STT service and print events.

export STT_TOKEN=$(STT_AUTH_SECRET=... python -m stt.auth issue --client alice)
uv run python -m stt.client --file talk.wav --speaker-id alice
uv run python -m stt.client --device 1
uv run python -m stt.client --list-devices
"""

import argparse
import asyncio
import json
import os
from urllib.parse import urlencode

import numpy as np
import websockets

from capture.audio import load_file, microphone, paced


async def run(url: str, token: str, source, show_partials: bool) -> None:
    headers = {"Authorization": f"Bearer {token}"}
    async with websockets.connect(url, max_size=None, additional_headers=headers) as ws:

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
    p.add_argument("--token", default=os.environ.get("STT_TOKEN"), help="default: $STT_TOKEN")
    p.add_argument("--speaker-id")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--file")
    src.add_argument("--device", help="sounddevice index or name")
    src.add_argument("--list-devices", action="store_true")
    p.add_argument("--partials", action="store_true", help="also print LocalAgreement partials")
    a = p.parse_args()

    if not a.list_devices and not a.token:
        p.error("a token is required: --token or $STT_TOKEN (see python -m stt.auth)")
    if a.list_devices:
        import sounddevice as sd

        print(sd.query_devices())
        return
    if a.file:
        source = paced(load_file(a.file))
    else:
        source = microphone(int(a.device) if a.device.isdigit() else a.device)
    url = a.url + ("?" + urlencode({"speaker_id": a.speaker_id}) if a.speaker_id else "")
    asyncio.run(run(url, a.token, source, a.partials))


if __name__ == "__main__":
    main()
