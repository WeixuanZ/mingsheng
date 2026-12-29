"""Companion WebSocket (RFC 6455) plus the browser display.

The iPhone can serve this same page on the local network. Any browser
on that Wi-Fi becomes a larger caption screen. Apple TV, iPad, and Mac
instead join through SharePlay and render the native SwiftUI canvas.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
from dataclasses import dataclass
import hashlib
import json
import mimetypes
from pathlib import Path
import struct
from typing import Any

from .protocol import CaptionTurn, SpeakerProfile, default_family_profiles, make_hello_event
from .stabilizer import LocalAgreementStabilizer

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

DEMO_SCRIPT: list[dict[str, Any]] = [
    {
        "turn_id": "turn-001",
        "speaker_id": "mom",
        "audio_channel": 1,
        "is_overlap": False,
        "overlap_speakers": [],
        "steps": [
            "爸，今天炖了您最爱喝的",
            "爸，今天炖了您最爱喝的排骨萝卜汤，",
            "爸，今天炖了您最爱喝的排骨萝卜汤，趁热先喝一小碗。",
        ],
    },
    {
        "turn_id": "turn-002",
        "speaker_id": "grandpa",
        "audio_channel": 2,
        "is_overlap": False,
        "overlap_speakers": [],
        "steps": [
            "好，味道挺鲜的。",
            "好，味道挺鲜的。小明周末还回来吃饭吗？",
        ],
    },
    {
        "turn_id": "turn-003",
        "speaker_id": "son",
        "audio_channel": 1,
        "is_overlap": False,
        "overlap_speakers": [],
        "steps": [
            "回来呀爷爷！我周六下午带点心过来，",
            "回来呀爷爷！我周六下午带点心过来，陪您下两盘棋。",
        ],
    },
    {
        "turn_id": "turn-004",
        "speaker_id": "daughter",
        "audio_channel": 1,
        "is_overlap": True,
        "overlap_speakers": ["小红", "妈妈"],
        "steps": [
            "记得少买太甜的——对，买低糖的那家老字号就行。",
        ],
    },
    {
        "turn_id": "turn-005",
        "speaker_id": "daughter",
        "audio_channel": 1,
        "is_overlap": False,
        "overlap_speakers": [],
        "steps": [
            "爷爷您先吃菜，我把空调",
            "爷爷您先吃菜，我把空调温度调高一点……",
        ],
        "keep_tentative": True,
    },
]


def encode_ws_text_frame(text: str) -> bytes:
    payload = text.encode("utf-8")
    length = len(payload)
    header = bytearray([0x81])  # FIN + text opcode
    if length < 126:
        header.append(length)
    elif length < 65536:
        header.append(126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(127)
        header.extend(struct.pack("!Q", length))
    return bytes(header) + payload


async def read_ws_frame(reader: asyncio.StreamReader) -> tuple[int, bytes] | None:
    try:
        head = await reader.readexactly(2)
    except asyncio.IncompleteReadError:
        return None
    opcode = head[0] & 0x0F
    masked = (head[1] & 0x80) != 0
    length = head[1] & 0x7F
    if length == 126:
        length = struct.unpack("!H", await reader.readexactly(2))[0]
    elif length == 127:
        length = struct.unpack("!Q", await reader.readexactly(8))[0]
    mask_key = await reader.readexactly(4) if masked else b""
    data = bytearray(await reader.readexactly(length))
    if masked:
        for i in range(length):
            data[i] ^= mask_key[i % 4]
    return opcode, bytes(data)


@dataclass
class CompanionHub:
    device_name: str = "MingSheng Companion Server"
    engine_name: str = "FluidAudio-ANE + Qwen3-ASR-1.7B (Demo Stream)"
    step_delay_s: float = 0.45

    def __post_init__(self) -> None:
        self.speakers: dict[str, SpeakerProfile] = {p.id: p for p in default_family_profiles()}
        self.turns: dict[str, CaptionTurn] = {}
        self.turn_order: list[str] = []
        self.clients: set[asyncio.StreamWriter] = set()
        self.paused: bool = False
        self.seq: int = 1

    async def broadcast(self, event: dict[str, Any]) -> None:
        frame = encode_ws_text_frame(json.dumps(event, ensure_ascii=False))
        dead: list[asyncio.StreamWriter] = []
        for writer in list(self.clients):
            try:
                writer.write(frame)
                await writer.drain()
            except Exception:
                dead.append(writer)
        for writer in dead:
            self.clients.discard(writer)

    async def handle_client_event(self, payload: dict[str, Any]) -> None:
        msg_type = payload.get("type")
        if msg_type == "reassign_speaker":
            turn_id = str(payload.get("turn_id", ""))
            new_spk_id = str(payload.get("new_speaker_id", ""))
            if turn_id in self.turns and new_spk_id in self.speakers:
                prof = self.speakers[new_spk_id]
                turn = self.turns[turn_id]
                turn.speaker_id = prof.id
                turn.speaker_name = prof.name
                turn.color_key = prof.color_key
                turn.is_overlap = False
                turn.overlap_speakers = []
                self.seq += 1
                turn.seq = self.seq
                await self.broadcast(turn.to_upsert_event())
        elif msg_type == "session_control":
            action = payload.get("action")
            if action == "pause":
                self.paused = True
            elif action == "resume":
                self.paused = False
            elif action == "clear":
                self.turns.clear()
                self.turn_order.clear()

    async def handle_ws_connection(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        raw_headers: bytes | None = None,
    ) -> None:
        if raw_headers is None:
            try:
                raw_headers = await reader.readuntil(b"\r\n\r\n")
            except Exception:
                writer.close()
                return

        key = ""
        for line in raw_headers.decode("utf-8", errors="ignore").split("\r\n"):
            if line.lower().startswith("sec-websocket-key:"):
                key = line.split(":", 1)[1].strip()
                break
        if not key:
            writer.close()
            return

        accept = base64.b64encode(hashlib.sha1((key + WS_GUID).encode("ascii")).digest()).decode("ascii")
        handshake = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
        )
        writer.write(handshake.encode("ascii"))
        await writer.drain()

        self.clients.add(writer)
        try:
            hello = make_hello_event(self.device_name, self.engine_name, list(self.speakers.values()))
            writer.write(encode_ws_text_frame(json.dumps(hello, ensure_ascii=False)))
            for tid in self.turn_order:
                writer.write(encode_ws_text_frame(json.dumps(self.turns[tid].to_upsert_event(), ensure_ascii=False)))
            await writer.drain()

            while True:
                frame = await read_ws_frame(reader)
                if frame is None:
                    break
                opcode, data = frame
                if opcode == 0x8:  # close
                    break
                if opcode == 0x1:  # text
                    try:
                        await self.handle_client_event(json.loads(data.decode("utf-8")))
                    except json.JSONDecodeError:
                        pass
        finally:
            self.clients.discard(writer)
            writer.close()

    async def run_demo_replay(self) -> None:
        for item in DEMO_SCRIPT:
            stabilizer = LocalAgreementStabilizer(agreement_window=2)
            prof = self.speakers[item["speaker_id"]]
            steps: list[str] = item["steps"]
            keep_tentative = bool(item.get("keep_tentative", False))
            for idx, hyp in enumerate(steps):
                while self.paused:
                    await asyncio.sleep(0.1)
                is_last = idx == len(steps) - 1
                if is_last and not keep_tentative:
                    upd = stabilizer.finalize(hyp)
                else:
                    upd = stabilizer.ingest(hyp)
                self.seq += 1
                turn = CaptionTurn(
                    turn_id=item["turn_id"],
                    seq=self.seq,
                    speaker_id=prof.id,
                    speaker_name=(
                        " · ".join(item["overlap_speakers"])
                        if item["is_overlap"]
                        else prof.name
                    ),
                    color_key="spk4" if item["is_overlap"] else prof.color_key,
                    committed_text=upd.committed,
                    tentative_text=upd.tentative,
                    is_final=is_last and not keep_tentative,
                    is_overlap=item["is_overlap"],
                    overlap_speakers=list(item["overlap_speakers"]),
                    audio_channel=item["audio_channel"],
                    latency_ms=1080 if is_last else 540,
                )
                if turn.turn_id not in self.turns:
                    self.turn_order.append(turn.turn_id)
                self.turns[turn.turn_id] = turn
                await self.broadcast(turn.to_upsert_event())
                await asyncio.sleep(self.step_delay_s)


_CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".png": "image/png",
    ".svg": "image/svg+xml",
    ".json": "application/json; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
}


def resolve_static_file(web_dir: Path, url_path: str) -> Path | None:
    path = url_path.split("?", 1)[0]
    if path in ("", "/"):
        path = "/index.html"
    rel = path.lstrip("/")
    root = web_dir.resolve()
    candidate = (root / rel).resolve()
    if candidate != root and root not in candidate.parents:
        return None
    if not candidate.is_file():
        return None
    return candidate


def static_response(web_dir: Path, raw_headers: bytes) -> bytes:
    text = raw_headers.decode("utf-8", errors="ignore")
    request_line = text.split("\r\n", 1)[0]
    parts = request_line.split(" ")
    url_path = parts[1] if len(parts) >= 2 else "/"
    file_path = resolve_static_file(web_dir, url_path)
    if file_path is None:
        body = "Not Found".encode("utf-8")
        header = (
            "HTTP/1.1 404 Not Found\r\n"
            "Content-Type: text/plain; charset=utf-8\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Connection: close\r\n\r\n"
        )
        return header.encode("ascii") + body
    data = file_path.read_bytes()
    ctype = _CONTENT_TYPES.get(file_path.suffix.lower()) or mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
    header = (
        "HTTP/1.1 200 OK\r\n"
        f"Content-Type: {ctype}\r\n"
        f"Content-Length: {len(data)}\r\n"
        "Connection: close\r\n"
        "Cache-Control: no-cache\r\n\r\n"
    )
    return header.encode("ascii") + data


async def handle_http_connection(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    hub: CompanionHub,
    web_dir: Path,
) -> None:
    """Serve the web display and accept a same-origin WebSocket upgrade on /ws."""
    try:
        raw_headers = await reader.readuntil(b"\r\n\r\n")
    except Exception:
        writer.close()
        return
    head = raw_headers.decode("utf-8", errors="ignore").lower()
    if "upgrade: websocket" in head:
        await hub.handle_ws_connection(reader, writer, raw_headers=raw_headers)
        return
    try:
        writer.write(static_response(web_dir, raw_headers))
        await writer.drain()
    except Exception:
        pass
    writer.close()


async def serve(http_port: int, ws_port: int, mode: str, step_delay: float, host: str) -> None:
    web_dir = Path(__file__).resolve().parents[2] / "web-display"
    hub = CompanionHub(step_delay_s=step_delay)

    async def http_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await handle_http_connection(reader, writer, hub, web_dir)

    http_server = await asyncio.start_server(http_client, host, http_port)
    ws_server = await asyncio.start_server(hub.handle_ws_connection, host, ws_port)
    http_shown = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    print(f"MingSheng Web Display: http://{http_shown}:{http_port}")
    print(f"MingSheng Companion WS: ws://{http_shown}:{http_port}/ws and ws://{http_shown}:{ws_port} (mode={mode})")
    if mode == "demo":
        asyncio.create_task(hub.run_demo_replay())
    try:
        async with http_server, ws_server:
            await asyncio.gather(http_server.serve_forever(), ws_server.serve_forever())
    finally:
        http_server.close()
        ws_server.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="MingSheng Companion Server")
    parser.add_argument("--mode", choices=["demo", "live"], default="demo")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--http-port", type=int, default=8080)
    parser.add_argument("--ws-port", type=int, default=8765)
    parser.add_argument("--step-delay", type=float, default=0.45)
    args = parser.parse_args()
    asyncio.run(serve(args.http_port, args.ws_port, args.mode, args.step_delay, args.host))


if __name__ == "__main__":
    main()
