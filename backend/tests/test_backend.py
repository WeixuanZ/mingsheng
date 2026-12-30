from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))

from mingsheng_backend.protocol import CaptionTurn, default_family_profiles, make_hello_event
from mingsheng_backend.server import (
    CompanionHub,
    WS_GUID,
    encode_ws_text_frame,
    handle_http_connection,
    read_ws_frame,
)
from mingsheng_backend.speaker_binder import AnchorSlotBinder
from mingsheng_backend.stabilizer import LocalAgreementStabilizer
from train_grandpa_lora import GrandpaLoRAConfig, build_training_plan


def test_local_agreement_monotonic_commit():
    stab = LocalAgreementStabilizer(agreement_window=2)
    u1 = stab.ingest("爸，今天炖了排骨")
    assert u1.committed == ""
    assert u1.tentative == "爸，今天炖了排骨"

    u2 = stab.ingest("爸，今天炖了排骨萝卜汤")
    assert u2.committed == "爸，今天炖了排骨"
    assert u2.tentative == "萝卜汤"

    # Monotonicity: late diverging hypothesis must not corrupt already-committed text
    u3 = stab.ingest("完全不同的误识别")
    assert u3.committed == "爸，今天炖了排骨"

    final = stab.finalize("爸，今天炖了排骨萝卜汤，趁热喝。")
    assert final.committed == "爸，今天炖了排骨萝卜汤，趁热喝。"
    assert final.tentative == ""


def test_anchor_slot_binder_tap_binds_track_and_frozen_centroid():
    binder = AnchorSlotBinder()
    grandpa_ref = [1.0, 0.0, 0.0, 0.0]
    mom_ref = [0.0, 1.0, 0.0, 0.0]
    binder.enroll("grandpa", grandpa_ref)
    binder.enroll("mom", mom_ref)

    unbound = binder.resolve_speaker(track_id=7, audio_channel=1, duration_seconds=0.4, is_overlap=True, embedding=mom_ref)
    assert unbound.id != "grandpa"

    binder.override_binding(track_id=7, speaker_id="grandpa")
    bound = binder.resolve_speaker(track_id=7, audio_channel=1, duration_seconds=0.4, is_overlap=True, embedding=None)
    assert bound.id == "grandpa"

    # Short <3s backchannel ("嗯") must not rebind track 0
    binder.override_binding(track_id=0, speaker_id="mom")
    spk_short = binder.resolve_speaker(track_id=0, audio_channel=1, duration_seconds=0.5, is_overlap=False, embedding=grandpa_ref)
    assert spk_short.id == "mom"

    # Clean >=3s anchor binds track 1 to Grandpa, but frozen centroid must NOT drift
    spk_clean = binder.resolve_speaker(track_id=1, audio_channel=1, duration_seconds=4.2, is_overlap=False, embedding=[0.95, 0.31, 0.0, 0.0])
    assert spk_clean.id == "grandpa"
    assert binder.get_profile("grandpa").embedding == grandpa_ref

    # Non-frozen speaker (mom) gently adapts centroid on clean >=3s anchor
    binder.resolve_speaker(track_id=2, audio_channel=1, duration_seconds=3.5, is_overlap=False, embedding=[0.2, 0.98, 0.0, 0.0])
    assert binder.get_profile("mom").embedding != mom_ref

    unbound = binder.resolve_speaker(
        track_id=3, audio_channel=1, duration_seconds=1.0, is_overlap=False, embedding=None
    )
    assert unbound.id == "track-3"
    assert unbound.name == "说话人4"


def test_lora_plan_enforces_fp16_encoder_and_ffn():
    cfg = GrandpaLoRAConfig()
    plan = build_training_plan(cfg, Path("recordings/grandpa"), Path("models/out"))
    assert plan["precision"] == "fp16"
    assert plan["lora"]["r"] == 16
    assert plan["lora"]["alpha"] == 32
    assert "fc1" in plan["lora"]["target_modules"]
    assert "q_proj" in plan["lora"]["target_modules"]


def _mask_client_frame(text: str) -> bytes:
    payload = text.encode("utf-8")
    mask = os.urandom(4)
    header = bytearray([0x81])
    length = len(payload)
    if length < 126:
        header.append(0x80 | length)
    else:
        header.append(0x80 | 126)
        header.extend(struct.pack("!H", length))
    header.extend(mask)
    masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
    return bytes(header) + masked


def test_live_websocket_companion_handshake_and_reassignment():
    asyncio.run(_run_ws_integration())


async def _run_ws_integration():
    hub = CompanionHub(step_delay_s=0.01)
    server = await asyncio.start_server(hub.handle_ws_connection, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]

    async with server:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET / HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        writer.write(req.encode("ascii"))
        await writer.drain()

        resp = await reader.readuntil(b"\r\n\r\n")
        expected_accept = base64.b64encode(hashlib.sha1((key + WS_GUID).encode("ascii")).digest()).decode("ascii")
        assert expected_accept.encode("ascii") in resp

        # Receive hello frame
        op, data = await read_ws_frame(reader)
        assert op == 0x1
        hello = json.loads(data.decode("utf-8"))
        assert hello["type"] == "hello"
        assert hello["protocol_version"] == 1
        assert len(hello["speakers"]) == 5

        # Run demo replay and collect caption_upsert frames
        replay_task = asyncio.create_task(hub.run_demo_replay())
        seen_turns: dict[str, dict] = {}
        while "温度调高一点" not in seen_turns.get("turn-005", {}).get("tentative_text", ""):
            op, data = await read_ws_frame(reader)
            assert op == 0x1
            evt = json.loads(data.decode("utf-8"))
            if evt["type"] == "caption_upsert":
                seen_turns[evt["turn_id"]] = evt
        await replay_task

        assert seen_turns["turn-002"]["speaker_id"] == "grandpa"
        assert seen_turns["turn-002"]["audio_channel"] == 2
        assert seen_turns["turn-004"]["is_overlap"] is True

        # Send 1-tap speaker reassignment from Display Node -> Compute Node
        reassign = json.dumps({"type": "reassign_speaker", "turn_id": "turn-004", "new_speaker_id": "mom"})
        writer.write(_mask_client_frame(reassign))
        await writer.drain()

        op, data = await read_ws_frame(reader)
        updated = json.loads(data.decode("utf-8"))
        assert updated["type"] == "caption_upsert"
        assert updated["turn_id"] == "turn-004"
        assert updated["speaker_id"] == "mom"
        assert updated["speaker_name"] == "妈妈"
        assert updated["is_overlap"] is False

        writer.close()
        await writer.wait_closed()


def test_same_origin_http_and_websocket_upgrade():
    asyncio.run(_run_same_origin())


async def _run_same_origin():
    web_dir = ROOT / "web-display"
    hub = CompanionHub(step_delay_s=0.01)
    server = await asyncio.start_server(
        lambda reader, writer: handle_http_connection(reader, writer, hub, web_dir),
        "127.0.0.1",
        0,
    )
    port = server.sockets[0].getsockname()[1]
    async with server:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        await writer.drain()
        page = await reader.read()
        assert page.startswith(b"HTTP/1.1 200")
        assert b"text/html" in page
        assert "明声".encode() in page

        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(b"GET /../../etc/passwd HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        await writer.drain()
        blocked = await reader.read()
        assert blocked.startswith(b"HTTP/1.1 404")

        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET /ws HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        writer.write(req.encode("ascii"))
        await writer.drain()
        resp = await reader.readuntil(b"\r\n\r\n")
        assert b"101 Switching Protocols" in resp
        op, data = await read_ws_frame(reader)
        hello = json.loads(data.decode("utf-8"))
        assert op == 0x1
        assert hello["type"] == "hello"
        writer.close()
        await writer.wait_closed()
