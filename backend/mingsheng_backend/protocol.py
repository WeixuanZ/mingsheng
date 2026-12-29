from __future__ import annotations

from dataclasses import asdict, dataclass, field
import time
from typing import Any


DARK_PALETTE: dict[str, str] = {
    "grandpa": "#F2EFE9",  # 15.79:1 on #141619
    "spk1": "#F5B841",     # 10.20:1
    "spk2": "#7CC6FE",     # 9.81:1
    "spk3": "#5ED4B3",     # 9.96:1
    "spk4": "#FFA07A",     # 9.12:1
    "spk5": "#E0A4F5",     # 9.32:1
}

LIGHT_PALETTE: dict[str, str] = {
    "grandpa": "#1C1E21",  # 15.59:1 on #F8F7F4
    "spk1": "#004E89",     # 8.00:1
    "spk2": "#005E47",     # 7.28:1
    "spk3": "#9E3600",     # 6.57:1 (AAA large)
    "spk4": "#6B2D5C",     # 9.10:1
    "spk5": "#2D3A8C",     # 8.85:1
}


@dataclass
class SpeakerProfile:
    id: str
    name: str
    color_key: str
    is_frozen: bool = False
    embedding: list[float] | None = None

    def to_wire_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "color_key": self.color_key,
            "is_frozen": self.is_frozen,
        }


def default_family_profiles() -> list[SpeakerProfile]:
    return [
        SpeakerProfile(id="grandpa", name="爷爷", color_key="grandpa", is_frozen=True),
        SpeakerProfile(id="mom", name="妈妈", color_key="spk1", is_frozen=False),
        SpeakerProfile(id="son", name="小明", color_key="spk2", is_frozen=False),
        SpeakerProfile(id="daughter", name="小红", color_key="spk3", is_frozen=False),
        SpeakerProfile(id="guest", name="家人", color_key="spk4", is_frozen=False),
    ]


@dataclass
class CaptionTurn:
    turn_id: str
    seq: int
    speaker_id: str
    speaker_name: str
    color_key: str
    committed_text: str
    tentative_text: str = ""
    is_final: bool = False
    is_overlap: bool = False
    overlap_speakers: list[str] = field(default_factory=list)
    audio_channel: int = 1
    latency_ms: int = 540
    timestamp_ms: int = field(default_factory=lambda: int(time.time() * 1000))

    def to_upsert_event(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["type"] = "caption_upsert"
        return payload


def make_hello_event(
    device_name: str,
    engine: str,
    speakers: list[SpeakerProfile],
) -> dict[str, Any]:
    return {
        "type": "hello",
        "protocol_version": 1,
        "device_name": device_name,
        "engine": engine,
        "audio_channels": {
            "ch1": "Jabra Speak2 75 (360° Omni)",
            "ch2": "Grandpa Wireless Lapel (Frozen Profile)",
        },
        "speakers": [s.to_wire_dict() for s in speakers],
    }
