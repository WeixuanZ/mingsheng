from __future__ import annotations

import math
from .protocol import SpeakerProfile, default_family_profiles


class AnchorSlotBinder:
    """Maps a diarizer track to a person.

    Channel 2 is the lapel and is always Grandpa.
    A clean, non-overlapping stretch of at least 3 seconds can bind a track when an embedding is present.
    A frozen profile is never updated.
    A track with no binding stays anonymous until someone assigns it.
    """

    def __init__(
        self,
        profiles: list[SpeakerProfile] | None = None,
        min_anchor_seconds: float = 3.0,
        similarity_threshold: float = 0.58,
    ) -> None:
        items = profiles if profiles is not None else default_family_profiles()
        self.min_anchor_seconds = min_anchor_seconds
        self.similarity_threshold = similarity_threshold
        self._profiles: dict[str, SpeakerProfile] = {p.id: p for p in items}
        self._track_bindings: dict[int, str] = {}

    def profiles(self) -> list[SpeakerProfile]:
        return list(self._profiles.values())

    def get_profile(self, speaker_id: str) -> SpeakerProfile | None:
        return self._profiles.get(speaker_id)

    def enroll(self, speaker_id: str, embedding: list[float]) -> None:
        if speaker_id in self._profiles:
            self._profiles[speaker_id].embedding = self.l2_normalize(embedding)

    def override_binding(self, track_id: int, speaker_id: str) -> None:
        if speaker_id in self._profiles:
            self._track_bindings[track_id] = speaker_id

    def resolve_speaker(
        self,
        track_id: int,
        audio_channel: int,
        duration_seconds: float,
        is_overlap: bool,
        embedding: list[float] | None,
    ) -> SpeakerProfile:
        if audio_channel == 2 and "grandpa" in self._profiles:
            return self._profiles["grandpa"]

        if not is_overlap and duration_seconds >= self.min_anchor_seconds and embedding is not None:
            norm_vec = self.l2_normalize(embedding)
            best_id = self._best_match(norm_vec)
            if best_id is not None:
                self._track_bindings[track_id] = best_id
                prof = self._profiles[best_id]
                if not prof.is_frozen and prof.embedding is not None:
                    blended = [0.85 * a + 0.15 * b for a, b in zip(prof.embedding, norm_vec)]
                    prof.embedding = self.l2_normalize(blended)

        if track_id in self._track_bindings:
            bound = self._profiles.get(self._track_bindings[track_id])
            if bound is not None:
                return bound

        keys = ["spk1", "spk2", "spk3", "spk4", "spk5"]
        return SpeakerProfile(
            id=f"track-{track_id}",
            name=f"说话人{track_id + 1}",
            color_key=keys[abs(track_id) % len(keys)],
        )

    def _best_match(self, norm_vec: list[float]) -> str | None:
        best_id: str | None = None
        best_score = self.similarity_threshold
        for spk_id, prof in self._profiles.items():
            if prof.embedding is None or len(prof.embedding) != len(norm_vec):
                continue
            score = self.cosine_similarity(prof.embedding, norm_vec)
            if score >= best_score:
                best_score = score
                best_id = spk_id
        return best_id

    @staticmethod
    def l2_normalize(vec: list[float]) -> list[float]:
        norm = math.sqrt(sum(x * x for x in vec))
        if norm <= 1e-6:
            return list(vec)
        return [x / norm for x in vec]

    @staticmethod
    def cosine_similarity(a: list[float], b: list[float]) -> float:
        if not a or len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        denom = na * nb
        return dot / denom if denom > 1e-6 else 0.0
