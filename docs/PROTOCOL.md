# MingSheng Companion Wire Protocol (`v1`)

The same JSON messages travel three ways:

- **On device** — the SwiftUI canvas on iPhone or Apple Silicon Mac.
- **Browser on the same Wi-Fi** — `ws://<iphone>:8080/ws` (also `ws://<host>:8765` for a dedicated socket). The page is the larger display; it does not have to be an Apple device.
- **SharePlay** — the same payloads are wrapped and sent with `GroupSessionMessenger` so an Apple TV, iPad, or Mac renders the native full-size canvas. That path is not a mirror of the phone's pixels.

Every message is a UTF-8 JSON object with a `type` field.

### 1. `hello` (Compute Node → Display Node, on connect)
```json
{
  "type": "hello",
  "protocol_version": 1,
  "device_name": "iPhone 17 Pro (Table Center)",
  "engine": "FluidAudio-ANE + Qwen3-ASR-1.7B-4bit",
  "audio_channels": {
    "ch1": "Jabra Speak2 75 (360° Omni)",
    "ch2": "Grandpa Wireless Lapel (Frozen Profile)"
  },
  "speakers": [
    {"id": "grandpa", "name": "爷爷", "color_key": "grandpa", "is_frozen": true},
    {"id": "mom", "name": "妈妈", "color_key": "spk1", "is_frozen": false},
    {"id": "son", "name": "小明", "color_key": "spk2", "is_frozen": false},
    {"id": "daughter", "name": "小红", "color_key": "spk3", "is_frozen": false}
  ]
}
```

### 2. `caption_upsert` (Compute Node → Display Node, streaming updates)
Updates an existing turn by `turn_id` or appends a new turn. Display Nodes **never** re-layout `committed_text` once locked; only `tentative_text` updates in place in muted dotted-underline styling.
```json
{
  "type": "caption_upsert",
  "turn_id": "turn-0042",
  "seq": 17,
  "speaker_id": "daughter",
  "speaker_name": "小红",
  "color_key": "spk3",
  "committed_text": "爷爷您先吃菜，",
  "tentative_text": "我把空调温度调高一点……",
  "is_final": false,
  "is_overlap": false,
  "overlap_speakers": [],
  "audio_channel": 1,
  "latency_ms": 540,
  "timestamp_ms": 1766789123456
}
```

### 3. `reassign_speaker` (Display Node → Compute Node, 1-tap caregiver fix)
Sent when a caregiver taps a speaker badge on the Display Node to correct a diarization flip mid-dinner. Compute Node updates its turn state and broadcasts the corrected `caption_upsert`.
```json
{
  "type": "reassign_speaker",
  "turn_id": "turn-0042",
  "new_speaker_id": "mom"
}
```

### 4. `session_control` (Bidirectional)
```json
{
  "type": "session_control",
  "action": "pause" | "resume" | "clear"
}
```
