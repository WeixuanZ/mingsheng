<p align="center"><img src="assets/icon-1024.png" alt="明声 MingSheng" width="128" /></p>

# 明声 MingSheng

明声 is a private, on-device live captioner for Chinese family conversations. It is for someone who has trouble hearing, and for speech that is hard to understand: large type, stable lines that do not flicker, color for each person, and a way to correct the speaker with one tap.

The app is SwiftUI. It runs on **iPhone**, **iPad**, and **Apple Silicon Mac**. An **Apple TV** can join as a large screen.

## Two ways to use a bigger screen

The phone at the table does the listening. A larger screen should show the same words, set in a size you can read from across the room — not a shrunk copy of the phone.

| Way | What you do | What the large screen is |
| :--- | :--- | :--- |
| **SharePlay** | On the iPhone, tap **大屏 → 开始共享**. FaceTime invites an Apple TV, iPad, or Mac that also has 明声. | The native 明声 canvas. Type is laid out for that screen. |
| **Browser** | On the iPhone, tap **大屏 → 打开浏览器大屏**, then open the address on any phone, computer, or TV browser on the same Wi-Fi. | [`web-display/`](web-display/) — no install. |

SharePlay uses `GroupActivities` (`com.apple.developer.group-session`). The system sheet is the people picker; caption lines travel with `GroupSessionMessenger`. A late joiner asks for a snapshot, so the television is not blank.

The browser path serves `web-display/` and a WebSocket at `/ws` from the phone. Port `8765` remains available for a native socket.

## What the installed app does

Open 明声, allow the microphone, and speak Chinese. The first launch downloads the models from Hugging Face. If that host does not answer, rate-limits the phone, or a file fails, the same files are fetched from [hf-mirror.com](https://hf-mirror.com). The screen shows which model is downloading and how far it has got. **模型** lists what is already on the phone and can delete one so it can be fetched again. Nothing is uploaded. After the weights are on the device, listening works offline. A file that already arrived is not downloaded again. If both hosts fail, the screen says so in Chinese and stays quiet. It does not play a substitute.

The moving tail is **Paraformer**, rerun on the words so far. It is the batch model in FluidAudio, not a streaming model, so that tail is not a guaranteed 600 ms. When the voice stops, **Qwen3-ASR** replaces the tail with the solid line: 1.7B 8-bit on a Mac, 1.7B 4-bit on a 12 GB iPhone, 0.6B 4-bit on an 8 GB iPhone. `latency_ms` is how long that call took. The screen does not display it as a promise.

A line appears as soon as someone starts speaking. The spinner on that line means the words are not locked yet. Paraformer fills in the tail while they are still talking. Qwen3-ASR replaces it when they pause. If the phone falls behind, the status says 处理中 and how many seconds it is behind. Listening does not wait for the locked line.

LocalVQE cleans the microphone before recognition: noise and room sound, not a second person's voice. A second voice becomes its own line only after it has spoken for about half a second. A shorter sound stays inside the sentence, so one cough does not become another person. Sortformer proposes the slots. CAM++ keeps a voice on the same name when that slot number changes. When two people talk over each other for close to a second, MossFormer2 splits that stretch and CAM++ matches each voice to the person who was speaking alone. A confident match is what the LoRA hears after you name it Grandpa. If the match is not confident, the line stays marked 同时说话 until you tap the right name. Three or more voices at the same moment are still mixed.

```mermaid
flowchart TD
  mic[Microphone] --> vqe[LocalVQE]
  vqe --> vad[Silero VAD]
  vad --> preview[Paraformer writes the live line]
  vad --> slots[Sortformer marks who is speaking]
  slots --> keep{Second voice lasts at least half a second?}
  keep -->|no| one[Keep the whole sentence]
  keep -->|yes| over{They overlap for about a second?}
  over -->|yes| split[MossFormer2 splits the two voices]
  over -->|no| own[Each voice keeps their own stretch]
  split --> match[CAM++ matches the voice]
  own --> match
  one --> match
  match --> known{This voice is Grandpa?}
  known -->|yes| lora[Personal Whisper writes the line]
  known -->|no| qwen[Qwen3-ASR writes the line]
  lora --> locked[Locked line]
  qwen --> locked
  preview --> live[Live line, still spinning]
```

Pausing holds the phone screen so you can read. Listening continues, and a browser or SharePlay screen keeps updating. Continue shows the lines that arrived while the screen was held.

This is not Apple's speech recognizer.

A personal LoRA is optional, and it is not applied to Qwen3-ASR. The phone listens on one microphone. Sortformer separates the voices into tracks. A track stays unnamed until you tap a name. Once that track is Grandpa, his utterances are transcribed by the merged Whisper folder in Documents/`grandpa-lora`, if it is there. Everyone else stays on Qwen3-ASR. If the folder is absent, Grandpa stays on Qwen3-ASR too. There is no second-microphone switch.

## What runs where

| Device | Role | Model |
| :--- | :--- | :--- |
| iPhone with 8 GB | Listen at the table | `Qwen3-ASR-0.6B` 4-bit, Paraformer preview, Sortformer. |
| iPhone with 12 GB | Listen at the table | `Qwen3-ASR-1.7B` 4-bit, Paraformer preview, Sortformer. |
| Apple Silicon Mac, 16 GB+ | Listen and show captions | `Qwen3-ASR-1.7B` 8-bit, Paraformer preview, Sortformer. |
| The track you tap as Grandpa | The hard-to-understand voice | Merged FP16 LoRA on Belle-Whisper, if Documents/`grandpa-lora` is present. Otherwise Qwen3-ASR. |
| Apple TV, or a Mac / iPad that joined SharePlay | Display only | No model. |
| Any browser on the Wi-Fi | Display only | No model. |

Diarization is FluidAudio Sortformer on the Neural Engine, after Silero VAD and LocalVQE. CAM++ compares a stretch with the voices already heard, so a slot number can change without changing the name. A name you tap is remembered for that voice.

The phone mixes every channel of its microphone into one stream. Sortformer separates speakers on that stream. It does not use a second microphone.

## Models, in the order a sentence uses them

1. **Preview.** `Paraformer-large` (FunASR, batch, Mandarin). The app transcribes the utterance so far and shows the whole result as a dotted line. Finished characters are not taken from Paraformer.
2. **Solid line.** `Qwen3-ASR` (Apache-2.0), when Silero VAD says the voice stopped, or when the utterance reaches eight seconds. On a Mac this is the 1.7B 8-bit MLX build, about 2.5 GB. It accepts a family-name prompt (`context="家庭成员: 爷爷、妈妈…"`). The app does not claim a fixed 1.1 s.
3. **iPhone 8 GB.** `Qwen3-ASR-0.6B` 4-bit instead of 1.7B. A 12 GB iPhone uses 1.7B 4-bit.
4. **Grandpa, after you tap his track.** A personal LoRA for unclear speech, on `BELLE-2/Belle-whisper-large-v3-turbo-zh`, not on Qwen3-ASR. Qwen3-ASR stays frozen for everyone else. The phone loads a merged MLX Whisper directory, not a raw PEFT adapter. Overlapping speech stays on Qwen3-ASR, because that audio is not one voice.

Do not ship 4-bit QLoRA for this. At 0.8B–1.7B it raised error rates and did not save meaningful memory versus a plain FP16 adapter of about 63 MB.

## Train Grandpa's LoRA

Record 15–30 minutes of him reading everyday sentences, at the same distance you will use at dinner. Three to five minutes already captures a large part of the gain; thirty minutes is the useful top of the curve.

Put clips and a manifest in `recordings/grandpa/` (this directory is gitignored):

```jsonl
{"audio": "001.wav", "text": "今天的汤有点烫。"}
{"audio": "002.wav", "text": "小明周末回来吃饭吗？"}
```

At least 10 lines. Then:

```bash
python3 scripts/train_grandpa_lora.py \
  --base-model BELLE-2/Belle-whisper-large-v3-turbo-zh \
  --dataset-dir recordings/grandpa \
  --output-dir models/grandpa-lora-fp16
```

`--dry-run` prints the plan without training. The script forces:

- precision `fp16`, never 4-bit QLoRA and not bf16
- rank `r = 16`, `alpha = 32`, dropout `0.05`
- target modules `q_proj`, `k_proj`, `v_proj`, `out_proj`, `fc1`, `fc2` (encoder attention and the feed-forward layers, not the decoder alone)
- learning rate `1e-4`, 120 steps, 15% held out

Training needs PyTorch, Transformers, PEFT, and a CUDA GPU. It trains in FP16. Metal cannot run that backward pass, so on a Mac the script exits and saves nothing. It trains the encoder only. The labels are Whisper's decoder prompt (start, Chinese, transcribe, no timestamps, then the text), not the bare sentence. It writes a PyTorch adapter and `metrics.json` with the held-out character error. It will not switch to QLoRA, and the phone will not load this folder.

Ship the adapter only if the held-out error drops and everyone else's clean speech does not get worse by more than 1 point. Merge it into the Whisper base and export MLX weights (`config.json` and `.safetensors`) into the phone's Documents folder as `grandpa-lora`. After you tap a Sortformer track and name it Grandpa, that track's audio is transcribed with this model. A raw PEFT folder is not loaded onto Qwen3-ASR. Optional cleanup of finished lines can use a small local model such as `Qwen3-1.7B` with a few real substitutions. Do not rewrite the live tail.

## Screen

Dark charcoal (`#141619`) is the default. Light warm paper is one tap away. Each person has a color. A line's solid text is Qwen3-ASR. The dotted text is Paraformer and can still change. Overlap is labeled 同时说话 when Sortformer has two slots at once. If someone scrolls up to reread, auto-scroll stops and **回到最新** appears. **暂停** holds the phone screen without stopping the microphone.

Tap a name to answer “这句话是谁说的？”

## Repository

```text
mingsheng/
├── apple/                 # SwiftUI app (iOS, macOS, tvOS) and Swift packages
│   ├── Sources/MingShengCore/         # turns, palette, LocalAgreement-2, voiceprint binder
│   ├── Sources/MingShengML/           # SpeechEngine, audio, hardware tier
│   ├── Sources/MingShengCompanion/    # WebSocket, browser display, SharePlay
│   ├── Sources/MingShengUI/           # caption canvas
│   └── Sources/MingShengApp/
├── web-display/           # the browser large screen
├── backend/               # the same protocol, used for the demo and tests
├── scripts/train_grandpa_lora.py
└── docs/PROTOCOL.md
```

## Try the browser screen on this computer

```bash
make test
make web-demo
```

Open the page it prints. You should see a short family dinner: four speakers, one overlap, a dotted tail, font size from 28 to 72, light and dark, and one-tap rename.

## Build and install on the iPhone

The packages are FluidAudio 0.18.8 (Paraformer, Sortformer, Silero VAD) and mlx-audio-swift 0.2.2 (Qwen3-ASR). They need a current Xcode, the one that can compile Swift tools 6.3. An Intel Mac cannot run that Xcode, so it cannot build this app. An Apple Silicon Mac can.

```bash
sudo xcode-select -s /Applications/Xcode.app
brew install xcodegen
make doctor
```

Plug in the iPhone, unlock it, tap Trust, and turn on Developer Mode. Sign in to Xcode with your Apple ID once.

```bash
make ios-deploy-free TEAM=<PERSONAL_TEAM_ID> BUNDLE_ID=com.yourname.mingsheng
```

A paid team keeps SharePlay and the larger memory limit, which is what a 12 GB phone needs for Qwen3-ASR-1.7B:

```bash
make ios-deploy TEAM=<APPLE_TEAM_ID> BUNDLE_ID=com.yourname.mingsheng
```

The first launch tries `huggingface.co`. If it does not answer, the app uses `hf-mirror.com` for the same files. An 8 GB iPhone needs about 708 MB for Qwen3-ASR-0.6B, plus Paraformer, Silero VAD, and Sortformer. A 12 GB iPhone needs about 1.6 GB for Qwen3-ASR-1.7B. Leave the app in the foreground until the first line can appear. After that it works offline. If a model does not download, the screen says so and stays quiet. It does not play a substitute.

## Building where GitHub does not open

Xcode, the Apple ID, and installing onto the iPhone work without a special network. `make doctor` and `make ios-build` ask `github.com` first. If it does not answer within 8 seconds, those commands set a repository-local rewrite so the three public Swift packages are fetched from `kkgithub.com` instead. The rewrite is removed again the next time `github.com` answers, so a later push still goes to GitHub. Do not set this rewrite globally.

```bash
cd apple && xcodegen generate && open MingSheng.xcodeproj
```

A free Apple ID can install the iPhone app, but not for long, and not with every feature. See [How long it stays installed](#how-long-it-stays-installed). SharePlay and the 12 GB memory entitlement need the paid developer program. The browser large screen works without them.

## Install

A tag `v1.2.3` publishes a [GitHub Release](https://github.com/WeixuanZ/mingsheng/releases). The tag must match `MARKETING_VERSION` in [`apple/project.yml`](apple/project.yml). The release file is `MingSheng-v1.2.3-iphone.ipa`, with `SHA256SUMS`. It is ad-hoc signed, so Sideloadly replaces the signature with your Apple ID. SharePlay and the extra memory entitlement are omitted, because a free Apple ID cannot sign those.

1. Download the `.ipa` from the latest release. Do not use the Actions artifact for a version you want to keep; those expire after 14 days.
2. Install it with [Sideloadly](https://sideloadly.io/) and your own Apple ID.
3. If Apple says `com.mingsheng.app` is unavailable, change the bundle id in Sideloadly to one of your own, such as `com.yourname.mingsheng`.
4. On the iPhone, turn on **Settings → Privacy & Security → Developer Mode**, restart, and trust the Apple ID under **Settings → General → VPN & Device Management**.

The [iPhone IPA](https://github.com/WeixuanZ/mingsheng/actions/workflows/iphone.yml) workflow still builds every push to `main`. Use that only to try the latest commit.

To publish:

```bash
# set MARKETING_VERSION in apple/project.yml to the same number, commit, then
git tag v1.0.0
git push origin v1.0.0
```

The icon opens for 7 days. Installing that same IPA again refreshes the 7 days. A free Apple ID can have 3 sideloaded apps at once.

## How long it stays installed

Apple does not give a free Apple ID a year-long iPhone install. These are the real choices.

| Method | How long it launches | SharePlay | Cost | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Apple Developer Program | 1 year, then renew the profile | Yes | $99 / year | The supported path. Also unlocks the 12 GB memory entitlement so an iPhone can load `Qwen3-ASR-1.7B` 4-bit. |
| Free Apple ID, installed from Xcode | 7 days | No | Free | `make ios-deploy-free`. On day 8 the icon is still there but iOS refuses to open it until you install again from the Mac. At most 3 apps at once. Use your own bundle id, such as `com.yourname.mingsheng`. |
| [AltStore](https://altstore.io) or [SideStore](https://sidestore.io) | Still a 7-day signature, refreshed for you | No | Free | This is the practical way to *keep* a free install. AltStore refreshes when the iPhone and your computer are on the same Wi-Fi. SideStore refreshes on the phone after a one-time pairing, so the computer can stay off. If a refresh is missed, the app stops opening until the next one. The 3-app cap includes the store app. Build an IPA with `make ios-build` and the personal-team flag, then sideload that IPA. Do not use a stranger's enterprise certificate; those get revoked and you are handing them the app. |
| TrollStore | Stays installed | No extra Apple signing | Free | Only on iOS versions with the CoreTrust bug (through 17.0, not 17.0.1 or later, and not current iOS 18 or 26). If the phone is already on a supported version, this is the one free install that does not expire. It is not available for a phone on a current system. |
| Apple Silicon Mac app | Stays | SharePlay only if the Mac build is signed with a paid team | Free for local use | Run it from Xcode, or export an ad-hoc signed app. There is no 7-day clock. Use this Mac as the dinner screen, and the phone only if you want it at the table. |

The browser large screen does not depend on any of this. A free 7-day iPhone install can still serve captions to a laptop or a television browser for as long as that install launches.

EU alternative app marketplaces are not a free bypass. Listing an app there still requires a paid developer account.

## License

[GNU AGPL v3.0 or later](LICENSE).
