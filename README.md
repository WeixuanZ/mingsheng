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

A line appears as soon as someone starts speaking. The spinner on that line means the words are not locked yet. Paraformer fills that line in gray with a dotted underline, including after the person pauses. Qwen3-ASR replaces it when the solid line is ready. If the phone falls behind, the status says 处理中 and how many seconds it is behind. Listening does not wait for the locked line.

The phone learns how loud the room is while nobody close is speaking. Steady noise and a distant voice do not open a line. A voice at the table does, including a quiet one, because it sits above the room. The microphone is left raw, and the built-in mic is set to hear every direction so the person opposite is not dropped. Rumble under 80 Hz is removed. That is table noise, not a voice. There is no separate denoiser. The one in this stack needs a loudspeaker reference, and feeding it silence made speech worse and slower. MossFormer2 is the separation model, and it runs only when two voices overlap for about a second. Sortformer uses its balanced setting. A locked line waits a moment only when that voice has not been labeled yet. The voice print is the loudest two seconds of the sentence, so a pause does not change who it is. The live preview steps aside only while its own model is busy. It does not wait for the locked line, because that line uses the GPU and the preview uses the Neural Engine. If the locked line comes back with nothing worth reading, the live words stay. A second voice becomes its own line only after about half a second. A shorter sound stays inside the sentence. Three or more voices at the same moment stay mixed. An unsure match stays marked 同时说话. A voice as loud as the table, such as a television in the same room, is still a voice.

```mermaid
flowchart TD
  mic[Microphone] --> low[Drop rumble under 80 Hz]
  low --> vad[Silero VAD]
  vad --> floor{Louder than the room?}
  floor -->|no| idle[No line]
  floor -->|yes| preview[Paraformer writes the live line]
  floor -->|yes| slots[Sortformer marks who is speaking]
  slots --> keep{Second voice lasts at least half a second?}
  keep -->|no| one[Keep the whole sentence]
  keep -->|yes| over{They overlap for about a second?}
  over -->|yes| split[MossFormer2 splits the two voices]
  over -->|no| own[Each voice keeps their own stretch]
  split --> match[CAM++ matches the voice]
  own --> match
  one --> match
  match --> known{This person has a model?}
  known -->|yes| lora[That Whisper model writes the line]
  known -->|no| qwen[Qwen3-ASR writes the line]
  lora --> locked[Locked line]
  qwen --> locked
  preview --> live[Live line, still spinning]
```

Pausing holds the phone screen so you can read. Listening continues, and a browser or SharePlay screen keeps updating. Continue shows the lines that arrived while the screen was held.

This is not Apple's speech recognizer.

A personal model is optional, and it is not applied to Qwen3-ASR. The phone listens on one microphone. A voice stays unnamed until you give it a person. In **人**, add the people at the table. If a person has a merged Whisper folder, attach it there. Tap a line and choose that person. That voice is then recognized with their model. Everyone else stays on Qwen3-ASR. Overlapping speech stays on Qwen3-ASR, because that audio is not one voice. The voiceprint from the tap is kept, so the next time this voice appears it can take the same name without another tap, when the match is clear.

## What runs where

| Device | Role | Model |
| :--- | :--- | :--- |
| iPhone with 8 GB | Listen at the table | `Qwen3-ASR-0.6B` 4-bit, Paraformer preview, Sortformer. |
| iPhone with 12 GB | Listen at the table | `Qwen3-ASR-1.7B` 4-bit, Paraformer preview, Sortformer. |
| Apple Silicon Mac, 16 GB+ | Listen and show captions | `Qwen3-ASR-1.7B` 8-bit, Paraformer preview, Sortformer. |
| A person with their own model | The hard-to-understand voice | Merged FP16 LoRA on Belle-Whisper, from Documents/`loras/<name>`. Otherwise Qwen3-ASR. |
| Apple TV, or a Mac / iPad that joined SharePlay | Display only | No model. |
| Any browser on the Wi-Fi | Display only | No model. |

Diarization is FluidAudio Sortformer on the Neural Engine, after Silero VAD. CAM++ compares a stretch with the voices already heard, so a slot number can change without changing the name. A name you tap is remembered for that voice.

The phone mixes every channel of its microphone into one stream. Sortformer separates speakers on that stream. It does not use a second microphone.

## Models

Only one Qwen3-ASR build is downloaded. An 8 GB iPhone, including the iPhone 15 Pro, gets the 0.6B 4-bit model. A 12 GB iPhone gets 1.7B 4-bit. A Mac gets 1.7B 8-bit. The personal Whisper model is not downloaded. It is loaded only if you attach a folder to a person.

| Model | Weights | Runs on | When | Job |
| :--- | :--- | :--- | :--- | :--- |
| Silero VAD | FluidAudio `silero-vad-coreml` | Neural Engine | The whole time the microphone is on | Decide that someone started or stopped |
| Paraformer-large | FluidAudio `paraformer-large-zh-coreml`, FP16 | Neural Engine | While a line is still open | The dotted live words |
| Sortformer v2.1 | FluidAudio, balanced setting | Neural Engine | While someone is speaking. Less often when the room is idle | Who is speaking, up to four voices |
| CAM++ | FluidAudio `campplus-coreml` | Neural Engine | When a line locks | Match the loudest two seconds to a person |
| MossFormer2 | `kkk4oru/mossformer2-ss-16k-coreml` | Neural Engine | Two voices overlap for about a second. iOS 18 or later | Split those two. Three or more stay mixed |
| Qwen3-ASR 0.6B | `mlx-community/Qwen3-ASR-0.6B-4bit`, about 708 MB | GPU | 8 GB iPhone, when a line locks | The solid words |
| Qwen3-ASR 1.7B 4-bit | `mlx-community/Qwen3-ASR-1.7B-4bit`, about 1.6 GB | GPU | 12 GB iPhone, when a line locks | The solid words |
| Qwen3-ASR 1.7B 8-bit | `mlx-community/Qwen3-ASR-1.7B-8bit`, about 2.5 GB | GPU | Apple Silicon Mac, when a line locks | The solid words |
| Belle-Whisper large-v3-turbo | `BELLE-2/Belle-whisper-large-v3-turbo-zh`, merged FP16 LoRA in Documents/`loras/<name>` | GPU | That person only, and not when two voices overlap | The solid words for that voice |

A raw PEFT folder is not loaded. Overlapping speech stays on Qwen3-ASR, because that audio is not one voice. There is no denoiser in the list. The echo-cancellation model in FluidAudio needs a loudspeaker recording, and this app does not use it.

Do not ship 4-bit QLoRA for this. At 0.8B–1.7B it raised error rates and did not save meaningful memory versus a plain FP16 adapter of about 63 MB.

## Train a personal LoRA

Record 15–30 minutes of that person reading everyday sentences, at the same distance you will use at dinner. Three to five minutes already captures a large part of the gain; thirty minutes is the useful top of the curve.

Put clips and a manifest in a directory of your own (this kind of directory is gitignored when it lives under `recordings/`):

```jsonl
{"audio": "001.wav", "text": "今天的汤有点烫。"}
{"audio": "002.wav", "text": "周末回来吃饭吗？"}
```

At least 10 lines. Then:

```bash
python3 scripts/train_grandpa_lora.py \
  --base-model BELLE-2/Belle-whisper-large-v3-turbo-zh \
  --dataset-dir recordings/person \
  --output-dir models/person-lora-fp16
```

`--dry-run` prints the plan without training. The script forces:

- precision `fp16`, never 4-bit QLoRA and not bf16
- rank `r = 16`, `alpha = 32`, dropout `0.05`
- target modules `q_proj`, `k_proj`, `v_proj`, `out_proj`, `fc1`, `fc2` (encoder attention and the feed-forward layers, not the decoder alone)
- learning rate `1e-4`, 120 steps, 15% held out

Training needs PyTorch, Transformers, PEFT, and a CUDA GPU. It trains in FP16. Metal cannot run that backward pass, so on a Mac the script exits and saves nothing. It trains the encoder only. The labels are Whisper's decoder prompt (start, Chinese, transcribe, no timestamps, then the text), not the bare sentence. It writes a PyTorch adapter and `metrics.json` with the held-out character error. It will not switch to QLoRA, and the phone will not load this folder.

Ship the adapter only if the held-out error drops and everyone else's clean speech does not get worse by more than 1 point. Merge it into the Whisper base and export MLX weights (`config.json` and `.safetensors`) into the phone's Documents folder as `loras/<name>`. In the app, add that person, attach `<name>`, then tap their voice. A raw PEFT folder is not loaded onto Qwen3-ASR. An older folder at Documents/`grandpa-lora` still appears in the list, under that name. Do not rewrite the live tail.

## Screen

Dark charcoal (`#141619`) is the default. Light warm paper is one tap away. Each person has a color. A line's solid text is Qwen3-ASR. The dotted text is Paraformer and can still change. Overlap is labeled 同时说话 when Sortformer has two slots at once. If someone scrolls up to reread, auto-scroll stops and **回到最新** appears. **暂停** holds the phone screen without stopping the microphone.

Tap a name to answer “这句话是谁说的？” **人** is where you add someone and attach their model. The model button on a row lists folders found in Documents/`loras`.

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
git tag v1.2.4
git push origin v1.2.4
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
