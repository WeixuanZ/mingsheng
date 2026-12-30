"""Optional personal LoRA for one hard-to-understand voice.

FP16/BF16 plain LoRA (r=16, alpha=32). Not 4-bit QLoRA.
Targets encoder attention and the feed-forward layers.
Base is BELLE-2/Belle-whisper-large-v3-turbo-zh.
Do not train this into Qwen3-ASR. Everyone else stays on Qwen3-ASR.
After training, merge the adapter and export MLX weights to Documents/grandpa-lora.
Sortformer separates the voices. Once that track is tapped as Grandpa, his audio goes to this model.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class GrandpaLoRAConfig:
    base_model: str = "BELLE-2/Belle-whisper-large-v3-turbo-zh"
    precision: str = "fp16"  # Never 4-bit QLoRA at 0.8B-1.7B scale
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2")
    learning_rate: float = 1e-4
    max_steps: int = 120
    eval_split_ratio: float = 0.15


def validate_dataset_dir(dataset_dir: Path) -> list[dict[str, str]]:
    manifest = dataset_dir / "manifest.jsonl"
    if not manifest.exists():
        raise FileNotFoundError(
            f"Missing {manifest}. Expected JSONL lines with {{\"audio\": \"clip.wav\", \"text\": \"...\"}}."
        )
    records: list[dict[str, str]] = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        if "audio" not in item or "text" not in item:
            raise ValueError(f"Invalid manifest entry: {item}")
        records.append({"audio": str(item["audio"]), "text": str(item["text"])})
    if len(records) < 10:
        raise ValueError(
            f"Found only {len(records)} clips; record at least 3-5 minutes (~30+ utterances) of Grandpa's voice."
        )
    return records


def build_training_plan(cfg: GrandpaLoRAConfig, dataset_dir: Path, output_dir: Path) -> dict[str, object]:
    return {
        "base_model": cfg.base_model,
        "precision": cfg.precision,
        "lora": {
            "r": cfg.lora_r,
            "alpha": cfg.lora_alpha,
            "dropout": cfg.lora_dropout,
            "target_modules": list(cfg.target_modules),
        },
        "optimization": {
            "learning_rate": cfg.learning_rate,
            "max_steps": cfg.max_steps,
            "eval_split_ratio": cfg.eval_split_ratio,
        },
        "dataset_dir": str(dataset_dir),
        "output_dir": str(output_dir),
        "safety_gate": "Deploy only if held-out Grandpa CER improves and clean family CER does not regress >1.0 pp.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FP16 Encoder+FFN LoRA for Grandpa's voice")
    parser.add_argument("--base-model", default=GrandpaLoRAConfig.base_model)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="Validate manifest and print training plan")
    args = parser.parse_args()

    cfg = GrandpaLoRAConfig(base_model=args.base_model)
    plan = build_training_plan(cfg, args.dataset_dir, args.output_dir)
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return

    records = validate_dataset_dir(args.dataset_dir)
    train(cfg, records, args.dataset_dir, args.output_dir)


def train(cfg: GrandpaLoRAConfig, records: list[dict[str, str]], dataset_dir: Path, output_dir: Path) -> None:
    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
    except ImportError as exc:
        raise SystemExit(
            "Training needs torch, transformers, and peft. Nothing was saved. " + str(exc)
        ) from exc

    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        raise SystemExit(
            "This LoRA trains in FP16 on CUDA. Metal cannot do that backward pass. Nothing was saved."
        )

    processor = WhisperProcessor.from_pretrained(cfg.base_model)
    model = WhisperForConditionalGeneration.from_pretrained(cfg.base_model, torch_dtype=torch.float16)
    model.config.use_cache = False
    # Encoder only. The same projection names also exist in the decoder, and those stay frozen.
    lora = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=r".*\.encoder\..*\.(q_proj|k_proj|v_proj|out_proj|fc1|fc2)$",
        bias="none",
    )
    model = get_peft_model(model, lora).to(device)

    split = max(1, int(len(records) * (1.0 - cfg.eval_split_ratio)))
    train_rows, held_out = records[:split], records[split:]
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=cfg.learning_rate)
    model.train()
    step = 0
    while step < cfg.max_steps:
        for row in train_rows:
            if step >= cfg.max_steps:
                break
            loss = _loss(model, processor, dataset_dir / row["audio"], row["text"], device)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            step += 1

    model.eval()
    errors = 0
    total = 0
    with torch.no_grad():
        for row in held_out:
            hypothesis = _decode(model, processor, dataset_dir / row["audio"], device)
            errors += _cer(hypothesis, row["text"])
            total += max(1, len(row["text"]))
    held_out_cer = errors / total if held_out else None

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    (output_dir / "metrics.json").write_text(
        json.dumps({"held_out_cer": held_out_cer, "steps": cfg.max_steps}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"output_dir": str(output_dir), "held_out_cer": held_out_cer, "format": "peft-adapter"}, ensure_ascii=False))
    print("Saved a PyTorch adapter. The phone does not load this folder. Merge it and export MLX weights to Documents/grandpa-lora.")


def _read_wav(path: Path) -> list[float]:
    import wave

    with wave.open(str(path), "rb") as handle:
        if handle.getnchannels() != 1 or handle.getsampwidth() != 2 or handle.getframerate() != 16_000:
            raise SystemExit(f"{path} must be 16 kHz mono 16-bit PCM.")
        frames = handle.readframes(handle.getnframes())
    return [int.from_bytes(frames[i : i + 2], "little", signed=True) / 32768.0 for i in range(0, len(frames), 2)]


def _loss(model, processor, audio_path: Path, text: str, device) -> object:
    import torch

    audio = _read_wav(audio_path)
    features = processor(audio, sampling_rate=16_000, return_tensors="pt").input_features
    labels = _whisper_labels(processor, text)
    return model(
        input_features=features.to(device=device, dtype=torch.float16),
        labels=labels.to(device),
    ).loss


def _whisper_labels(processor, text: str):
    """Decoder ids: start-of-transcript, language, task, no-timestamps, text, end."""
    import torch

    tokenizer = processor.tokenizer
    start = tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
    prompt = processor.get_decoder_prompt_ids(language="zh", task="transcribe")
    ids = [start]
    ids.extend(token for _, token in prompt)
    ids.extend(tokenizer(text, add_special_tokens=False).input_ids)
    eos = tokenizer.eos_token_id
    if not ids or ids[-1] != eos:
        ids.append(eos)
    return torch.tensor([ids], dtype=torch.long)


def _decode(model, processor, audio_path: Path, device) -> str:
    import torch

    audio = _read_wav(audio_path)
    features = processor(audio, sampling_rate=16_000, return_tensors="pt").input_features
    ids = model.generate(features.to(device=device, dtype=torch.float16), language="zh", task="transcribe")
    return processor.tokenizer.batch_decode(ids, skip_special_tokens=True)[0]


def _cer(hypothesis: str, reference: str) -> int:
    # Levenshtein distance on characters.
    prev = list(range(len(reference) + 1))
    for i, left in enumerate(hypothesis, start=1):
        curr = [i]
        for j, right in enumerate(reference, start=1):
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + (left != right)))
        prev = curr
    return prev[-1]


if __name__ == "__main__":
    main()
