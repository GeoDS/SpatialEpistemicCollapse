"""
Qwen3-VL 8B QLoRA fine-tuning for Seattle geolocation (local / low-VRAM testing).

Uses Unsloth FastVisionModel for 2x faster training and lower VRAM (QLoRA: 4-bit + LoRA).
Model: unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit. Falls back to transformers+PEFT if Unsloth unavailable.
Checks GPU memory at startup and suggests max_length / batch_size.

Usage:
  python train_qwen3vl_8b_seattle.py
  python train_qwen3vl_8b_seattle.py --project_root H:/SFTGeoLoca --max_length 2048

Defaults: epochs=3, max_length=2048 (safer for <16 GB VRAM). Run from project root or set --project_root.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

# Patch torch.compile before importing Unsloth (avoids nx-loopback / networkx SyntaxError on Windows)
def _no_op_compile(*args, **kwargs):
    def decorator(fn):
        return fn
    if args and callable(args[0]):
        return args[0]
    return decorator
torch.compile = _no_op_compile

from PIL import Image
from torch.utils.data import Dataset
from transformers import AutoProcessor, TrainingArguments, Trainer
from transformers import (
    BitsAndBytesConfig,
    Qwen3VLForConditionalGeneration,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# Prefer Unsloth for Qwen3-VL (2x faster, lower VRAM); import after torch.compile patch
try:
    from unsloth import FastVisionModel
    _UNSLOTH_AVAILABLE = True
except ImportError:
    FastVisionModel = None
    _UNSLOTH_AVAILABLE = False

try:
    from qwen_vl_utils import process_vision_info
except ImportError:
    process_vision_info = None

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

# 8B model IDs
MODEL_ID_8B = "unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit"
PROCESSOR_ID_8B = "Qwen/Qwen3-VL-8B-Instruct"


def check_gpu_memory(max_length: int, batch_size: int) -> None:
    """Log GPU memory (total, allocated, reserved) and suggest settings for 8B 4-bit."""
    if not torch.cuda.is_available():
        logger.warning("CUDA not available; training will be slow or fail on CPU.")
        return
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        total_gb = props.total_memory / (1024**3)
        # After any prior use:
        allocated = torch.cuda.memory_allocated(i) / (1024**3)
        reserved = torch.cuda.memory_reserved(i) / (1024**3)
        logger.info(
            "GPU %s: %s | total %.2f GB | allocated %.2f GB | reserved %.2f GB",
            i, props.name, total_gb, allocated, reserved,
        )
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    # 8B 4-bit + LoRA + grad checkpoint: ~6–10 GB base + activations (scale with seq len)
    if total_gb < 8:
        logger.warning(
            "GPU has < 8 GB VRAM. Risk of OOM. Use --max_length 1024 --batch_size 1 and close other GPU apps."
        )
    elif total_gb < 12:
        logger.info(
            "GPU has < 12 GB VRAM. Recommended: --max_length 2048 (or 1024), --batch_size 1."
        )
    elif total_gb < 16:
        logger.info(
            "GPU has < 16 GB VRAM. max_length=%s batch_size=%s should be fine; reduce if OOM.",
            max_length, batch_size,
        )
    else:
        logger.info(
            "GPU has >= 16 GB VRAM. You can try --max_length 4096 or larger batch_size."
        )


def parse_args():
    p = argparse.ArgumentParser(description="Qwen3-VL 8B Seattle SFT (local / low-VRAM)")
    p.add_argument("--project_root", type=Path, default=None, help="Project root (contains train.jsonl, gsv_seattle_bbox/)")
    p.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    p.add_argument("--max_length", type=int, default=2048, help="Max sequence length (tokens); reduce to 1024 if OOM")
    p.add_argument("--batch_size", type=int, default=1, help="Per-device train batch size")
    p.add_argument("--gradient_accumulation_steps", type=int, default=8, help="Gradient accumulation steps")
    p.add_argument("--save_steps", type=int, default=200, help="Save checkpoint every N steps")
    p.add_argument("--eval_steps", type=int, default=200, help="Evaluate every N steps (if val.jsonl exists)")
    p.add_argument("--logging_steps", type=int, default=10, help="Log every N steps")
    p.add_argument("--output_dir", type=Path, default=None, help="Output dir (default: project_root/qwen3vl_8b_seattle_sft_output)")
    p.add_argument("--no_lora", action="store_true", help="Disable LoRA (full fine-tune, more VRAM)")
    p.add_argument("--no_unsloth", action="store_true", help="Use transformers+PEFT instead of Unsloth FastVisionModel")
    p.add_argument("--eval_only", type=Path, default=None, help="Only run Haversine eval: path to saved model dir")
    p.add_argument("--eval_data", type=Path, default=None, help="JSONL for eval (default: val.jsonl or test.jsonl)")
    p.add_argument("--max_eval_samples", type=int, default=None, help="Cap number of eval samples")
    p.add_argument("--no_gpu_check", action="store_true", help="Skip GPU memory check and suggestions")
    return p.parse_args()


def resolve_project_root(given: Path | None) -> Path:
    if given is not None and given.exists():
        return given.resolve()
    root = Path(".").resolve()
    if (root / "train.jsonl").exists():
        return root
    if (root.parent / "train.jsonl").exists():
        return root.parent
    return root


def load_jsonl(path: Path) -> list[dict]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    return data


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Haversine distance in km between two (lat, lon) points."""
    R = 6371.0  # Earth radius km
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


def parse_boxed_lat_lon(text: str) -> tuple[float | None, float | None]:
    """Extract Latitude and Longitude from \\boxed{Latitude: x, Longitude: y} in text."""
    if not text:
        return None, None
    m = re.search(
        r"\\?boxed\s*\{\s*Latitude:\s*(-?\d+\.?\d*)\s*,\s*Longitude:\s*(-?\d+\.?\d*)",
        text,
        re.IGNORECASE,
    )
    if m:
        try:
            return float(m.group(1)), float(m.group(2))
        except ValueError:
            pass
    lat_m = re.search(r"Latitude:\s*(-?\d+\.?\d*)", text, re.IGNORECASE)
    lon_m = re.search(r"Longitude:\s*(-?\d+\.?\d*)", text, re.IGNORECASE)
    lat = float(lat_m.group(1)) if lat_m else None
    lon = float(lon_m.group(1)) if lon_m else None
    return lat, lon


@dataclass
class VLDataCollator:
    processor: Any
    max_length: int = 2048

    def __call__(self, features: list[dict]) -> dict:
        if not features:
            return {}
        batch = {}
        batch["input_ids"] = torch.nn.utils.rnn.pad_sequence(
            [f["input_ids"] for f in features],
            batch_first=True,
            padding_value=self.processor.tokenizer.pad_token_id,
        )
        batch["attention_mask"] = torch.nn.utils.rnn.pad_sequence(
            [f["attention_mask"] for f in features],
            batch_first=True,
            padding_value=0,
        )
        batch["labels"] = torch.nn.utils.rnn.pad_sequence(
            [f["labels"] for f in features],
            batch_first=True,
            padding_value=-100,
        )
        if "pixel_values" in features[0] and features[0]["pixel_values"] is not None:
            batch["pixel_values"] = torch.stack([f["pixel_values"] for f in features])
        if "image_grid_thw" in features[0] and features[0]["image_grid_thw"] is not None:
            grids = [f["image_grid_thw"].unsqueeze(0) if f["image_grid_thw"].dim() == 1 else f["image_grid_thw"] for f in features]
            batch["image_grid_thw"] = torch.cat(grids, dim=0)
        return batch


class SeattleVLDataset(Dataset):
    def __init__(self, data: list[dict], processor: Any, image_base: Path, max_length: int):
        self.data = data
        self.processor = processor
        self.image_base = Path(image_base)
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> dict:
        row = self.data[idx]
        instruction = row.get("instruction", "")
        image_path = row.get("input", "")
        output = row.get("output", "")
        full_path = self.image_base / image_path
        if not full_path.exists():
            raise FileNotFoundError(f"Image not found: {full_path}")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": str(full_path)},
                    {"type": "text", "text": instruction},
                ],
            },
            {"role": "assistant", "content": output},
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        if process_vision_info is not None:
            image_inputs, _, _ = process_vision_info([messages])
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                return_tensors="pt",
                padding="max_length",
                max_length=self.max_length,
                truncation=True,
            )
        else:
            inputs = self.processor(
                text=[text],
                images=[Image.open(full_path).convert("RGB")],
                return_tensors="pt",
                padding="max_length",
                max_length=self.max_length,
                truncation=True,
            )
        input_ids = inputs["input_ids"].squeeze(0)
        attention_mask = inputs.get("attention_mask", torch.ones_like(input_ids)).squeeze(0)
        pixel_values = inputs.get("pixel_values")
        if pixel_values is not None:
            pixel_values = pixel_values.squeeze(0)
        # Qwen3-VL vision encoder requires image_grid_thw (T, H, W) per image; model fails with None
        image_grid_thw = inputs.get("image_grid_thw")
        if image_grid_thw is None:
            image_grid_thw = inputs.get("grid_thw")
        if image_grid_thw is not None:
            image_grid_thw = image_grid_thw.squeeze(0).to(input_ids.device)  # [1,3] -> [3]
        else:
            image_grid_thw = torch.tensor([1, 36, 36], dtype=torch.long, device=input_ids.device)
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100
        out: dict = {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
        if pixel_values is not None:
            out["pixel_values"] = pixel_values
        if image_grid_thw is not None:
            out["image_grid_thw"] = image_grid_thw
        return out


def run_haversine_eval(
    model: Any,
    processor: Any,
    data: list[dict],
    image_base: Path,
    max_new_tokens: int = 512,
) -> dict[str, float]:
    """Run inference, parse \\boxed{Latitude, Longitude}, compute Haversine (km). Return metrics."""
    image_base = Path(image_base)
    distances_km: list[float] = []
    num_no_gt = 0
    num_no_pred = 0

    for i, row in enumerate(data):
        instruction = row.get("instruction", "")
        image_path = row.get("input", "")
        output_gt = row.get("output", "")
        full_path = image_base / image_path
        if not full_path.exists():
            logger.warning("Eval skip: image not found %s", full_path)
            continue

        gt_lat, gt_lon = parse_boxed_lat_lon(output_gt)
        if gt_lat is None or gt_lon is None:
            num_no_gt += 1
            continue

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": str(full_path)},
                    {"type": "text", "text": instruction},
                ],
            },
        ]
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        if process_vision_info is not None:
            image_inputs, _, _ = process_vision_info([messages])
            inputs = processor(
                text=[text], images=image_inputs, return_tensors="pt"
            )
        else:
            inputs = processor(
                text=[text],
                images=[Image.open(full_path).convert("RGB")],
                return_tensors="pt",
            )
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=processor.tokenizer.pad_token_id,
            )
        pred_ids = generated[:, inputs["input_ids"].shape[1] :]
        pred_text = processor.batch_decode(
            pred_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        pred_lat, pred_lon = parse_boxed_lat_lon(pred_text)
        if pred_lat is None or pred_lon is None:
            num_no_pred += 1
            continue

        d_km = haversine_km(gt_lat, gt_lon, pred_lat, pred_lon)
        distances_km.append(d_km)

    if not distances_km:
        return {
            "mean_haversine_km": float("nan"),
            "median_haversine_km": float("nan"),
            "pct_within_1km": 0.0,
            "pct_within_5km": 0.0,
            "pct_within_10km": 0.0,
            "num_eval": 0,
            "num_no_gt": num_no_gt,
            "num_no_pred": num_no_pred,
        }

    n = len(distances_km)
    sorted_d = sorted(distances_km)
    median_km = sorted_d[n // 2] if n % 2 else (sorted_d[n // 2 - 1] + sorted_d[n // 2]) / 2
    mean_km = sum(distances_km) / n
    return {
        "mean_haversine_km": mean_km,
        "median_haversine_km": median_km,
        "pct_within_1km": 100.0 * sum(1 for d in distances_km if d <= 1.0) / n,
        "pct_within_5km": 100.0 * sum(1 for d in distances_km if d <= 5.0) / n,
        "pct_within_10km": 100.0 * sum(1 for d in distances_km if d <= 10.0) / n,
        "num_eval": n,
        "num_no_gt": num_no_gt,
        "num_no_pred": num_no_pred,
    }


def main(args: argparse.Namespace | None = None):
    if args is None:
        args = parse_args()
    project_root = resolve_project_root(args.project_root)
    train_jsonl = project_root / "train.jsonl"
    val_jsonl = project_root / "val.jsonl"
    image_base = project_root
    output_dir = args.output_dir or (project_root / "qwen3vl_8b_seattle_sft_output")
    max_length = args.max_length
    num_epochs = args.epochs

    model_id = MODEL_ID_8B
    processor_id = PROCESSOR_ID_8B
    use_lora = not args.no_lora
    lora_r = 32
    lora_alpha = 32

    if not args.no_gpu_check:
        check_gpu_memory(max_length, args.batch_size)

    use_unsloth = _UNSLOTH_AVAILABLE and FastVisionModel is not None and not getattr(args, "no_unsloth", False)
    logger.info("QLoRA: 4-bit base + LoRA (use_lora=%s, use_unsloth=%s)", use_lora, use_unsloth)
    logger.info("Config: model=8B epochs=%s max_length=%s project_root=%s output_dir=%s", num_epochs, max_length, project_root, output_dir)
    if not train_jsonl.exists():
        logger.error("train.jsonl not found at %s", train_jsonl)
        sys.exit(1)

    # Processor: always from Qwen for image+text (dataset uses apply_chat_template + images)
    logger.info("Loading processor from %s ...", processor_id)
    processor = AutoProcessor.from_pretrained(processor_id, trust_remote_code=True)
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id

    if _UNSLOTH_AVAILABLE and FastVisionModel is not None and not args.no_unsloth:
        # Unsloth QLoRA: 2x faster, lower VRAM
        logger.info("Loading 8B model with Unsloth FastVisionModel (QLoRA 4-bit) from %s ...", model_id)
        model, _ = FastVisionModel.from_pretrained(
            model_name=model_id,
            max_seq_length=max_length,
            load_in_4bit=True,
            use_gradient_checkpointing="unsloth",
        )
        if use_lora:
            model = FastVisionModel.get_peft_model(
                model,
                r=lora_r,
                lora_alpha=lora_alpha,
                finetune_vision_layers=True,
                finetune_language_layers=True,
                finetune_attention_modules=True,
                finetune_mlp_modules=True,
                lora_dropout=0,
                bias="none",
                use_rslora=True,
                random_state=3407,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
            logger.info("QLoRA trainable params (Unsloth):")
            model.print_trainable_parameters()
    else:
        if not _UNSLOTH_AVAILABLE:
            logger.warning("Unsloth not installed; using transformers+PEFT. Install with: pip install unsloth")
        # Fallback: transformers 4-bit + PEFT LoRA
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        logger.info("Loading 8B model from %s (QLoRA 4-bit, transformers) ...", model_id)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        model.config.use_cache = False
        model.config.pretraining_tp = 1
        if use_lora:
            model = prepare_model_for_kbit_training(model)
            peft_config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                lora_dropout=0,
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, peft_config)
            logger.info("QLoRA trainable params:")
            model.print_trainable_parameters()

    train_data = load_jsonl(train_jsonl)
    val_data = load_jsonl(val_jsonl) if val_jsonl.exists() else []
    logger.info("Train samples: %s, Val samples: %s", len(train_data), len(val_data))

    train_dataset = SeattleVLDataset(train_data, processor, image_base, max_length)
    eval_dataset = SeattleVLDataset(val_data, processor, image_base, max_length) if val_data else None

    data_collator = VLDataCollator(processor=processor, max_length=max_length)

    logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)
    try:
        import unsloth_zoo.fused_losses.cross_entropy_loss as cross_entropy_loss
        def _safe_chunk_multiplier(vocab_size, target_gb=None):
            if target_gb is None or target_gb <= 0.1:
                target_gb = 4.0
            return (vocab_size * 4 / 1024**3) / target_gb
        cross_entropy_loss._get_chunk_multiplier = _safe_chunk_multiplier
        logger.info("Applied Unsloth loss patch.")
    except Exception:
        pass

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=num_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=True,
        warmup_steps=100,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_strategy="steps" if eval_dataset else "no",
        eval_steps=args.eval_steps,
        learning_rate=2e-5,
        bf16=True,
        optim="paged_adamw_8bit",
        lr_scheduler_type="cosine",
        save_total_limit=3,
        load_best_model_at_end=bool(eval_dataset),
        metric_for_best_model="eval_loss" if eval_dataset else None,
        greater_is_better=False,
        report_to="none",
        remove_unused_columns=False,
        max_grad_norm=1.0,
        weight_decay=0.01,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    logger.info("Starting 8B training (epochs=%s, max_length=%s) ...", num_epochs, max_length)
    trainer.train()

    save_dir = output_dir / "final"
    save_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(save_dir))
    processor.save_pretrained(str(save_dir))
    logger.info("Saved to %s", save_dir)

    if val_data:
        logger.info("Running Haversine eval on val set ...")
        eval_metrics = run_haversine_eval(
            model, processor, val_data, image_base, max_new_tokens=512
        )
        logger.info(
            "Haversine eval: mean=%.3f km, median=%.3f km, "
            "within 1km=%.1f%%, 5km=%.1f%%, 10km=%.1f%% (n=%s)",
            eval_metrics["mean_haversine_km"],
            eval_metrics["median_haversine_km"],
            eval_metrics["pct_within_1km"],
            eval_metrics["pct_within_5km"],
            eval_metrics["pct_within_10km"],
            eval_metrics["num_eval"],
        )
        if eval_metrics.get("num_no_pred") or eval_metrics.get("num_no_gt"):
            logger.info("  (skipped: no_gt=%s, no_pred=%s)", eval_metrics.get("num_no_gt", 0), eval_metrics.get("num_no_pred", 0))
        metrics_path = save_dir / "haversine_eval_metrics.json"
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(eval_metrics, f, indent=2)
        logger.info("Wrote %s", metrics_path)


def run_eval_only(args: argparse.Namespace) -> None:
    """Load saved model and run Haversine eval only."""
    project_root = resolve_project_root(args.project_root)
    image_base = project_root
    eval_path = args.eval_data or project_root / "val.jsonl"
    if not eval_path.exists():
        eval_path = project_root / "test.jsonl"
    if not eval_path.exists():
        logger.error("Eval data not found: %s", eval_path)
        sys.exit(1)
    data = load_jsonl(eval_path)
    if args.max_eval_samples:
        data = data[: args.max_eval_samples]
    logger.info("Loading model and processor from %s ...", args.eval_only)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(args.eval_only), device_map="auto", trust_remote_code=True
    )
    processor = AutoProcessor.from_pretrained(str(args.eval_only), trust_remote_code=True)
    metrics = run_haversine_eval(model, processor, data, image_base, max_new_tokens=512)
    logger.info(
        "Haversine eval: mean=%.3f km, median=%.3f km, "
        "within 1km=%.1f%%, 5km=%.1f%%, 10km=%.1f%% (n=%s)",
        metrics["mean_haversine_km"],
        metrics["median_haversine_km"],
        metrics["pct_within_1km"],
        metrics["pct_within_5km"],
        metrics["pct_within_10km"],
        metrics["num_eval"],
    )
    out_path = Path(args.eval_only) / "haversine_eval_metrics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Wrote %s", out_path)


if __name__ == "__main__":
    args = parse_args()
    if args.eval_only is not None:
        run_eval_only(args)
    else:
        main(args)
