#!/usr/bin/env python3
"""Evaluate a Qwen3 d-OPD checkpoint or AR reference on GSM8K."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
from dataclasses import dataclass
from datetime import timedelta
from importlib.metadata import version
from pathlib import Path
from urllib.request import urlopen


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(__file__).resolve().with_name("dopd50_data")
DEFAULT_SAMPLE = DATA_DIR / "test-seed42-n200.jsonl"
MANIFEST = DATA_DIR / "test-seed42-n200.manifest.json"
SAMPLE_SHA256 = "9b397825208d0033cebe67b27e15120e6bf8e17098b37091da1c649c5d709502"
CHECKPOINT_TOKENS = (256, 1024)
MAX_NEW_TOKENS = CHECKPOINT_TOKENS[-1]
MASK_TOKEN_ID = 151669
EOS_TOKEN_ID = 151645
PROMPT_SUFFIX = r"Please reason step by step, and put your final answer within \boxed{}."
EMPTY_THINK = re.compile(r"<think>\s*</think>\s*\Z")
BOX_OPEN = re.compile(r"\\boxed\s*\{")
LEGACY_FLAT_BOX = re.compile(r"\\boxed\{([^{}]*)\}")
GROUPED_NUMBER = re.compile(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?\Z")


def read_sample(sample: Path, limit: int | None) -> tuple[list[dict], dict]:
    """Verify byte identity and ordered IDs before choosing the smoke subset."""
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    data = sample.read_bytes()
    if (
        manifest["sample_sha256"] != SAMPLE_SHA256
        or hashlib.sha256(data).hexdigest() != SAMPLE_SHA256
    ):
        raise ValueError(f"Expected the pinned GSM8K SHA-256 {SAMPLE_SHA256}: {sample}")
    rows = [json.loads(line) for line in data.decode("utf-8").splitlines()]
    doc_ids = [row["doc_id"] for row in rows]
    if (
        doc_ids != manifest["doc_ids"]
        or len(doc_ids) != 200
        or len(set(doc_ids)) != 200
        or manifest["sample_size"] != 200
    ):
        raise ValueError(f"GSM8K sample IDs do not match the pinned manifest: {sample}")
    return limit_rows(rows, limit), manifest


def limit_rows(rows: list[dict], limit: int | None) -> list[dict]:
    if limit is not None and not 1 <= limit <= len(rows):
        raise ValueError(f"--limit must be in [1, {len(rows)}]")
    return rows[:limit]


def read_full_test(source: Path | None, limit: int | None) -> tuple[list[dict], dict]:
    """Load the same pinned upstream test split used to select the fixed sample."""
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if source is None:
        try:
            with urlopen(manifest["source_url"], timeout=60) as response:
                data = response.read()
        except OSError as error:
            raise RuntimeError("Download the pinned GSM8K test JSONL and pass --gsm8k-source") from error
    else:
        data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest["source_sha256"]:
        raise ValueError(f"Expected the pinned full GSM8K SHA-256 {manifest['source_sha256']}")
    rows = []
    for doc_id, line in enumerate(data.decode("utf-8").splitlines()):
        row = json.loads(line)
        solution, separator, gold = row["answer"].rpartition("#### ")
        if not separator or not solution.strip() or not gold.strip():
            raise ValueError(f"Missing GSM8K gold answer for doc {doc_id}")
        rows.append({"doc_id": doc_id, "question": row["question"], "gold": gold.strip()})
    if len(rows) != manifest["source_size"]:
        raise ValueError(f"Expected {manifest['source_size']} GSM8K test records, got {len(rows)}")
    return limit_rows(rows, limit), manifest


def read_dataset(args) -> tuple[list[dict], dict]:
    if args.dataset == "fixed200":
        rows, manifest = read_sample(args.sample or DEFAULT_SAMPLE, args.limit)
        sample_sha, available = manifest["sample_sha256"], manifest["sample_size"]
    else:
        rows, manifest = read_full_test(args.gsm8k_source, args.limit)
        sample_sha, available = manifest["source_sha256"], manifest["source_size"]
    return rows, {
        "dataset": args.dataset,
        "split": manifest["split"],
        "sample_sha256": sample_sha,
        "sample_source_revision": manifest["source_revision"],
        "source_sha256": manifest["source_sha256"],
        "source_url": manifest["source_url"],
        "available_doc_count": available,
        "limit": args.limit,
    }


@dataclass(frozen=True)
class Box:
    value: str
    end: int


def complete_boxes(text: str) -> list[Box]:
    """Find complete boxed expressions in output order, including nested braces."""
    boxes = []
    for match in BOX_OPEN.finditer(text):
        depth = 1
        escaped = False
        for index in range(match.end(), len(text)):
            char = text[index]
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    boxes.append(Box(text[match.end() : index].strip(), index + 1))
                    break
    # In a nested box the enclosing box completes last.
    return sorted(boxes, key=lambda box: box.end)


class BoxedScorer:
    """Score the last complete box with math_verify, with no string fallback."""

    def __init__(self) -> None:
        from math_verify import LatexExtractionConfig, parse, verify

        self.parse = parse
        self.verify = verify
        self.config = (LatexExtractionConfig(),)

    def parse_value(self, value: str) -> list:
        if not value:
            return []
        if GROUPED_NUMBER.fullmatch(value):
            value = value.replace(",", "")
        return self.parse(
            rf"\boxed{{{value}}}",
            extraction_config=self.config,
            fallback_mode="no_fallback",
        )

    def score(self, text: str, gold: str, target: list) -> dict:
        boxes = complete_boxes(text)
        first = boxes[0].value if boxes else None
        last = boxes[-1].value if boxes else None
        first_parsed = self.parse_value(first) if first is not None else []
        last_parsed = (
            first_parsed
            if last == first
            else self.parse_value(last)
            if last is not None
            else []
        )
        first_correct = bool(first_parsed and self.verify(target, first_parsed))
        correct = bool(last_parsed and self.verify(target, last_parsed))
        changed = None
        if len(boxes) > 1 and first_parsed and last_parsed:
            changed = first != last and not (
                self.verify(first_parsed, last_parsed)
                and self.verify(last_parsed, first_parsed)
            )
        legacy = LEGACY_FLAT_BOX.search(text)
        return {
            "complete_boxes": len(boxes),
            "first_box": first,
            "last_box": last,
            "valid_final_answer": bool(last_parsed),
            "correct": correct,
            "first_correct": first_correct,
            "first_last_text_changed": len(boxes) > 1 and first != last,
            "first_last_value_changed": changed,
            "first_correct_last_wrong": first_correct and not correct,
            "first_wrong_last_correct": len(boxes) > 1 and not first_correct and correct,
            "legacy_first_flat_boxed_em": bool(legacy and legacy[1].strip() == gold.strip()),
        }


def decode_tokens(tokenizer, token_ids: list[int], *, skip_special_tokens: bool = True) -> str:
    return tokenizer.decode(
        token_ids,
        skip_special_tokens=skip_special_tokens,
        clean_up_tokenization_spaces=False,
    )


def first_box_completion(tokenizer, ids: list[int], text: str) -> int | None:
    """Count original tokens through the first complete box, including its brace."""
    if not complete_boxes(text):
        return None
    lo, hi = 1, len(ids)
    # Qwen3 byte-level decoding without whitespace cleanup preserves a closed box.
    while lo < hi:
        mid = (lo + hi) // 2
        if complete_boxes(decode_tokens(tokenizer, ids[:mid])):
            hi = mid
        else:
            lo = mid + 1
    return lo


def score_response(
    tokenizer,
    scorer: BoxedScorer,
    gold: str,
    target: list,
    ids: list[int],
    first_eos_at: int | None,
    budgets: tuple[int, ...] = CHECKPOINT_TOKENS,
) -> dict:
    checkpoints = {}
    for budget in budgets:
        seen_eos = first_eos_at is not None and first_eos_at < budget
        visible = ids[: first_eos_at if seen_eos else budget]
        text = decode_tokens(tokenizer, visible)
        text_with_specials = decode_tokens(
            tokenizer, visible, skip_special_tokens=False
        )
        first_box_at = first_box_completion(tokenizer, visible, text)
        checkpoints[str(budget)] = {
            **scorer.score(text, gold, target),
            "normal_end": seen_eos,
            "termination": "eos" if seen_eos else "length",
            "generated_tokens": min(budget, len(ids)),
            "tokens_before_eos": len(visible),
            "think_open_count": text_with_specials.count("<think>"),
            "think_close_count": text_with_specials.count("</think>"),
            "first_complete_box_at_token": first_box_at,
            "post_first_box_tokens": len(visible) - first_box_at
            if first_box_at is not None
            else None,
            "text": text,
        }
    return checkpoints


def choose_device(torch, requested: str, local_rank: int):
    if requested in {"auto", "npu"}:
        try:
            import torch_npu  # noqa: F401
        except ModuleNotFoundError as exc:
            if requested == "npu" or exc.name != "torch_npu":
                raise
        if hasattr(torch, "npu") and torch.npu.is_available():
            torch.npu.set_device(local_rank)
            return torch.device(f"npu:{local_rank}")
    if requested in {"auto", "cuda"} and torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        return torch.device(f"cuda:{local_rank}")
    if requested not in {"auto", "cpu"}:
        raise RuntimeError(f"Requested device is unavailable: {requested}")
    return torch.device("cpu")


def load_model(args, torch, device):
    from transformers import AutoTokenizer, GenerationConfig, Qwen3Config, Qwen3ForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(
        str(args.tokenizer or args.model),
        trust_remote_code=False,
        local_files_only=True,
    )
    eos_id = tokenizer.eos_token_id
    if eos_id != EOS_TOKEN_ID:
        raise ValueError(f"Expected tokenizer EOS ID {EOS_TOKEN_ID}, got {eos_id!r}")
    render_prompt(tokenizer, "What is 1 + 1?")
    config_data = json.loads((args.model / "config.json").read_text(encoding="utf-8"))
    if config_data.get("model_type") not in {"qwen3", "a2d-qwen3"}:
        raise ValueError(
            f"Expected a Qwen3 checkpoint, got {config_data.get('model_type')!r}"
        )
    config_data["model_type"] = "qwen3"
    config_data["architectures"] = ["Qwen3ForCausalLM"]
    config_data.pop("auto_map", None)
    config = Qwen3Config.from_dict(config_data)
    model, info = Qwen3ForCausalLM.from_pretrained(
        str(args.model),
        config=config,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": str(device)},
        attn_implementation="eager",
        output_loading_info=True,
    )
    loading_errors = {
        key: info[key]
        for key in (
            "missing_keys",
            "unexpected_keys",
            "mismatched_keys",
            "conversion_errors",
            "error_msgs",
        )
        if info.get(key)
    }
    if loading_errors:
        raise RuntimeError(f"Checkpoint loading was incomplete: {loading_errors}")
    if model.config.tie_word_embeddings:
        embedding = model.get_input_embeddings().weight
        lm_head = model.get_output_embeddings().weight
        # A DCP export can materialize both keys of a tied parameter. HF 5.2
        # preserves both keys at load time, while HFLM explicitly re-ties them.
        if lm_head is not embedding:
            if not torch.equal(lm_head, embedding):
                raise ValueError(
                    "Checkpoint config ties lm_head to input embeddings, "
                    "but the loaded weights disagree"
                )
            model.tie_weights()
    model.eval()
    if args.mode == "ar":
        pad_id = tokenizer.pad_token_id
        generation_config = GenerationConfig(
            max_new_tokens=args.score_budgets[-1],
            eos_token_id=eos_id,
            pad_token_id=pad_id if pad_id is not None else eos_id,
            do_sample=False,
            num_beams=1,
            use_cache=True,
        )
        # Transformers 5.2 fills unset call-time settings from the model's
        # generation_config. Replace the checkpoint defaults as well.
        model.generation_config = generation_config
        return model, tokenizer, generation_config

    # torchrun already assigns a full model to each worker. HFLM's existing-model
    # constructor avoids starting a second distributed launcher.
    sys.path.insert(0, str(REPO_ROOT))
    from lm_eval.models.hf_dopd import HFDOPDLM

    decoder = HFDOPDLM(
        pretrained=model,
        tokenizer=tokenizer,
        backend="causal",
        block_alignment=args.block_alignment,
        block_length=4,
        denoising_steps_per_block=4,
        mask_token_id=MASK_TOKEN_ID,
        diffusion_temperature=0.0,
        top_k=1,
        top_p=1.0,
        enable_thinking=False,
    )
    return decoder, tokenizer, None


def render_prompt(tokenizer, question: str) -> tuple[str, list[int]]:
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": f"{question}\n{PROMPT_SUFFIX}"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if not EMPTY_THINK.search(text):
        raise ValueError("Qwen3 chat template did not end with an empty <think> block")
    return text, tokenizer.encode(text, add_special_tokens=False)


def generate(args, torch, model, generation_config, device, prompt_ids, eos_id):
    max_new_tokens = args.score_budgets[-1]
    context = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        if args.mode == "ar":
            output = model.generate(
                input_ids=context,
                attention_mask=torch.ones_like(context),
                generation_config=generation_config,
                synced_gpus=False,
            )
        else:
            output = model._generate_one(
                context, max_new_tokens=max_new_tokens, temperature=0.0, record_trace=True
            )
    output_ids = output[0].tolist()
    if output_ids[: len(prompt_ids)] != prompt_ids:
        raise RuntimeError("Decoder modified the prompt")
    response = output_ids[len(prompt_ids) :]
    first_eos = response.index(eos_id) if eos_id in response else None
    stop_reason = "eos" if first_eos is not None else "length"
    expected_len = first_eos + 1 if first_eos is not None else max_new_tokens
    if len(response) != expected_len or len(response) > max_new_tokens:
        raise RuntimeError("Decoder response does not match its EOS or budget")
    trace = {
        "raw_response_ids": response,
        "first_eos_at": first_eos,
        "stop_reason": stop_reason,
    }
    if args.mode == "diffusion":
        trace = dict(model.last_decode_trace)
        if (
            trace["raw_response_ids"][: len(response)] != response
            or trace["first_eos_at"] != first_eos
            or trace["stop_reason"] != stop_reason
        ):
            raise RuntimeError("DOPD trace and returned response disagree")
    return response, trace


def write_atomic(path: Path, items, *, json_lines: bool) -> None:
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temp.open("x", encoding="utf-8", newline="\n") as handle:
        if json_lines:
            for row in items:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        else:
            json.dump(items, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
    os.replace(temp, path)


def collect_ranks(output: Path, rows: list[dict], world_size: int) -> list[dict]:
    collected = []
    for rank in range(world_size):
        path = output / f"rank_{rank:04d}.jsonl"
        records = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
        ]
        expected_ids = [row["doc_id"] for row in rows[rank::world_size]]
        if [row["doc_id"] for row in records] != expected_ids or any(
            row["rank"] != rank for row in records
        ):
            raise ValueError(f"Unexpected, duplicate, or missing document IDs in {path}")
        collected.extend(records)
    return sorted(collected, key=lambda row: row["doc_id"])


def summarize(rows: list[dict], budgets: tuple[int, ...] = CHECKPOINT_TOKENS) -> dict:
    summary = {}
    for budget in budgets:
        scores = [row["scores"][str(budget)] for row in rows]
        n = len(scores)
        correct = sum(score["correct"] for score in scores)
        valid = sum(score["valid_final_answer"] for score in scores)
        normal = sum(score["normal_end"] for score in scores)
        normal_correct = sum(score["correct"] and score["normal_end"] for score in scores)
        boxed = sum(score["complete_boxes"] > 0 for score in scores)
        legacy = sum(score["legacy_first_flat_boxed_em"] for score in scores)
        first_box = [
            score["first_complete_box_at_token"]
            for score in scores
            if score["first_complete_box_at_token"] is not None
        ]
        post_box = [
            score["post_first_box_tokens"]
            for score in scores
            if score["post_first_box_tokens"] is not None
        ]
        summary[str(budget)] = {
            "n": n,
            "correct_count": correct,
            "accuracy": correct / n,
            "complete_box_count": boxed,
            "complete_box_rate": boxed / n,
            "valid_final_answer_count": valid,
            "valid_final_answer_rate": valid / n,
            "conditional_accuracy_given_valid_final_answer": correct / valid if valid else None,
            "normal_end_count": normal,
            "normal_end_rate": normal / n,
            "normal_end_correct_count": normal_correct,
            "conditional_accuracy_given_normal_end": (
                normal_correct / normal if normal else None
            ),
            "length_end_count": n - normal,
            "think_open_count": sum(score["think_open_count"] for score in scores),
            "think_close_count": sum(score["think_close_count"] for score in scores),
            "legacy_first_flat_boxed_correct_count": legacy,
            "legacy_first_flat_boxed_em": legacy / n,
            "generated_tokens_median": statistics.median(
                score["generated_tokens"] for score in scores
            ),
            "first_complete_box_at_token_median": statistics.median(first_box) if first_box else None,
            "post_first_box_tokens_median": statistics.median(post_box) if post_box else None,
            "multiple_box_count": sum(score["complete_boxes"] > 1 for score in scores),
            "first_last_text_changed_count": sum(
                score["first_last_text_changed"] for score in scores
            ),
            "first_last_values_comparable_count": sum(
                score["first_last_value_changed"] is not None for score in scores
            ),
            "first_last_value_changed_count": sum(
                score["first_last_value_changed"] is True for score in scores
            ),
            "first_correct_last_wrong_count": sum(
                score["first_correct_last_wrong"] for score in scores
            ),
            "first_wrong_last_correct_count": sum(
                score["first_wrong_last_correct"] for score in scores
            ),
        }
    return summary


def prepare_evaluation(args) -> tuple[list[dict], dict]:
    rows, provenance = read_dataset(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        raise ValueError(f"Output directory must be empty: {args.output_dir}")
    with (args.output_dir / ".run-in-progress").open("x", encoding="utf-8") as lock:
        lock.write(str(os.getpid()) + "\n")
    return rows, provenance


def run(args) -> None:
    import torch
    import torch.distributed as dist

    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    device = choose_device(torch, args.device, local_rank)
    if world_size > 1:
        # Synchronize small CPU metadata only; model inference is rank-local.
        dist.init_process_group(backend="gloo", timeout=timedelta(hours=4))
    try:
        if world_size == 1:
            rows, provenance = prepare_evaluation(args)
        else:
            payload = [None]
            if rank == 0:
                try:
                    payload[0] = (prepare_evaluation(args), None)
                except Exception as error:
                    payload[0] = (None, f"{type(error).__name__}: {error}")
            dist.broadcast_object_list(payload, src=0)
            dataset, error = payload[0]
            if error is not None:
                raise RuntimeError(error)
            rows, provenance = dataset

        scorer = BoxedScorer()
        rank_rows = rows[rank::world_size]
        output = []
        eos_id = None
        if rank_rows:
            model, tokenizer, generation_config = load_model(args, torch, device)
            eos_id = tokenizer.eos_token_id
            for row in rank_rows:
                gold = row["gold"]
                target = scorer.parse_value(gold)
                if not target:
                    raise ValueError(f"Math-Verify could not parse gold for doc {row['doc_id']}")
                prompt, prompt_ids = render_prompt(tokenizer, row["question"])
                response, trace = generate(
                    args, torch, model, generation_config, device, prompt_ids, eos_id
                )
                scores = score_response(
                    tokenizer, scorer, gold, target, response, trace["first_eos_at"], args.score_budgets
                )
                output.append(
                    {
                        "rank": rank,
                        **row,
                        "rendered_prompt": prompt,
                        "prompt_ids": prompt_ids,
                        "prompt_sha256": hashlib.sha256(
                            json.dumps(prompt_ids, separators=(",", ":")).encode("ascii")
                        ).hexdigest(),
                        "response_ids": response,
                        **trace,
                        "raw_response_text": decode_tokens(
                            tokenizer, trace["raw_response_ids"], skip_special_tokens=False
                        ),
                        "correct_at_256": scores.get("256", {}).get("correct"),
                        "correct_total": scores[str(args.score_budgets[-1])]["correct"],
                        "scores": scores,
                    }
                )
                print(
                    f"rank={rank} doc_id={row['doc_id']} generated={len(response)} "
                    f"stop={trace['stop_reason']}",
                    flush=True,
                )
        write_atomic(args.output_dir / f"rank_{rank:04d}.jsonl", output, json_lines=True)
        if world_size > 1:
            dist.barrier()
        if rank == 0:
            collected = collect_ranks(args.output_dir, rows, world_size)
            summary = {
                **provenance,
                "mode": args.mode,
                "block_alignment": (
                    args.block_alignment if args.mode == "diffusion" else None
                ),
                "model": str(args.model),
                "tokenizer": str(args.tokenizer or args.model),
                "model_config_sha256": hashlib.sha256(
                    (args.model / "config.json").read_bytes()
                ).hexdigest(),
                "doc_ids": [row["doc_id"] for row in collected],
                "world_size": world_size,
                "dtype": "bfloat16",
                "device_type": device.type,
                "eos_token_id": eos_id,
                "enable_thinking": False,
                "prompt_suffix": PROMPT_SUFFIX,
                "max_new_tokens": args.score_budgets[-1],
                "score_budgets": args.score_budgets,
                "scorer": "last_complete_box_math_verify",
                "math_verify_version": version("math-verify"),
                "transformers_version": version("transformers"),
                "torch_version": torch.__version__,
                "metrics": summarize(collected, args.score_budgets),
            }
            write_atomic(args.output_dir / "samples.jsonl", collected, json_lines=True)
            write_atomic(args.output_dir / "summary.json", summary, json_lines=False)
            (args.output_dir / ".run-in-progress").unlink()
            print(json.dumps(summary["metrics"], indent=2), flush=True)
    finally:
        if world_size > 1:
            dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument(
        "--tokenizer", type=Path, help="Common local tokenizer (default: model directory)"
    )
    parser.add_argument("--mode", choices=("ar", "diffusion"))
    parser.add_argument("--block-alignment", choices=("response", "prompt"), default="response")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dataset", choices=("fixed200", "full"), default="fixed200")
    parser.add_argument("--sample", type=Path, help="Byte-identical copy of the fixed 200-item JSONL")
    parser.add_argument("--gsm8k-source", type=Path, help="Local copy of the pinned full GSM8K test JSONL")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N records of the selected dataset")
    parser.add_argument(
        "--score-budgets", nargs="+", type=int, default=CHECKPOINT_TOKENS,
        help="Increasing prefix lengths; the last value is the generation limit (default: 256 1024)",
    )
    parser.add_argument("--device", choices=("auto", "npu", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Check sample SHA and IDs without loading ML dependencies",
    )
    args = parser.parse_args()
    args.score_budgets = tuple(args.score_budgets)
    if args.score_budgets[0] < 1 or any(
        left >= right for left, right in zip(args.score_budgets, args.score_budgets[1:])
    ):
        parser.error("--score-budgets must contain strictly increasing positive integers")
    if args.sample is not None and args.dataset != "fixed200":
        parser.error("--sample requires --dataset fixed200")
    if args.gsm8k_source is not None and args.dataset != "full":
        parser.error("--gsm8k-source requires --dataset full")
    if args.validate_only:
        rows, provenance = read_dataset(args)
        print(json.dumps({
            **provenance,
            "doc_ids": [row["doc_id"] for row in rows],
            "score_budgets": args.score_budgets,
        }))
        return
    if args.model is None or args.mode is None or args.output_dir is None:
        parser.error("--model, --mode, and --output-dir are required for generation")
    args.model = args.model.resolve(strict=True)
    if args.tokenizer is not None:
        args.tokenizer = args.tokenizer.resolve(strict=True)
    args.output_dir = args.output_dir.resolve()
    run(args)


if __name__ == "__main__":
    main()
