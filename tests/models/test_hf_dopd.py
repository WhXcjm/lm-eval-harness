from types import SimpleNamespace

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from lm_eval.api.registry import get_model
from lm_eval.models.hf_dopd import HFDOPDLM


class _RecordingQwen3(Qwen3ForCausalLM):
    def __init__(self, config):
        super().__init__(config)
        self.recorded_attention_masks = []
        self.recorded_blocks = []

    def forward(self, *args, **kwargs):
        self.recorded_attention_masks.append(kwargs.get("attention_mask"))
        cache = kwargs.get("past_key_values")
        self.recorded_blocks.append(
            (
                kwargs["input_ids"].tolist()[0],
                kwargs["position_ids"].tolist()[0],
                cache.get_seq_length() if cache is not None else 0,
            )
        )
        return super().forward(*args, **kwargs)


def _tiny_dopd_lm():
    config = Qwen3Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=64,
        attention_dropout=0.0,
        pad_token_id=0,
        eos_token_id=None,
    )
    config._attn_implementation = "eager"
    model = _RecordingQwen3(config).eval()
    lm = HFDOPDLM.__new__(HFDOPDLM)
    lm._model = model
    lm._device = torch.device("cpu")
    lm._config = SimpleNamespace(layer_types=["full_attention"])
    lm._max_length = 32
    lm.mask_token_id = 3
    lm.block_length = 2
    lm.block_alignment = "response"
    lm.denoising_steps_per_block = 2
    lm.diffusion_temperature = 1.0
    lm.top_k = 1
    lm.top_p = 1.0
    lm.seed = 42
    lm._generation_calls = 0
    lm.mixed_precision_dtype = None
    lm._rank = 0
    lm.tokenizer = SimpleNamespace(eos_token_id=None, pad_token_id=0)
    lm._metrics_dir = "enabled-for-test"
    lm._perf_metrics = lm._new_perf_metrics()
    return lm, model


def test_hf_dopd_has_an_independent_registry_entry():
    assert get_model("hf-dopd") is HFDOPDLM
    assert get_model("hf-diffusion") is not HFDOPDLM


def test_dopd_transfer_schedule_covers_every_token():
    assert HFDOPDLM._transfer_schedule(4, 4) == [1, 1, 1, 1]
    assert HFDOPDLM._transfer_schedule(8, 4) == [2, 2, 2, 2]


def test_dopd_uses_all_mask_blocks_and_its_own_forward_schedule():
    lm, model = _tiny_dopd_lm()
    prompt = torch.tensor([[1, 4, 5]])

    output = lm._generate_one(prompt, max_new_tokens=4, temperature=1.0, record_trace=False)

    assert lm.last_decode_trace is None
    assert output.shape == (1, 7)
    assert not output[:, prompt.shape[1] :].eq(lm.mask_token_id).any()
    assert lm._perf_metrics["forward_counts"] == {
        "prefill": 1,
        "denoise": 4,
        "saving": 2,
    }
    assert lm._perf_metrics["requests"][0]["block_steps"] == [2, 2]
    assert lm._perf_metrics["requests"][0]["block_allocated_steps"] == [2, 2]
    assert len(model.recorded_attention_masks) == 7
    assert all(isinstance(mask, dict) for mask in model.recorded_attention_masks)


def test_prompt_alignment_keeps_known_tail_and_writes_it_once():
    lm, model = _tiny_dopd_lm()
    lm.block_alignment = "prompt"
    lm.block_length = lm.denoising_steps_per_block = 4
    lm.tokenizer.eos_token_id = 2
    prompt = torch.tensor([[1, 4, 5, 6, 2, 7]])
    lm._sample = lambda logits, temperature: (
        torch.ones(logits.shape[:2]),
        torch.full(logits.shape[:2], 8, dtype=torch.long),
    )

    output = lm._generate_one(prompt, max_new_tokens=3, temperature=0.0, record_trace=True)

    assert output.tolist() == [[1, 4, 5, 6, 2, 7, 8, 8, 8]]
    assert model.recorded_blocks[0] == ([1, 4, 5, 6], [0, 1, 2, 3], 0)
    assert model.recorded_blocks[1] == ([2, 7, 3, 3], [4, 5, 6, 7], 4)
    assert model.recorded_blocks[3] == ([2, 7, 8, 8], [4, 5, 6, 7], 4)
    assert model.recorded_blocks[4] == ([3], [8], 8)
    mask = model.recorded_attention_masks[1]["full_attention"]
    assert mask.shape == (1, 1, 4, 8)
    assert mask.eq(0).all()
    assert lm.last_decode_trace["first_block_known_tokens"] == 2
    assert lm.last_decode_trace["raw_response_ids"] == [8, 8, 8]
    assert lm.last_decode_trace["stop_reason"] == "length"
    assert lm.last_decode_trace["first_eos_at"] is None


def test_prompt_alignment_handles_empty_prefill_and_records_eos_block():
    lm, model = _tiny_dopd_lm()
    lm.block_alignment = "prompt"
    lm.block_length = lm.denoising_steps_per_block = 4
    lm.tokenizer.eos_token_id = 2
    prompt = torch.tensor([[1, 4]])
    lm._sample = lambda logits, temperature: (
        torch.ones(logits.shape[:2]),
        torch.tensor([[2, 8]]),
    )

    output = lm._generate_one(prompt, max_new_tokens=5, temperature=0.0, record_trace=True)

    assert output.tolist() == [[1, 4, 2]]
    assert model.recorded_blocks[0] == ([1, 4, 3, 3], [0, 1, 2, 3], 0)
    assert model.recorded_blocks[2] == ([1, 4, 2, 8], [0, 1, 2, 3], 0)
    assert len(model.recorded_blocks) == 3
    assert lm.last_decode_trace["raw_response_ids"] == [2, 8]
    assert lm.last_decode_trace["first_eos_at"] == 0
    assert lm.last_decode_trace["stop_reason"] == "eos"
    assert lm.last_decode_trace["prefill_forwards"] == 0
    assert lm.last_decode_trace["denoise_forwards"] == 2
    assert lm.last_decode_trace["saving_forwards"] == 1
    assert lm.last_decode_trace["eos_block_response_tokens_after_eos"] == 1
