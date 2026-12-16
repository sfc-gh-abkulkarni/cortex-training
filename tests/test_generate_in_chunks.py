# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for chunked multimodal /generate requests."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from cortex_training.model_input import EncodedTextChunk
from cortex_training.model_input import ImageChunk
from cortex_training.model_input import ModelInput
from recipes.rl_quickstart import runner
from recipes.utils import MediaPrompt
from recipes.utils import generate_in_chunks


def _image_prompt(tag: bytes = b"img") -> ModelInput:
    return ModelInput(
        chunks=[
            EncodedTextChunk(tokens=[1, 2]),
            ImageChunk(data=tag, format="png"),
            EncodedTextChunk(tokens=[3]),
        ]
    )


def _rl_body(*, dp_gpus: int = 1, sp_size: int = 1, max_seq_len: int = 64) -> dict:
    return {
        "sub_job_configs": [
            {
                "job_type": "training",
                "model_name": "Qwen/Qwen3-8B",
                "seed": 42,
                "training_config": {
                    "n_gpus": dp_gpus,
                    "sp_size": sp_size,
                    "max_seq_len": max_seq_len,
                    "optimizer": {"lr": 1e-5},
                },
            },
            {
                "job_type": "sampling",
                "model_name": "Qwen/Qwen3-8B",
                "seed": 42,
                "inference_config": {"max_seq_len": max_seq_len},
            },
        ]
    }


def _fake_config(**overrides) -> SimpleNamespace:
    defaults = dict(
        config=None,
        connection=None,
        job_id=None,
        model="Qwen/Qwen3-8B",
        context="standard",
        hardware="h200",
        lora=True,
        job_config=None,
        lr=None,
        train_batch_size=None,
        max_seq_len=None,
        problems_per_batch=150,
        group_size=2,
        max_tokens=16,
        temperature=1.0,
        top_p=1.0,
        max_steps=1,
        eps_clip=0.2,
        loss_agg_mode="token-mean",
        entropy_coeff=0.0,
        remove_constant_reward_groups=True,
        debug_image_tag=None,
        eval_every=0,
        n_test=None,
        eval_temperature=None,
        eval_max_tokens=None,
        weight_sync_format=None,
        weight_sync_bucket_size=None,
        renderer_name=None,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_single_call_under_cap():
    calls: list[tuple[list, object]] = []

    class _Client:
        def generate(self, job_id, *, prompts, sampling_params):
            calls.append((list(prompts), sampling_params))
            return "req-0"

        def poll_request(self, job_id, request_id):
            return {"results": [{"text": f"r{i}"} for i in range(len(calls[-1][0]))]}

    prompts = [_image_prompt(b"a"), _image_prompt(b"b")]
    out = generate_in_chunks(_Client(), "job-1", prompts, {"max_tokens": 8}, max_media_items_per_request=2)
    assert len(calls) == 1
    assert [r["text"] for r in out] == ["r0", "r1"]


def test_chunks_media_prompts_and_slices_per_prompt_params():
    calls: list[tuple[int, object]] = []

    class _Client:
        def generate(self, job_id, *, prompts, sampling_params):
            calls.append((len(prompts), sampling_params))
            return f"req-{len(calls)}"

        def poll_request(self, job_id, request_id):
            _, params = calls[-1]
            return {"results": [{"sample_id": p["sample_id"]} for p in params]}

    prompts = [_image_prompt(bytes([i])) for i in range(5)]
    params = [{"max_tokens": 8, "sample_id": f"s-{i}"} for i in range(5)]
    out = generate_in_chunks(_Client(), "job-1", prompts, params, max_media_items_per_request=2)
    assert [count for count, _ in calls] == [2, 2, 1]
    assert [r["sample_id"] for r in out] == [f"s-{i}" for i in range(5)]


def test_counts_dict_chunks_and_validates_inputs():
    multi_media_dict = {"chunks": [{"type": "image"}, {"type": "image"}, {"type": "video"}]}
    with pytest.raises(ValueError, match="prompts\\[0\\] has 3 media items"):
        generate_in_chunks(SimpleNamespace(), "job-1", [multi_media_dict], {}, max_media_items_per_request=2)
    with pytest.raises(ValueError, match="positive"):
        generate_in_chunks(SimpleNamespace(), "job-1", [[1, 2]], {}, max_media_items_per_request=0)
    with pytest.raises(ValueError, match="must match prompts"):
        generate_in_chunks(SimpleNamespace(), "job-1", [[1, 2], [3, 4]], [{}])


def test_runner_chunks_large_media_generate_batch(monkeypatch):
    body = _rl_body(dp_gpus=1, sp_size=1)
    generate_sizes: list[int] = []
    img_prompt = MediaPrompt(model_input=_image_prompt(), kind="image", token_id=99)

    class _Client:
        def generate(self, job_id, *, prompts, sampling_params):
            generate_sizes.append(len(prompts))
            return f"req-{len(generate_sizes)}"

        def poll_request(self, job_id, request_id):
            n = generate_sizes[-1]
            return {
                "results": [
                    {
                        "text": "good" if i % 2 == 0 else "bad",
                        "token_ids": [20],
                        "prompt_token_ids": [1, 99, 3],
                    }
                    for i in range(n)
                ]
            }

    class _Task:
        name = evaluation_name = "big-media"

        def load(self, *, seed):
            return SimpleNamespace(train=[(f"p{i}", "good") for i in range(150)], test=None)

        def build_prompt(self, problem, renderer):
            return img_prompt

        def score_response(self, response, answer, *, result, max_tokens):
            return (1.0 if response == answer else 0.0), {}

    renderer = SimpleNamespace(get_stop_sequences=lambda: ["<|im_end|>"])
    tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=0)
    ml_logger = SimpleNamespace(log_metrics=lambda *args, **kwargs: None, close=lambda: None)

    monkeypatch.setattr(runner, "job_body", lambda config: body)
    monkeypatch.setattr(runner, "write_job_record", lambda config, body: None)
    monkeypatch.setattr(runner, "build_renderer", lambda model, renderer_name=None: (tokenizer, renderer, "fake"))
    monkeypatch.setattr(runner, "make_client", lambda *args, **kwargs: _Client())
    monkeypatch.setattr(runner, "running_job", lambda client, body, job_id=None: nullcontext("job-1"))
    monkeypatch.setattr(runner, "setup_logging", lambda *args, **kwargs: ml_logger)
    monkeypatch.setattr(runner, "forward_backward_step", lambda *args, **kwargs: ({"avg_loss": 0.0}, {}))
    monkeypatch.setattr(runner, "sync_weights", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner, "save_example_checkpoints", lambda *args, **kwargs: {})
    monkeypatch.setattr(runner, "log_saved_checkpoints", lambda **kwargs: None)

    runner.train(_fake_config(), _Task())

    assert generate_sizes == [256, 44]
