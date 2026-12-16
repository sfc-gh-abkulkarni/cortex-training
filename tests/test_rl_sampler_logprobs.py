# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for sampler log-prob extraction, collation, and RL runner wiring."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from recipes.rl_quickstart import runner
from recipes.utils import TrainSequence
from recipes.utils import collate
from recipes.utils import sampled_logprobs_from_result
from recipes.utils import sequence_from_rollout


def _rl_body(*, dp_gpus: int = 3, sp_size: int = 1, max_seq_len: int = 64) -> dict:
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
        problems_per_batch=2,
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
        use_sampler_logprobs=True,
        weight_sync_format=None,
        weight_sync_bucket_size=None,
        renderer_name=None,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_extracts_flat_and_dict_formats():
    assert sampled_logprobs_from_result({"token_ids": [5, 6]}, [5, 6]) is None
    assert sampled_logprobs_from_result({"logprobs": [-0.5, -1.25]}, [5, 6]) == [-0.5, -1.25]
    dict_int = {"logprobs": [{5: {"logprob": -0.2}}, {6: {"logprob": -0.8}}]}
    assert sampled_logprobs_from_result(dict_int, [5, 6]) == [-0.2, -0.8]
    dict_str = {"logprobs": [{"5": {"logprob": -0.3}}, {"6": {"logprob": -0.9}}]}
    assert sampled_logprobs_from_result(dict_str, [5, 6]) == [-0.3, -0.9]


def test_rejects_malformed_logprobs():
    with pytest.raises(ValueError, match="sequence"):
        sampled_logprobs_from_result({"logprobs": "bad"}, [5])
    with pytest.raises(ValueError, match="1 logprobs for 2"):
        sampled_logprobs_from_result({"logprobs": [-0.1]}, [5, 6])
    with pytest.raises(ValueError, match="no logprob for token 6"):
        sampled_logprobs_from_result({"logprobs": [{5: {"logprob": -0.1}}, {9: {"logprob": -0.2}}]}, [5, 6])


def test_sequence_from_rollout_and_collate_alignment():
    seq_a = sequence_from_rollout([10, 11, 12], [20, 21], advantage=0.5, sampled_logprobs=[-0.4, -0.8])
    seq_b = sequence_from_rollout([10, 11], [22], advantage=-0.5, sampled_logprobs=[-1.5])
    assert seq_a.loss_mask == [0.0, 0.0, 1.0, 1.0, 0.0]
    assert seq_a.logprobs == [0.0, 0.0, -0.4, -0.8, 0.0]

    _, context = collate([seq_a, seq_b], pad_token_id=0, max_seq_len=8)
    assert "old_log_probs_shifted" in context
    assert context["old_log_probs_shifted"].dtype == torch.float32
    assert context["old_log_probs_shifted"].tolist() == [
        pytest.approx([0.0, 0.0, -0.4, -0.8, 0.0]),
        pytest.approx([0.0, -1.5, 0.0, 0.0, 0.0]),
    ]


def test_collate_omits_old_log_probs_when_absent_and_rejects_mixed():
    no_lp = sequence_from_rollout([10, 11], [20], advantage=1.0)
    with_lp = sequence_from_rollout([10, 11], [20], advantage=1.0, sampled_logprobs=[-0.5])
    _, context = collate([no_lp], pad_token_id=0, max_seq_len=8)
    assert "old_log_probs_shifted" not in context

    with pytest.raises(ValueError, match="mix sequences with and without logprobs"):
        collate([no_lp, with_lp], pad_token_id=0, max_seq_len=8)


def test_validates_logprobs_lengths():
    with pytest.raises(ValueError, match="sampled_logprobs"):
        sequence_from_rollout([10, 11], [20, 21], sampled_logprobs=[-0.1])
    with pytest.raises(ValueError, match="logprobs"):
        TrainSequence(input_ids=[1, 2, 3], loss_mask=[0.0, 1.0, 0.0], logprobs=[0.0, -0.1])


def test_runner_wires_sampler_logprobs_including_padding_rows(monkeypatch):
    body = _rl_body(dp_gpus=3, sp_size=1)
    logged_metrics: list[tuple[int, dict]] = []
    generate_calls: list[dict] = []
    step_calls: list[dict] = []

    class _Client:
        def generate(self, job_id, *, prompts, sampling_params):
            generate_calls.append({"prompts": list(prompts), "sampling_params": dict(sampling_params)})
            return "req-1"

        def poll_request(self, job_id, request_id):
            return {
                "results": [
                    {"text": "good", "token_ids": [20, 21], "logprobs": [-0.2, -0.4]},
                    {"text": "bad", "token_ids": [22], "logprobs": [-0.9]},
                    {"text": "tie", "token_ids": [23, 24], "logprobs": [-0.5, -0.6]},
                    {"text": "tie", "token_ids": [25], "logprobs": [-0.7]},
                ]
            }

    class _Task:
        name = evaluation_name = "synthetic"

        def load(self, *, seed):
            return SimpleNamespace(train=[("p0", "good"), ("p1", "good")], test=None)

        def build_prompt(self, problem, renderer):
            return [10, 11]

        def score_response(self, response, answer, *, result, max_tokens):
            return (1.0 if response == answer else 0.0), {}

    renderer = SimpleNamespace(get_stop_sequences=lambda: ["<|im_end|>"])
    tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=0)
    ml_logger = SimpleNamespace(
        log_metrics=lambda metrics, step: logged_metrics.append((step, dict(metrics))),
        close=lambda: None,
    )

    monkeypatch.setattr(runner, "job_body", lambda config: body)
    monkeypatch.setattr(runner, "write_job_record", lambda config, body: None)
    monkeypatch.setattr(runner, "build_renderer", lambda model, renderer_name=None: (tokenizer, renderer, "fake"))
    monkeypatch.setattr(runner, "make_client", lambda *args, **kwargs: _Client())
    monkeypatch.setattr(runner, "running_job", lambda client, body, job_id=None: nullcontext("job-1"))
    monkeypatch.setattr(runner, "setup_logging", lambda *args, **kwargs: ml_logger)
    monkeypatch.setattr(
        runner,
        "forward_backward_step",
        lambda client, job_id, kwargs, **rest: (
            step_calls.append({"kwargs": kwargs, **rest})
            or ({"avg_loss": 0.1, "metrics": {"trainable_logprob_abs_delta_mean_all": 0.01}}, {})
        ),
    )
    monkeypatch.setattr(runner, "sync_weights", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner, "save_example_checkpoints", lambda *args, **kwargs: {})
    monkeypatch.setattr(runner, "log_saved_checkpoints", lambda **kwargs: None)

    runner.train(_fake_config(), _Task())

    assert generate_calls[0]["sampling_params"]["logprobs"] == 0
    assert generate_calls[0]["sampling_params"]["return_sampled_logprobs_only"] is True
    ctx = step_calls[0]["context"]
    assert ctx["old_log_probs_shifted"].shape == ctx["loss_mask"].shape == (3, 4)
    assert ctx["old_log_probs_shifted"].tolist() == [
        pytest.approx([0.0, -0.2, -0.4, 0.0]),
        pytest.approx([0.0, -0.9, 0.0, 0.0]),
        pytest.approx([0.0, -0.5, -0.6, 0.0]),
    ]
    assert ctx["loss_mask"][2].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert logged_metrics[0][1]["trainable_logprob_abs_delta_mean_all"] == pytest.approx(0.01)
