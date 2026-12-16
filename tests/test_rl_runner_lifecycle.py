# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for RL runner periodic checkpoint saves and timeout configuration."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from recipes.rl_quickstart import runner
from recipes.utils import build_job


def _rl_body(*, dp_gpus: int = 2, sp_size: int = 1, max_seq_len: int = 64) -> dict:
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
        problems_per_batch=1,
        group_size=2,
        max_tokens=16,
        temperature=1.0,
        top_p=1.0,
        max_steps=4,
        eps_clip=0.2,
        loss_agg_mode="token-mean",
        entropy_coeff=0.0,
        remove_constant_reward_groups=True,
        debug_image_tag=None,
        eval_every=0,
        save_every=0,
        n_test=None,
        eval_temperature=None,
        eval_max_tokens=None,
        poll_timeout=None,
        idle_timeout_seconds=None,
        weight_sync_format=None,
        weight_sync_bucket_size=None,
        renderer_name=None,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_build_job_idle_timeout_seconds():
    base = build_job("rl", model="Qwen/Qwen3-8B", context="standard", hardware="h200", lora=True)
    assert "idle_timeout_seconds" not in base

    disabled = build_job(
        "rl",
        model="Qwen/Qwen3-8B",
        context="standard",
        hardware="h200",
        lora=True,
        idle_timeout_seconds=0,
    )
    assert disabled["idle_timeout_seconds"] == 0

    custom = build_job(
        "rl",
        model="Qwen/Qwen3-8B",
        context="standard",
        hardware="h200",
        lora=True,
        idle_timeout_seconds=7200,
    )
    assert custom["idle_timeout_seconds"] == 7200

    for bad in (True, 299, -1, 604_801, 1800.0):
        with pytest.raises(ValueError, match="idle_timeout_seconds"):
            build_job(
                "rl",
                model="Qwen/Qwen3-8B",
                context="standard",
                hardware="h200",
                lora=True,
                idle_timeout_seconds=bad,
            )


def test_should_save():
    assert [runner.should_save(s, 4, 0) for s in range(4)] == [False, False, False, False]
    assert [runner.should_save(s, 4, 2) for s in range(4)] == [False, True, False, False]
    assert [runner.should_save(s, 5, 2) for s in range(5)] == [False, True, False, True, False]


def test_runner_periodic_save_and_poll_timeout(monkeypatch):
    body = _rl_body(dp_gpus=2, sp_size=1)
    logged_metrics: list[tuple[int, dict]] = []
    client_calls: list[dict] = []
    save_calls: list[str] = []

    class _Client:
        def generate(self, job_id, *, prompts, sampling_params):
            return "req-1"

        def poll_request(self, job_id, request_id):
            return {
                "results": [
                    {"text": "good", "token_ids": [20, 21]},
                    {"text": "bad", "token_ids": [22]},
                ]
            }

    class _Task:
        name = evaluation_name = "synthetic"

        def load(self, *, seed):
            return SimpleNamespace(train=[(f"p{i}", "good") for i in range(4)], test=None)

        def build_prompt(self, problem, renderer):
            return [10, 11]

        def score_response(self, response, answer, *, result, max_tokens):
            return (1.0 if response == answer else 0.0), {}

    def _fake_make_client(config, connection, **overrides):
        client_calls.append(dict(overrides))
        return _Client()

    renderer = SimpleNamespace(get_stop_sequences=lambda: ["<|im_end|>"])
    tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=0)
    ml_logger = SimpleNamespace(
        log_metrics=lambda metrics, step: logged_metrics.append((step, dict(metrics))),
        close=lambda: None,
    )

    monkeypatch.setattr(runner, "job_body", lambda config: body)
    monkeypatch.setattr(runner, "write_job_record", lambda config, body: None)
    monkeypatch.setattr(runner, "build_renderer", lambda model, renderer_name=None: (tokenizer, renderer, "fake"))
    monkeypatch.setattr(runner, "make_client", _fake_make_client)
    monkeypatch.setattr(runner, "running_job", lambda client, body, job_id=None: nullcontext("job-1"))
    monkeypatch.setattr(runner, "setup_logging", lambda *args, **kwargs: ml_logger)
    monkeypatch.setattr(runner, "forward_backward_step", lambda *args, **kwargs: ({"avg_loss": 0.1}, {}))
    monkeypatch.setattr(runner, "sync_weights", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        runner,
        "save_example_checkpoints",
        lambda client, job_id: (
            save_calls.append(job_id) or {"weights-only": {"checkpoint_id": f"cp_{len(save_calls)}"}}
        ),
    )
    monkeypatch.setattr(runner, "log_saved_checkpoints", lambda **kwargs: None)

    config = _fake_config(max_steps=4, save_every=2, poll_timeout=7200.0)
    runner.train(config, _Task())

    assert client_calls == [{"poll_timeout": 7200.0}]
    assert len(save_calls) == 2
    assert "time/save" in logged_metrics[1][1]
    assert "time/save" not in logged_metrics[0][1]
    assert "time/save" not in logged_metrics[3][1]
