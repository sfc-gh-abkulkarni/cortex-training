# Sampling Configuration

Sampling sub-jobs currently configure model name, precision, sequence length,
GPU count, vLLM settings, and optional PEFT settings.

Enable speculative decoding with `vllm_config.speculative_config`. Pass the
draft model as an `<org>/<model>` Hub id, the same convention as
`model_name`. See [InferenceConfig](../rest-api.md#83-inferenceconfig).

Generation requests can specify temperature, top-p, maximum tokens, stop
strings, and stop token IDs. See the [CLI reference](../cli.md#run-a-generate-smoke-test)
and [REST API reference](../rest-api.md#66-generate---post-job_idgenerate).

## Multimodal image preprocessing

When a generation request includes encoded image bytes (`ImageChunk`), the
sampling worker preprocesses them in two stages:

1. **Decoding:** raw PNG/JPEG bytes are decoded with vLLM's `ImageMediaIO`
   (Pillow), honoring any `media_io_kwargs.image` settings on the sampling
   sub-job's `vllm_config`.
2. **Model processor:** decoded images are resized, patched, and tokenized by
   vLLM's multimodal processor (`MULTIMODAL_REGISTRY`), using the checkpoint's
   `preprocessor_config.json` defaults (`min_pixels`, `max_pixels`,
   `patch_size`, `merge_size`) overlaid with any `mm_processor_kwargs` and
   `hf_overrides` configured on the sampling sub-job.

On Qwen-VL models, vLLM normalizes pixel values on GPU during sampling
(`mm_device_do_normalize=True`). When an RL or SFT training batch uses
server-side media preprocessing (`image_bytes` plus `media_processing` read from
the sampling sub-job), the training worker runs the same vLLM processor with the
sampler's `mm_processor_kwargs`, `media_io_kwargs`, and `hf_overrides` (with CPU
normalization and `bf16` pixel tensors) so training sees the same token grid and
pixel preprocessing as the sampler.

Small differences in `min_pixels`/`max_pixels`, resize interpolation,
re-encoding format (PNG vs JPEG), or `mm_processor_kwargs` can change base VLM
evaluation scores across serving stacks even on the exact same model weights.
Pass explicit `mm_processor_kwargs` / `media_io_kwargs` in `vllm_config` if you
need exact parity with an external evaluation pipeline.

## Sampler log-probabilities

Pass `"logprobs": 0` with `"return_sampled_logprobs_only": true` in
`sampling_params` to receive one log-probability per generated token as a flat
`list[float]` aligned 1:1 with `token_ids` (smaller than full top-k logprob
dictionaries). Pass those log-probabilities back to `/forward-backward` in
`context["old_log_probs_shifted"]` to activate GRPO importance weighting and
trainer-vs-sampler log-probability agreement metrics.

A shared typed sampling configuration and documented defaults remain planned.
