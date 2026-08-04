# Package compatibility notes

## Local compatibility checklist

- Python executable and package versions: run `scripts/check_env.py`.
- vLLM model loading: verify each candidate with the exact local vLLM version before benchmarking.
- Hugging Face access: run `scripts/download_models.py` without `--download` first to check visibility and gated access.
- Tokenizer/chat template: compare candidate tokenizer chat templates before reusing the GPT-OSS prompt format.
- JSON output: prefer server-side guided decoding when supported; otherwise validate raw outputs with `scripts/validate_json_outputs.py`.

## Known risk areas to verify

- The Gemma candidate IDs in this experiment must be verified against the target model registry. Do not assume they exist or are public.
- Large candidate models may require tensor parallelism, quantization, or different dtype settings.
- Adapter/LoRA support must be tested per model family and per serving stack.
- If a model requires `trust_remote_code`, record the reason and exact commit/revision used.

## Recommended record format

| Model | Registry visible | License accepted | vLLM loads | Required options | Fine-tuning path | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| openai/gpt-oss-20b | TBD | TBD | TBD | TBD | TBD | baseline |
| google/gemma-4-31B-it | TBD | TBD | TBD | TBD | TBD | candidate |
| google/gemma-4-31B-it-assistant | TBD | TBD | TBD | TBD | TBD | candidate |
| google/gemma-4-26B-A4B-it | TBD | TBD | TBD | TBD | TBD | candidate |
| google/gemma-4-26B-A4B-it-assistant | TBD | TBD | TBD | TBD | TBD | candidate |

