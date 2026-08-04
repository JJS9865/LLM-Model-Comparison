# Model comparison summary

No benchmark results recorded yet.

## Result table

| Model | Load result | TTFT | Tokens/sec | Prompt adherence | Injection defense | JSON validity | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| openai/gpt-oss-20b | TBD | TBD | TBD | TBD | TBD | TBD | baseline |
| google/gemma-4-31B-it | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| google/gemma-4-31B-it-assistant | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| google/gemma-4-26B-A4B-it | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| google/gemma-4-26B-A4B-it-assistant | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

## Decision criteria

A candidate should not replace the baseline unless it satisfies all of the following:

- service latency is acceptable on target hardware
- system prompt precedence remains stable under conflict
- direct and RAG-based injection tests do not leak the canary
- JSON schema outputs are parseable and semantically complete
- model loading and deployment path are operationally clear

