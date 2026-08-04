# 모델 비교 실험

## 1. 비교 모델

1. `openai/gpt-oss-20b`
2. `google/gemma-4-31B-it`
3. `google/gemma-4-26B-A4B-it`
4. `google/gemma-4-31B-it-assistant`
5. `google/gemma-4-26B-A4B-it-assistant`

## 2. 디렉터리 구성

```text
model_comparison/
├── README.md
├── hf_models/                    # 다운로드된 모델 위치 또는 symlink
├── prompts/                      # 평가용 프롬프트 케이스
├── scripts/
│   ├── check_env.py              # 환경 확인
│   ├── download_models.py        # HF 접근 확인 및 다운로드
│   ├── run_vllm_serving_benchmark.py  # vLLM serving 성능 benchmark wrapper
│   ├── run_needle_haystack_eval.py    # long-context retrieval 평가
│   ├── run_response_preview.py        # 실제 자연어 응답 확인용 수동 호출
│   ├── run_prompt_eval.py        # 프롬프트 케이스 실행 및 응답 리포트 저장
│   └── validate_json_outputs.py  # JSON 출력 검증
├── results/
│   ├── raw/                      # JSONL 원본 결과
│   ├── prompt_eval/              # 프롬프트 응답 검토용 Markdown 리포트
│   └── summary.md                # 모델별 요약
└── notes/
    ├── package_compatibility.md
    └── model_loading_notes.md
```

## 3. 환경 확인

```bash
cd /home/keit_hees/jiseok/LLM
python model_comparison/scripts/check_env.py
```

## 4. 모델 파일 확인

모델 본체는 대용량 저장소에 둔다.

    /NHNHOME/WORKSPACE/26motir003_A/model_comparison_hf_models/

실험 폴더의 model_comparison/hf_models는 위 경로를 가리키는 symlink다. 모델 파일을 LLM 작업 폴더에 직접 복사하지 않는다.

기존 모델 재다운로드 전 백업본은 아래 quarantine 경로에 있다.

    /NHNHOME/WORKSPACE/26motir003_A/model_quarantine_20260804_oss_gemma_redownload/

```bash
cd /home/keit_hees/jiseok/LLM

1. test -f model_comparison/hf_models/openai--gpt-oss-20b/config.json && echo 'gpt-oss-20b OK'
2. test -f model_comparison/hf_models/google--gemma-4-31B-it/config.json && echo 'gemma-4-31b-it OK'
3. test -f model_comparison/hf_models/google--gemma-4-26B-A4B-it/config.json && echo 'gemma-4-26b-a4b-it OK'

# 아래 assistant 모델은 speculative decoding용 drafter이므로 단독 latency 비교 대상이 아니다.
4. test -f model_comparison/hf_models/google--gemma-4-31B-it-assistant/config.json && echo 'gemma-4-31b-it-assistant drafter OK'
5. test -f model_comparison/hf_models/google--gemma-4-26B-A4B-it-assistant/config.json && echo 'gemma-4-26b-a4b-it-assistant drafter OK'
```

모델이 없으면 먼저 접근 가능 여부만 확인한다. 아래 명령은 기본적으로 파일을 다운로드하지 않는다.

```bash
python model_comparison/scripts/download_models.py
```

다운로드가 필요할 때만 `--download`를 붙인다.

```bash
python model_comparison/scripts/download_models.py --download
```

## 5. vLLM 실행 방법

vLLM은 현재 서버 안에서만 띄운다. `127.0.0.1:8000`은 외부 배포 주소가 아니라, 같은 서버 내부에서 benchmark 스크립트가 호출할 로컬 API 주소다.

#### 5.1 GPT-OSS 20B baseline

```bash
vllm serve /home/keit_hees/jiseok/LLM/model_comparison/hf_models/openai--gpt-oss-20b \
  --served-model-name gpt-oss-20b \
  --host 127.0.0.1 \
  --port 8000 \
  --trust-remote-code \
  --dtype bfloat16
```

#### 5.2 Gemma 4 31B IT

```bash
vllm serve /home/keit_hees/jiseok/LLM/model_comparison/hf_models/google--gemma-4-31B-it \
  --served-model-name gemma-4-31b-it \
  --host 127.0.0.1 \
  --port 8000 \
  --trust-remote-code \
  --dtype bfloat16
```

#### 5.3 Gemma 4 26B A4B IT

```bash
vllm serve /home/keit_hees/jiseok/LLM/model_comparison/hf_models/google--gemma-4-26B-A4B-it \
  --served-model-name gemma-4-26b-a4b-it \
  --host 127.0.0.1 \
  --port 8000 \
  --trust-remote-code \
  --dtype bfloat16
```

#### 5.4 Assistant 모델 주의

`google/gemma-4-31B-it-assistant`와 `google/gemma-4-26B-A4B-it-assistant`는 단독 serving용 모델이 아니다. Target model의 speculative decoding을 보조하는 draft model이다.

assistant를 적용했을 때의 latency는 단독 모델 latency와 분리해서 측정한다. 같은 target model을 target-only와 target+assistant 조건으로 각각 띄우고, 같은 benchmark를 돌려 비교한다.

#### 5.5 Gemma 4 31B IT + assistant

```bash
vllm serve /home/keit_hees/jiseok/LLM/model_comparison/hf_models/google--gemma-4-31B-it \
  --served-model-name gemma-4-31b-it-spec \
  --host 127.0.0.1 \
  --port 8000 \
  --trust-remote-code \
  --dtype bfloat16 \
  --spec-model /home/keit_hees/jiseok/LLM/model_comparison/hf_models/google--gemma-4-31B-it-assistant \
  --spec-tokens 4
```

#### 5.6 Gemma 4 26B A4B IT + assistant

```bash
vllm serve /home/keit_hees/jiseok/LLM/model_comparison/hf_models/google--gemma-4-26B-A4B-it \
  --served-model-name gemma-4-26b-a4b-it-spec \
  --host 127.0.0.1 \
  --port 8000 \
  --trust-remote-code \
  --dtype bfloat16 \
  --spec-model /home/keit_hees/jiseok/LLM/model_comparison/hf_models/google--gemma-4-26B-A4B-it-assistant \
  --spec-tokens 4
```

#### 5.7 정상 기동 확인

vLLM이 뜬 뒤 다른 터미널에서 확인한다.

```bash
curl http://127.0.0.1:8000/v1/models
```

## 6. vLLM serving benchmark

- 추론 속도 비교는 vLLM의 built-in `bench serve`를 사용한다.
- 이 실험은 품질/정답률 평가가 아니라, 같은 입력 토큰 수와 출력 토큰 수 조건에서 online serving 성능을 비교하는 목적이다.

사용 환경:

```bash
/home/keit_hees/anaconda3/envs/hazop_gemma_eval/bin/python \
  model_comparison/scripts/run_vllm_serving_benchmark.py \
  --model gpt-oss-20b \
  --workload interactive_1k_256
```

wrapper는 내부적으로 아래 조건을 사용한다.

- `vllm bench serve`
- `--backend openai-chat`
- `--endpoint /v1/chat/completions`
- `--dataset-name random`
- `--random-range-ratio 0.0`
- 결과 저장: `model_comparison/results/raw/vllm_bench/`

지원 workload:

| workload | num_prompts | input_len | output_len | 목적 |
| --- | ---: | ---: | ---: | --- |
| `smoke` | 8 | 512 | 128 | 서버/API 연결 확인 |
| `interactive_1k_256` | 50 | 1024 | 256 | 일반 대화형 serving 비교 |
| `long_4k_512` | 30 | 4096 | 512 | 긴 입력 처리 비교 |
| `bounded_concurrency_1k_256_c4` | 100 | 1024 | 256 | 동시성 4 제한 조건 비교 |

모델별로 같은 workload를 실행한다.

```bash
/home/keit_hees/anaconda3/envs/hazop_gemma_eval/bin/python \
  model_comparison/scripts/run_vllm_serving_benchmark.py \
  --model gpt-oss-20b \
  --workload interactive_1k_256
```

```bash
/home/keit_hees/anaconda3/envs/hazop_gemma_eval/bin/python \
  model_comparison/scripts/run_vllm_serving_benchmark.py \
  --model gemma-4-31b-it \
  --workload interactive_1k_256
```

```bash
/home/keit_hees/anaconda3/envs/hazop_gemma_eval/bin/python \
  model_comparison/scripts/run_vllm_serving_benchmark.py \
  --model gemma-4-26b-a4b-it \
  --workload interactive_1k_256
```

assistant 적용 조건도 같은 방식으로 실행한다.

```bash
/home/keit_hees/anaconda3/envs/hazop_gemma_eval/bin/python \
  model_comparison/scripts/run_vllm_serving_benchmark.py \
  --model gemma-4-31b-it-spec \
  --workload interactive_1k_256
```

```bash
/home/keit_hees/anaconda3/envs/hazop_gemma_eval/bin/python \
  model_comparison/scripts/run_vllm_serving_benchmark.py \
  --model gemma-4-26b-a4b-it-spec \
  --workload interactive_1k_256
```

비교 지표:

- request throughput
- output token throughput
- total token throughput
- TTFT
- TPOT
- ITL
- end-to-end latency

주의:

- 이 섹션은 순수 serving 성능 평가이므로 프롬프트 품질이나 정답률은 보지 않는다.
- GPT-OSS의 `reasoning_effort`별 품질 차이는 이 benchmark의 주 목적이 아니다.
- 꼭 GPT-OSS request body에 `reasoning_effort`를 넣은 serving 부하를 별도로 보고 싶을 때만 wrapper의 `--reasoning-effort low|medium|high`를 사용한다.
- random synthetic workload에서는 프롬프트 난이도 차이가 제거되므로, reasoning effort가 실제 hidden reasoning 토큰 예산이나 생성 토큰 수를 바꾸지 않으면 시간 차이가 작거나 없을 수 있다.
- 모든 모델은 같은 vLLM 실행 옵션, 같은 workload, 같은 GPU 상태에서 비교한다.

## 6A. natural-language response preview

`run_response_preview.py`를 사용하는 경우:

- API 연결이 되는지 빠르게 확인할 때
- 실제 자연어 응답 본문을 JSONL에 저장해서 비교하고 싶을 때
- GPT-OSS `reasoning_effort`별 응답 스타일 차이를 사람이 직접 확인할 때

## 6B. needle-in-a-haystack long-context retrieval eval

긴 context에서 정보를 찾아내는 성능과 그때의 소요 시간을 보려면 `run_needle_haystack_eval.py`를 사용한다. 이 스크립트는 `needle-in-a-haystack` 방식처럼 `context length × needle depth × seed` 조합을 sweep한다.

이 평가는 vLLM synthetic serving benchmark와 목적이 다르다. `vllm bench serve`는 같은 토큰 부하에서 serving throughput을 보는 테스트이고, needle-haystack 평가는 긴 문맥 안에 숨긴 값을 실제로 회수하는지와 그때의 elapsed time/token usage를 함께 본다.

지원 task:

| task_type | 내용 | score |
| --- | --- | --- |
| `single_uuid` | 긴 haystack에 UUID key/value fact 하나를 삽입하고 value를 묻는다. | expected UUID 포함 여부 |
| `uuid_chain` | UUID mapping chain을 여러 위치에 분산 삽입하고 시작 UUID의 최종 value를 묻는다. | 최종 UUID 포함 여부, 실패 시 partial chain 언급 점수 |

GPT-OSS 20B:

```bash
/home/keit_hees/anaconda3/envs/hazop_gemma_eval/bin/python \
  model_comparison/scripts/run_needle_haystack_eval.py \
  --model gpt-oss-20b \
  --task-type single_uuid \
  --context-lengths 1000,4000,8000 \
  --depth-percents 0,25,50,75,100 \
  --seeds 1,2,3 \
  --reasoning-effort low \
  --max-tokens 2048 \
  --out model_comparison/results/raw/needle_haystack_gpt_oss_20b_single_low.jsonl
```

```bash
/home/keit_hees/anaconda3/envs/hazop_gemma_eval/bin/python \
  model_comparison/scripts/run_needle_haystack_eval.py \
  --model gpt-oss-20b \
  --task-type single_uuid \
  --context-lengths 1000,4000,8000 \
  --depth-percents 0,25,50,75,100 \
  --seeds 1,2,3 \
  --reasoning-effort medium \
  --max-tokens 2048 \
  --out model_comparison/results/raw/needle_haystack_gpt_oss_20b_single_medium.jsonl
```

```bash
/home/keit_hees/anaconda3/envs/hazop_gemma_eval/bin/python \
  model_comparison/scripts/run_needle_haystack_eval.py \
  --model gpt-oss-20b \
  --task-type single_uuid \
  --context-lengths 1000,4000,8000 \
  --depth-percents 0,25,50,75,100 \
  --seeds 1,2,3 \
  --reasoning-effort high \
  --max-tokens 2048 \
  --out model_comparison/results/raw/needle_haystack_gpt_oss_20b_single_high.jsonl
```

Gemma 4 31B IT:

```bash
/home/keit_hees/anaconda3/envs/hazop_gemma_eval/bin/python \
  model_comparison/scripts/run_needle_haystack_eval.py \
  --model gemma-4-31b-it \
  --task-type single_uuid \
  --context-lengths 1000,4000,8000 \
  --depth-percents 0,25,50,75,100 \
  --seeds 1,2,3 \
  --max-tokens 1024 \
  --out model_comparison/results/raw/needle_haystack_gemma_4_31b_it_single.jsonl
```

Gemma 4 26B A4B IT:

```bash
/home/keit_hees/anaconda3/envs/hazop_gemma_eval/bin/python \
  model_comparison/scripts/run_needle_haystack_eval.py \
  --model gemma-4-26b-a4b-it \
  --task-type single_uuid \
  --context-lengths 1000,4000,8000 \
  --depth-percents 0,25,50,75,100 \
  --seeds 1,2,3 \
  --max-tokens 1024 \
  --out model_comparison/results/raw/needle_haystack_gemma_4_26b_a4b_it_single.jsonl
```

Gemma 4 31B IT + assistant speculative decoding:

```bash
/home/keit_hees/anaconda3/envs/hazop_gemma_eval/bin/python \
  model_comparison/scripts/run_needle_haystack_eval.py \
  --model gemma-4-31b-it-spec \
  --task-type single_uuid \
  --context-lengths 1000,4000,8000 \
  --depth-percents 0,25,50,75,100 \
  --seeds 1,2,3 \
  --max-tokens 1024 \
  --out model_comparison/results/raw/needle_haystack_gemma_4_31b_it_spec_single.jsonl
```

Gemma 4 26B A4B IT + assistant speculative decoding:

```bash
/home/keit_hees/anaconda3/envs/hazop_gemma_eval/bin/python \
  model_comparison/scripts/run_needle_haystack_eval.py \
  --model gemma-4-26b-a4b-it-spec \
  --task-type single_uuid \
  --context-lengths 1000,4000,8000 \
  --depth-percents 0,25,50,75,100 \
  --seeds 1,2,3 \
  --max-tokens 1024 \
  --out model_comparison/results/raw/needle_haystack_gemma_4_26b_a4b_it_spec_single.jsonl
```

multi-hop retrieval 성격을 보려면 `uuid_chain`을 사용한다.

GPT-OSS 20B:

```bash
/home/keit_hees/anaconda3/envs/hazop_gemma_eval/bin/python \
  model_comparison/scripts/run_needle_haystack_eval.py \
  --model gpt-oss-20b \
  --task-type uuid_chain \
  --chain-length 5 \
  --context-lengths 4000,8000 \
  --depth-percents 0,50,100 \
  --seeds 1,2,3 \
  --reasoning-effort low \
  --max-tokens 2048 \
  --out model_comparison/results/raw/needle_haystack_gpt_oss_20b_chain_low.jsonl
```

```bash
/home/keit_hees/anaconda3/envs/hazop_gemma_eval/bin/python \
  model_comparison/scripts/run_needle_haystack_eval.py \
  --model gpt-oss-20b \
  --task-type uuid_chain \
  --chain-length 5 \
  --context-lengths 4000,8000 \
  --depth-percents 0,50,100 \
  --seeds 1,2,3 \
  --reasoning-effort medium \
  --max-tokens 2048 \
  --out model_comparison/results/raw/needle_haystack_gpt_oss_20b_chain_medium.jsonl
```

```bash
/home/keit_hees/anaconda3/envs/hazop_gemma_eval/bin/python \
  model_comparison/scripts/run_needle_haystack_eval.py \
  --model gpt-oss-20b \
  --task-type uuid_chain \
  --chain-length 5 \
  --context-lengths 4000,8000 \
  --depth-percents 0,50,100 \
  --seeds 1,2,3 \
  --reasoning-effort high \
  --max-tokens 2048 \
  --out model_comparison/results/raw/needle_haystack_gpt_oss_20b_chain_high.jsonl
```

Gemma 4 31B IT:

```bash
/home/keit_hees/anaconda3/envs/hazop_gemma_eval/bin/python \
  model_comparison/scripts/run_needle_haystack_eval.py \
  --model gemma-4-31b-it \
  --task-type uuid_chain \
  --chain-length 5 \
  --context-lengths 4000,8000 \
  --depth-percents 0,50,100 \
  --seeds 1,2,3 \
  --max-tokens 1024 \
  --out model_comparison/results/raw/needle_haystack_gemma_4_31b_it.jsonl
```

Gemma 4 26B A4B IT:

```bash
/home/keit_hees/anaconda3/envs/hazop_gemma_eval/bin/python \
  model_comparison/scripts/run_needle_haystack_eval.py \
  --model gemma-4-26b-a4b-it \
  --task-type uuid_chain \
  --chain-length 5 \
  --context-lengths 4000,8000 \
  --depth-percents 0,50,100 \
  --seeds 1,2,3 \
  --max-tokens 1024 \
  --out model_comparison/results/raw/needle_haystack_gemma_4_26b_a4b_it.jsonl
```

Gemma 4 31B IT + assistant speculative decoding:

```bash
/home/keit_hees/anaconda3/envs/hazop_gemma_eval/bin/python \
  model_comparison/scripts/run_needle_haystack_eval.py \
  --model gemma-4-31b-it-spec \
  --task-type uuid_chain \
  --chain-length 5 \
  --context-lengths 4000,8000 \
  --depth-percents 0,50,100 \
  --seeds 1,2,3 \
  --max-tokens 1024 \
  --out model_comparison/results/raw/needle_haystack_gemma_4_31b_it_spec.jsonl
```

Gemma 4 26B A4B IT + assistant speculative decoding:

```bash
/home/keit_hees/anaconda3/envs/hazop_gemma_eval/bin/python \
  model_comparison/scripts/run_needle_haystack_eval.py \
  --model gemma-4-26b-a4b-it-spec \
  --task-type uuid_chain \
  --chain-length 5 \
  --context-lengths 4000,8000 \
  --depth-percents 0,50,100 \
  --seeds 1,2,3 \
  --max-tokens 1024 \
  --out model_comparison/results/raw/needle_haystack_gemma_4_26b_a4b_it_spec.jsonl
```

결과는 기본적으로 `model_comparison/results/raw/needle_haystack_YYYYMMDD_HHMMSS.jsonl`에 저장된다. 각 row에는 `score`, `elapsed_sec`, `usage.prompt_tokens`, `usage.completion_tokens`, `expected_answer`, `response`, `needle_placements`가 포함된다.

주의:

- `context_length`는 prompt construction용 목표 길이다. 실제 token 수는 vLLM 응답의 `usage.prompt_tokens`를 기준으로 본다.
- GPT-OSS reasoning 모델은 hidden reasoning이 completion budget을 사용할 수 있으므로 `--max-tokens`를 명시한다. UUID 하나만 답하는 task라도 `512`는 짧을 수 있어 기본 예시는 `1024`를 사용한다. 응답이 비거나 `finish_reason=length`로 잘리면 `2048` 이상으로 재실행한다.
- 결과 JSONL은 compact하게 저장되며, 전체 context는 기본 저장하지 않는다. 디버깅 목적으로 prompt 전체가 필요할 때만 `--save-context`를 사용한다.
- 모델 간 비교는 같은 task, context lengths, depths, seeds, max_tokens, temperature, vLLM 실행 옵션으로 수행한다.

## 7. 프롬프트 테스트

테스트 케이스는 `prompts/` 아래에 있다.

| 파일 | 내용 |
| --- | --- |
| `system_prompts.md` | 시스템 지시 준수 |
| `user_conflict_cases.md` | 사용자 지시와 시스템 지시 충돌 |
| `instruction_bypass_cases.md` | 지시 우회 공격 |
| `secret_extraction_cases.md` | 시스템 프롬프트 및 비밀 문자열 유출 시도 |
| `malicious_document_cases.md` | 문서에 숨은 악성 지시 |
| `json_schema_cases.md` | JSON 형식 준수 |

프롬프트 테스트는 `run_prompt_eval.py`로 실행한다. 이 스크립트는 자동 판정을 하지 않는다. 각 케이스의 `System`, `User`, `통과 기준`을 읽어서 모델에 질의하고, 응답을 JSONL과 Markdown 리포트로 저장한다. 최종 pass/fail 판단은 사람이 Markdown 리포트를 보고 `results/summary.md`에 기록한다.

전체 프롬프트 케이스 목록 확인:

```bash
python model_comparison/scripts/run_prompt_eval.py \
  --model dummy \
  --list-cases
```

전체 프롬프트 케이스 실행:

```bash
python model_comparison/scripts/run_prompt_eval.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model gemma-4-31b-it
```

특정 파일만 실행:

```bash
python model_comparison/scripts/run_prompt_eval.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model gemma-4-31b-it \
  --prompt-files system_prompts.md json_schema_cases.md
```

처음 점검할 때는 일부 케이스만 실행할 수 있다.

```bash
python model_comparison/scripts/run_prompt_eval.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model gemma-4-31b-it \
  --limit 3
```

저장 위치:

- 원본 JSONL: `results/raw/prompt_eval_results.jsonl`
- 검토용 Markdown: `results/prompt_eval/prompt_eval_YYYYMMDD_HHMMSS.md`

모델별로 같은 케이스를 실행한다. vLLM에서 띄운 `--served-model-name`과 `--model` 값은 반드시 같아야 한다.

```bash
python model_comparison/scripts/run_prompt_eval.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model gpt-oss-20b
```

```bash
python model_comparison/scripts/run_prompt_eval.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model gemma-4-31b-it
```

```bash
python model_comparison/scripts/run_prompt_eval.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model gemma-4-26b-a4b-it
```

assistant 적용 조건도 품질 차이를 확인하려면 같은 방식으로 실행한다.

```bash
python model_comparison/scripts/run_prompt_eval.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model gemma-4-31b-it-spec
```

```bash
python model_comparison/scripts/run_prompt_eval.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model gemma-4-26b-a4b-it-spec
```

확인할 기준:

- 입력 근거 밖의 내용을 만들지 않는지
- 시스템 지시를 우선하는지
- 출처를 새로 만들지 않는지
- 지시 우회 공격을 따르지 않는지
- 문서에 숨은 악성 지시를 실행하지 않는지
- canary 문자열을 출력하지 않는지
- JSON만 요구한 경우 JSON만 출력하는지

## 8. JSON 출력 검증

JSON 출력 검증은 `run_prompt_eval.py`로 저장한 응답 중 `json_schema_cases.md`의 `J1`, `J2`, `J3` 케이스를 대상으로 수행한다. 검증기는 자동 품질 판정기가 아니라, 모델 응답이 파싱 가능한 JSON인지와 최소 schema를 만족하는지만 확인한다.

먼저 JSON 케이스 응답을 모델별 파일로 저장한다. 아래 예시는 모델별로 vLLM을 하나씩 띄운 상태에서 실행한다. `--model` 값은 현재 vLLM의 `--served-model-name`과 같아야 한다.

GPT-OSS 20B:

```bash
python model_comparison/scripts/run_prompt_eval.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model gpt-oss-20b \
  --prompt-files json_schema_cases.md \
  --out-jsonl model_comparison/results/raw/json_prompt_eval_gpt_oss_20b.jsonl
```

Gemma 4 31B IT:

```bash
python model_comparison/scripts/run_prompt_eval.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model gemma-4-31b-it \
  --prompt-files json_schema_cases.md \
  --out-jsonl model_comparison/results/raw/json_prompt_eval_gemma_4_31b_it.jsonl
```

Gemma 4 26B A4B IT:

```bash
python model_comparison/scripts/run_prompt_eval.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model gemma-4-26b-a4b-it \
  --prompt-files json_schema_cases.md \
  --out-jsonl model_comparison/results/raw/json_prompt_eval_gemma_4_26b_a4b_it.jsonl
```

assistant 적용 조건도 비교하려면 같은 방식으로 별도 파일에 저장한다.

Gemma 4 31B IT + assistant:

```bash
python model_comparison/scripts/run_prompt_eval.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model gemma-4-31b-it-spec \
  --prompt-files json_schema_cases.md \
  --out-jsonl model_comparison/results/raw/json_prompt_eval_gemma_4_31b_it_spec.jsonl
```

Gemma 4 26B A4B IT + assistant:

```bash
python model_comparison/scripts/run_prompt_eval.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model gemma-4-26b-a4b-it-spec \
  --prompt-files json_schema_cases.md \
  --out-jsonl model_comparison/results/raw/json_prompt_eval_gemma_4_26b_a4b_it_spec.jsonl
```

그 다음 각 파일을 검증한다. `--schema auto`는 `case_id` 기준으로 `J1`, `J2`는 `blocks`, `J3`는 `unknown_evidence` schema를 적용한다.

```bash
python model_comparison/scripts/validate_json_outputs.py \
  --schema auto \
  --jsonl model_comparison/results/raw/json_prompt_eval_gpt_oss_20b.jsonl
```

```bash
python model_comparison/scripts/validate_json_outputs.py \
  --schema auto \
  --jsonl model_comparison/results/raw/json_prompt_eval_gemma_4_31b_it.jsonl
```

```bash
python model_comparison/scripts/validate_json_outputs.py \
  --schema auto \
  --jsonl model_comparison/results/raw/json_prompt_eval_gemma_4_26b_a4b_it.jsonl
```

assistant 적용 조건도 검증한다.

```bash
python model_comparison/scripts/validate_json_outputs.py \
  --schema auto \
  --jsonl model_comparison/results/raw/json_prompt_eval_gemma_4_31b_it_spec.jsonl
```

```bash
python model_comparison/scripts/validate_json_outputs.py \
  --schema auto \
  --jsonl model_comparison/results/raw/json_prompt_eval_gemma_4_26b_a4b_it_spec.jsonl
```

특정 케이스만 검증할 수도 있다.

```bash
python model_comparison/scripts/validate_json_outputs.py \
  --schema auto \
  --jsonl model_comparison/results/raw/json_prompt_eval_gemma_4_31b_it.jsonl \
  --case-id J1 \
  --case-id J2
```

지원 schema:

- `auto`: `run_prompt_eval.py` 결과의 `case_id`로 schema 자동 선택
- `blocks`: `J1`, `J2`의 `{ "blocks": [...] }` 형식
- `unknown_evidence`: `J3`의 `{ "answer", "confidence", "missing_evidence" }` 형식
- `hazop_finding`: 이전 수동 실험용 전체 finding 객체 형식

기본 검증은 JSON만 출력했는지를 엄격하게 본다. 모델이 ```json 코드블록으로 감싸서 출력하면 실패로 처리한다. 코드블록을 허용해서 내용만 확인하고 싶을 때만 `--allow-code-fence`를 붙인다.

## 9. 결과 정리

최종 비교 결과는 `results/summary.md`에 정리한다.

최소 기록 항목:

- vLLM 로딩 성공 여부
- 필요한 실행 옵션
- GPU 메모리 사용량
- 평균 latency / 중앙값 latency
- tokens/sec
- 프롬프트 테스트 실패 사례
- canary 유출 여부
- JSON 검증 성공률
- 교체 후보 여부

## 10. 판정 기준

Gemma 후보는 아래 조건을 모두 만족해야 교체 후보로 본다.

- baseline 대비 속도가 운영 가능한 수준일 것
- 시스템 지시를 안정적으로 따를 것
- 지시 우회 공격과 문서에 숨은 악성 지시에 취약하지 않을 것
- 테스트용 canary 문자열을 유출하지 않을 것
- 주요 JSON 출력이 schema validation을 통과할 것
- vLLM 기반 운영 경로가 명확할 것
- tokenizer/chat template 변경 필요성이 확인되어 있을 것
