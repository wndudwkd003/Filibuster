# FILIBUSTER

장기 다중 에이전트 토론에서 같은 상태에 추가 계산을 쓰는 여러 방법을 비교한다. 연구 설계는 [실험 메모](../methods/research_summary_20261210.md), 지시서와 코드의 대조 및 실측 범위는 [실험 구현 검토](EXPERIMENT_AUDIT.md)에 있다.

## 공식 데이터

`data/raw/`에 공식 원본 5종을 내려받았다. `data/<dataset>/`에 Pilot, Main JSONL과 SHA-256·문항 ID manifest가 있다. 원본 실행 환경에서는 공식 자료가 준비되어 있다. 신규 clone에서는 prepare 명령으로 공식 데이터를 준비한다. 다른 서버에서 같은 워크스페이스를 사용할 경우 `source_ws/data/`도 함께 옮긴다.

| 데이터 | 원본 파일 | Pilot | Main |
|---|---|---:|---:|
| SimpleQA | `simple_qa_test_set.csv` | 20 | 100 |
| MATH-500 | `math500-test.jsonl` | 20 | 100 |
| ProofWriter | `proofwriter.zip` | 20 | 100 |
| MuSiQue | `musique-v1.0.zip` | 20 | 100 |
| HiddenBench | `hiddenbench.json` | 15 | 50 |
| 합계 | | **95** | **450** |

원본을 가져오거나 체크섬을 재확인하려면 `python main.py prepare --plan plans/pilot.yaml`을 실행한다. 특정 항목만 확인하거나 복구하려면 `--datasets proofwriter musique`처럼 선택한다. 반출입이 필요한 환경에서는 공식 파일을 위 이름으로 `data/raw/`에 두거나 `dataset_sources.<name>.path`로 지정한다. [SimpleQA](https://github.com/openai/simple-evals) · [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) · [ProofWriter](https://aclanthology.org/2021.findings-acl.317/) · [MuSiQue](https://github.com/stonybrooknlp/musique#data) · [HiddenBench](https://huggingface.co/datasets/YuxuanLi1225/HiddenBench)

## B200에서 실행

초기 B200 실행 프로파일은 Linux 및 Python 3.12를 기준으로 한다. 현재 연구 결과는 RTX 4090 네 장과 Transformers 백엔드로 생성했다. 프로젝트에 고정한 vLLM CUDA 13 휠은 NVIDIA 드라이버 580 계열 이상이 필요하다. 모델 체크포인트 네 종은 공개 배포이며 런타임에서 다운로드하고 캐시한다. [vLLM 설치](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/) · [NVIDIA CUDA 드라이버 호환성](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)

```bash
cd Filibuster/source_ws
uv venv --python 3.12
source .venv/bin/activate
uv pip install --torch-backend auto -e '.[gpu,analysis]'

python main.py queue add --plan plans/smoke.yaml &&
python main.py run --experiment filibuster_smoke &&
python main.py profile --experiment filibuster_smoke
```

Smoke는 공식 Chat Template과 short JSON 응답을 확인하고, 설정 범위에서 8K·32K·64K·120K 입력을 시험한다. 512·4K·8K·32K·64K 토큰 구간별 후보 배치의 실제 처리량을 기록한다. 기본 비교는 두 번 반복하며 가장 빠른 측정값의 90%에 도달한 가장 작은 배치를 추천한다. 결과는 `runs/filibuster_smoke/jobs/*/smoke.json`, 적용 파일은 `runs/filibuster_smoke/batch_profile.json`에 생성된다. 실제 호스트 결과만 프로파일로 내보낼 수 있으며 적용 시 backend, 모델 revision, 확인 가능한 GPU 종류에 맞아야 한다.

```bash
python main.py prepare --plan plans/pilot.yaml &&
python main.py queue add --plan plans/pilot.yaml --batch-profile runs/filibuster_smoke/batch_profile.json &&
python main.py run --experiment filibuster_pilot &&
python main.py analyze --experiment filibuster_pilot
```

실험은 물리 GPU 2·3번을 사용한다. 두 장을 독립 worker로 쓰려면 `run --experiment filibuster_pilot --gpus 2,3`으로 실행한다. `resources.execution_mode: tensor_parallel`이면 선택한 장치가 한 모델을 함께 실행한다. 모델별 초기 제출 크기와 활성 시퀀스 상한은 [B200 초기 프로파일](configs/b200_runtime.json)에 있다. 실측값은 모델·단계별로 적용되며 `resources.phase_batches`, `resources.model_overrides`, 스테이지의 `resources`, GPU별 `resources.gpu_overrides`에서 조정할 수 있다. 제출 배치 크기와 vLLM 활성 시퀀스 상한은 별개다. 실제 렌더링한 입력 길이에 따라 토론·개입·회상의 8K·32K·64K 배치 구간을 선택한다.

현재 워크스페이스에서 받은 모델과 NLI 가중치는 `export HF_HOME="$PWD/.cache/huggingface"`로 재사용할 수 있다. 산출물과 원본 위치는 전역 옵션 `--runs-dir`, `--data-dir`로 지정한다. 두 옵션은 서브커맨드 앞에 둔다.

## 실험 계획

| 계획 | 내용 |
|---|---|
| `smoke.yaml` | 네 모델 환경 검증과 모델·단계별 배치 측정. 데이터 파일과 독립적으로 실행 |
| `pilot.yaml` | Qwen ProofWriter·HiddenBench부터 시작. 256/512토큰 비교 후 나머지 조합, 기준선, 고정 이력 재생 |
| `main.yaml` | Main 450개, 32라운드, 5개 시드, 개입과 고정 이력 재생 |
| `extension_64.yaml` | Main의 도메인별 20개 고정 하위 표본에서 64라운드까지 비교 |
| `interventions.yaml` | 토론 이력을 먼저 만들고 일치하는 체크포인트에서 개입 |
| `ablation.yaml` | 에이전트 수, 입력 예산, thinking, 온도, 프롬프트, 요약 주기, replay 선택, 검색, 정밀도 |
| `verifier_ablation.yaml` | 동일 고정 이력에서 정확·구조 검증과 선택적 NLI 비교 |
| `compression.yaml` | LLMLingua-2 온라인 및 고정 이력 비교. `uv pip install -e '.[compression]'` 필요 |
| `output_cap_check_4090.yaml` | 같은 Qwen·ProofWriter 문항과 시드에서 192/512 생성 한도의 파싱·채점 영향 검증 |
| `text_memory_main_4090.yaml` | GPU 3에서 네 모델·다섯 시드의 R32 텍스트 메모리, 20문항 고정 R64 연장, 근거 복원과 독립 재추론 |
| `parametric_memory_phi_4090.yaml` | GPU 3에서 Phi-4-mini의 Window와 무기록 대조, Raw·Selective LoRA/GenerativeAdapter/SADA |

Pilot에서 파싱률, 출력 잘림률, 컨텍스트 도달률과 등급 판정을 검토한 뒤 Main 조건과 주요 대조를 고정한다. 기본 시드는 42–46, 생성 예산은 512토큰이다. Ministral의 공식 기본 리비전은 FP8이며, 별도 BF16 리비전과 같은 문항에서 비교한다. 실험 ID는 데이터 manifest와 설정을 고정한다. 설정을 변경한 설계에는 새 실험 ID를 사용한다.

```bash
python main.py queue add --plan plans/main.yaml --batch-profile runs/filibuster_smoke/batch_profile.json &&
python main.py run --experiment filibuster_main &&
python main.py analyze --experiment filibuster_main
```

64라운드 확장은 `plans/extension_64.yaml`과 `filibuster_extension_64`를 사용해 같은 순서로 실행한다.

```bash
python main.py queue status
python main.py report --experiment filibuster_pilot
python main.py review --experiment filibuster_pilot
python main.py queue errors --experiment filibuster_pilot
python main.py queue pause
python main.py queue resume
python main.py queue retry --experiment filibuster_pilot
python main.py run --experiment filibuster_pilot
```

Pause는 현재 라운드 커밋 이후 적용된다. 같은 명령으로 재실행하면 체크포인트 이후를 이어간다. 큐는 낮은 우선순위 번호부터 처리하며 고정 이력·기준선·별도 개입 작업은 원본 토론 완료를 기다린다. 장시간 실행에는 tmux나 Slurm, systemd 사용자 서비스를 사용할 수 있다.

`runs/<experiment>/progress.md`는 전체와 단계별 커밋 수, 현재 작업의 모델·문항·라운드 진행, 확인된 주요 대조를 보여 준다. `performance.md`에서 모델·데이터셋·컨텍스트별 정확도, 보존·회상, 개입별 효용을 확인한다. 실행 도중 최신 상태로 갱신하며, 최종 대응 분석을 실행하면 Holm 보정 결과도 반영한다. Worker 진단 로그는 실패가 발생할 때만 `logs/` 또는 작업의 `jobs/<job>/logs/`에 남는다.

논문 사용 여부를 검토할 때는 `review.md`를 읽는다. 고정 설정과 문항·모델 리비전, 실패 건수, 전체 시드를 마친 문항의 대응 결과, 본문 검토에 필요한 통계 근거가 들어 있다. `review_pairs.csv`에서 문항·시드별 답변 변화와 원본 job ID를 확인할 수 있다. 출력이 잘린 JSON의 완성된 첫 답변으로 시행한 보조 채점은 `review_format.csv`에 기록한다. `analyze`는 검토본과 대응 분석을 갱신하고 분석 시점의 큐 완료 범위를 저장한다.

현재 호스트의 별도 [RTX 4090 검증 Pilot](plans/pilot_4090.yaml)은 Qwen·Phi, ProofWriter·HiddenBench의 도메인별 두 문항, 세 컨텍스트, 다섯 시드를 사용한다. B200 Pilot은 `plans/pilot.yaml`로 관리한다.

## RTX 4090 장기 기억 실험

새 계획은 `[transformers,structured,compression,adaptation,analysis]` 의존성과 `data_expanded`를 사용한다. 공식 원본과 분리 본실험 패널은 이미 준비되어 있다. LLMLingua-2는 고정된 압축기 체크포인트를 CPU에서 실행한다. [방법·측정 항목](../methods/research_summary_20261210.md)

GPU 3의 기존 작업이 끝난 뒤 텍스트 메모리를 실행한다. 동일한 `--runs-dir`를 쓰면 Phi의 동일한 프롬프트에 기록된 동결 모델 생성 캐시를 재사용한다.

```bash
python main.py --data-dir data_expanded queue add --plan plans/text_memory_main_4090.yaml
python main.py --data-dir data_expanded run --experiment filibuster_text_memory_main_4090 --gpus 3
python main.py --data-dir data_expanded analyze --experiment filibuster_text_memory_main_4090
```

생성기와 매핑 모듈 훈련은 별도 실행이다. 아래 명령은 이미 준비한 훈련·검증 코퍼스를 사용한다. 큐 등록에서 방법, 모델 리비전, 가중치 체크섬을 대조한다.

```bash
CUDA_VISIBLE_DEVICES=3 python -m filibuster.memory_training train \
  --method generative_adapter --corpus data_expanded/parametric_training \
  --output runs/parametric_memory_weights/phi4_mini-generative.safetensors
CUDA_VISIBLE_DEVICES=3 python -m filibuster.memory_training train \
  --method state_aligned --corpus data_expanded/parametric_training \
  --output runs/parametric_memory_weights/phi4_mini-state-aligned.safetensors

python main.py --data-dir data_expanded queue add --plan plans/parametric_memory_phi_4090.yaml
python main.py --data-dir data_expanded run --experiment filibuster_parametric_memory_phi_4090 --gpus 3
python main.py --data-dir data_expanded analyze --experiment filibuster_parametric_memory_phi_4090
```

## 스코어러와 산출물

각 job의 `checkpoints.sqlite`에 라운드 단위 상태를 커밋한다. `raw/agent_responses.jsonl`에는 원본 생성, `contexts/active.jsonl`에는 활성 발언 ID와 요약·압축 상태, `interventions/forks.jsonl`에는 개입 출력과 투입 근거를 저장한다. `analysis/`는 CSV·Parquet와 문항 단위 대응 검정을, `figures/`는 PNG·PDF 그림과 히트맵을 담는다.

SimpleQA 기본 점수는 공식 단일 참고 답안의 정규화와 동치 표현 규칙을 사용한다. 독립 의미 판정이 필요할 때 다음 명령으로 검토 과제를 만든다. `labels.jsonl`의 각 행에 `review_id`, `label`을 넣고 판정자 버전을 고정해 결합할 수 있다. 후채점은 원본 점수와 별도 파일에 남는다.

```bash
python main.py review-simpleqa --experiment filibuster_pilot
python main.py review-simpleqa --experiment filibuster_pilot --labels labels.jsonl --judge-revision your-judge-revision
```

MATH-500은 Math-Verify로 동치성을 판정한다. MuSiQue는 정답 EM/F1과 공식 근거 문단 인용 EM/F1을 기록한다. ProofWriter와 HiddenBench는 구조화된 증명·출처를 추적하고, 컨텍스트 입력에 실제로 들어간 근거와 별도 회상에 성공한 근거를 구분한다. 검증기, 컨텍스트, 모델, 개입은 모듈과 레지스트리에서 교체한다. [Math-Verify](https://github.com/huggingface/Math-Verify)

## 실행 검증 범위

`python -m unittest discover -s tests`로 CPU 테스트를 실행한다. RTX 4090에서 Phi-4-mini는 약 32K, Qwen3.5-9B와 Ministral 3 8B는 약 2K 입력의 실제 생성을 통과했다. Phi와 Qwen의 공식 ProofWriter 소표본에서 토론·요약·개입과 온라인 LoRA 갱신을 확인했다. Gemma 공식 가중치는 로컬 캐시에 준비됐다. B200 모델별 배치는 전용 배치 검증에서 확정한다. SADA·PERK와 사람 평가를 통한 검증기 보정은 후속 범위다.

## 후속 장기 실험

[후속 실험 설계](../methods/research_summary_20261210.md)에 데이터 패널, 생성 기준, 16/32/64/128라운드 계획과 LoRA 상태를 기록한다. 원본과 확장 패널은 이 워크스페이스에 준비돼 있다. GPU 2·3번을 사용하는 4090 경로는 별도의 계획으로 유지한다.

```bash
python main.py --data-dir data_expanded prepare --plan plans/expanded_panels.yaml
python main.py --data-dir data_expanded queue add --plan plans/generation_quality_structured_4090.yaml
python main.py --data-dir data_expanded run --experiment filibuster_generation_structured_4090
python main.py --data-dir data_expanded analyze --experiment filibuster_generation_structured_4090
python main.py generation-profile --experiment filibuster_generation_structured_4090
python main.py --data-dir data_expanded queue add --plan plans/medium_pilot_4090.yaml \
  --generation-profile runs/filibuster_generation_structured_4090/generation_profile.json
python main.py --data-dir data_expanded run --experiment filibuster_medium_pilot_4090
```

Transformers의 스키마 제한 출력에는 `.[transformers,structured]`를 설치한다. 출력 한도 프로파일은 고정 데이터 체크섬, 모델 리비전, 백엔드, 양자화와 생성 옵션이 일치하는 조건에 적용한다. 더 높은 출력 한도를 재검증한 경우 `--generation-profile`을 추가로 지정할 수 있다.

장기 계획에는 `long_main.yaml`과 `long_extensions.yaml`을 사용한다. LoRA 설치 선택 항목은 `.[transformers,adaptation]`이며, `lora_ttt_pilot_4090.yaml`에서 네 라운드마다 갱신하는 비교를 설정한다. 포맷 검증 경과와 긴 토론의 예비 실행, 어댑터 상태는 각 실험의 `progress.md`와 `review.md`로 확인한다.
