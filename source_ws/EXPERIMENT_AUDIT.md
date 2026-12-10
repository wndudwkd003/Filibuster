# FILIBUSTER 실험 구현 검토

검토 기준은 [방법론 원문](../methods/research_summary_20261210.md)의 동일 상태 개입·정보 동역학 설계와 첨부 개발 지시서 §5–§25다. 실험 실행 절차는 [README](README.md)에 있다.

| 지시서 | 구현 및 이번 검토에서 확인한 내용 | 실제 평가 전 남은 확인 |
|---|---|---|
| §5–§6, 모델과 데이터 | 네 모델의 공식 리비전을 고정했고 공식 토크나이저로 영어 템플릿을 확인했다. 공개 데이터 5종을 다운로드해 SHA-256과 Pilot 95·Main 450 문항 ID를 저장했다. ProofWriter의 OWA·CWA 표본과 HiddenBench 비공개 배분을 확인했다. | vLLM이 네 체크포인트를 B200에서 로딩하고 생성하는지 확인한다. |
| §8, 동기식 토론 | 각 라운드는 이전 라운드까지의 메시지를 사용한다. 세 컨텍스트에서 같은 모델·문항·설정·시드의 Round 0을 공유한다. 다섯 시드, 32라운드 및 64라운드 계획, 원자적 체크포인트와 재개를 확인했다. | Pilot에서 합의 이후의 출력 잘림, 파싱 및 입력 도달률을 검토한다. |
| §9, 컨텍스트 | Full, 최근 완전 라운드 Window, Recursive Summary가 기본이다. BM25와 LLMLingua-2 경로가 있다. 요약 모델의 추가 호출 비용을 기록하며, 보관한 메모리와 실제 입력을 구분한다. | 실제 LLMLingua-2 로딩과 보존율을 검증한다. SADA·PERK/TTT는 후속 파라미터 실험이다. |
| §10, 정보 추적 | ProofWriter는 공식 증명과 원본 근거 계보를 사용한다. HiddenBench는 출처를 식별할 수 있을 때 비공개 정보 공유를 센다. MuSiQue는 공식 지원 문단 인용 EM/F1을 추가했다. 질문에 이미 등장하는 명제는 회상 성공에서 제외한다. | 자유 서술 명제의 완전한 의미 검증과 사람 평가 보정이 필요하다. NLI 검증기 ablation 계획을 추가했고 실제 모델 및 사람 평가 결과가 남아 있다. |
| §11, 개입 | 추가 토론, Practical·Oracle Replay, 독립 재추론, 새 탐색, placebo가 같은 체크포인트에서 시작하고 에이전트별 생성 호출 수와 출력 예산을 공유한다. Practical과 placebo는 같은 렌더링 이력을 공유한다. 독립 재추론은 같은 근거에서 명시적 판단·발언자 정보를 제거한다. | 정답을 암시하는 정보가 자연어 근거에 남을 수 있다. 근거가 없는 경우의 비율과 실제 입력·출력 비용을 함께 비교한다. HiddenBench oracle은 평가자가 보는 비공개 풀을 쓰며 개별 gold support 표기는 없다. |
| §12–§14, 실험 1·2 | 독립 추론, 다수결, Self-Consistency, 단일 반복 개선, 세 기억 정책을 비교한다. 2라운드 Standard MAD를 별도 프롬프트로 재실행하고 같은 문항·시드의 장기 토론과 짝짓는다. | SimpleQA 원본은 한 개 참고 답안을 준다. 기본 정규화 채점과 독립 의미 채점의 오차를 Pilot에서 확인할 수 있도록 후채점 작업을 분리했다. |
| §14, 실험 3·4·5 | 정보 획득·보존·회상, 근거 복원 효용, 고정 Full History에 대한 기억 정책별 보존 차이를 추적한다. 효용 전환은 이전 라운드에서 추가 토론 우세와 이후 다른 개입 우세를 순서대로 확인한다. | 효과의 방향과 전환점은 실제 Pilot 및 Main 결과가 있어야 평가할 수 있다. |
| §14, 실험 6 | 2/3/5 에이전트, 8K/16K, thinking, 온도, 요약 주기, 프롬프트, replay, 정밀도, 검증기 ablation을 계획에서 선택한다. | 정밀도 비교는 Ministral의 공식 FP8·BF16 리비전을 사용한다. 다른 백본에 동일한 4비트 체계를 적용하는 비교는 추가 실험이다. |
| §15–§18, GPU와 저장 | 모델·스테이지·GPU별 자원 설정, 실제 입력 길이별 배치, 드라이버 사전 점검, 미캐시 처리량 측정, 원본·라운드 DB·비용·버전 기록이 연결돼 있다. | B200 실측 배치값과 전체 실행 소요 시간은 B200 smoke 이후 확정한다. |
| §19–§20, 분석 | 같은 문항·시드의 대응 bootstrap, permutation, McNemar, Holm, 혼합효과 모형, CSV·Parquet·PNG·PDF, 히트맵을 연결했다. 인프라 실패는 연구용 대응 정확도에서 제외하고 건수를 기록한다. | Main 확정 전에 Pilot 결과로 검증 대조와 도메인별 채점 방식을 고정한다. |

## 실행에서 확인한 항목

- 공식 5개 데이터 원본과 체크섬이 저장됐다. Main/Pilot 문항은 분리돼 있고 HiddenBench 65문항을 모두 사용한다. ProofWriter와 MuSiQue 원본 ZIP의 CRC를 확인했다. 다섯 데이터셋의 실제 분할에서 545개 표준 참조 응답이 모두 채점기를 통과했고, 공식 MATH-500 참조식 500개가 Math-Verify에서 파싱됐다.
- 공식 데이터와 mock 생성기로 다섯 도메인 × 세 컨텍스트의 작은 실행 15개를 완료했다. 라운드 결과 90건과 개입 결과 165건이 저장됐다. 이 검증은 실행 경로와 산출물 형식을 대상으로 한다.
- 호스트에서 확인한 GPU는 RTX 4090 24GB 네 장이며 드라이버는 560.35.03이다. 프로젝트의 vLLM CUDA 13 설치 요구를 사전 점검에서 감지해 본 실험을 큐에서 시작하지 않았다. [vLLM 0.34.0 릴리스 빌드](https://raw.githubusercontent.com/vllm-project/vllm/v0.34.0/.buildkite/release-pipeline.yaml) · [NVIDIA 드라이버 요구사항](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)
- 네 모델의 고정 공식 토크나이저와 템플릿을 실제로 로딩했다. Phi-4-mini는 RTX 4090, BF16, Transformers에서 실제 160·2,209·8,353·32,929토큰 입력을 생성했다. 최대 할당 VRAM은 13.95 GiB였다. [공식 토크나이저 확인 로그](.cache/official-tokenizer-audit.json) · [Phi 실측 로그](.cache/phi4-mini-rtx4090-smoke.json)
- Qwen3.5-9B도 같은 호스트의 다른 RTX 4090에서 공식 BF16 가중치와 179·2,036토큰 입력으로 올바른 JSON 응답을 생성했다. 최대 할당 VRAM은 18.13 GiB였다. [Qwen 실측 로그](.cache/model-audit-runs/qwen35_4090/jobs/03198e5ff8f92fca93d8bffc/smoke.json)
- Ministral 3 8B 공식 FP8 체크포인트는 168·2,035토큰 입력의 실제 생성을 통과했다. 로더에서 FP8 가중치 7.42GB가 유지됐고 최대 할당 VRAM은 10.21 GiB였다. 첫 요청은 FP8 커널 컴파일을 포함한다. Gemma의 공개 가중치 접근과 토크나이저를 확인했으며 실제 생성은 B200 검증에 남아 있다. [Ministral 실측 로그](.cache/model-audit-runs/ministral3_4090/jobs/fa5183fc3307f9a1540c011e/smoke.json)
- 분석 의존성을 포함한 CPU 테스트 16개를 통과했다. 3,200행 합성 자료에서 베이지안 혼합효과 로지스틱 모형이 수렴했고, 다섯 시드 분석 검증에서 대응 대조와 그림 파일이 생성됐다.
- 공식 DeBERTa NLI 가중치를 CPU에서 로딩해 양방향 함의, 캐시, 출처 추적을 확인했다. NLI는 의미 일치 보조 지표로 사용한다. LLMLingua 0.2.2와 Transformers 5.20.2의 압축 경로는 소형 XLM-R 검증용 모델에서 실행했다. [NLI 실행 로그](.cache/nli-cpu-audit.json) · [LLMLingua 호환성 로그](.cache/llmlingua-cpu-compat-audit.json)

## 코드 위치

- 데이터·채점. [data.py](filibuster/data.py) · [evaluation.py](filibuster/evaluation.py) · [judging.py](filibuster/judging.py)
- 토론·기억·기준선. [engine.py](filibuster/engine.py) · [contexts.py](filibuster/contexts.py) · [baselines.py](filibuster/baselines.py)
- 개입과 정보 추적. [interventions.py](filibuster/interventions.py) · [information.py](filibuster/information.py)
- 대응 분석과 그래프. [statistics.py](filibuster/statistics.py) · [analysis.py](filibuster/analysis.py) · [figures.py](filibuster/figures.py)
- 런타임·측정·복구. [backend.py](filibuster/backend.py) · [benchmark.py](filibuster/benchmark.py) · [queue.py](filibuster/queue.py) · [store.py](filibuster/store.py)

## B200 시작값과 실측 적용

수치는 [설정 파일](configs/b200_runtime.json)의 최초 제출 크기이며, vLLM은 이와 별도로 활성 시퀀스 및 배치 토큰 상한을 적용한다. 실제 32K·64K 작업은 렌더링된 입력 길이로 자동 선택한다.

| 모델 | Round 0 | 8K 토론 | 32K 토론 | 64K 토론 |
|---|---:|---:|---:|---:|
| Qwen3.5-9B | 384 | 192 | 32 | 16 |
| Gemma 4 12B | 192 | 96 | 24 | 12 |
| Ministral 3 8B FP8 | 384 | 192 | 48 | 24 |
| Phi-4-mini | 384 | 192 | 48 | 24 |

B200 smoke에서 측정한 프로파일은 `main.py profile`로 내보내고, Pilot/Main 등록 시 `queue add --batch-profile`로 적용한다. 호스트 RTX 4090의 Transformers 결과는 해당 환경의 모델 로딩·입력·출력 확인용이다.
