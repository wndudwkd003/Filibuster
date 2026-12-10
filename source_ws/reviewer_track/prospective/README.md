# P1 — 근거 재강조와 판단 단서의 통제 실험 (2026-12-07)

## 목적

[종합 분석](../../../methods/research_summary_20261210.md)의 새로운 근거를 바탕으로 접근성 손실만을 가정한 설명과 복원 우선 라우터를 보완한다. 현재 돌아가는 GPU 0·1 및 2·3 실험은 수정하지 않는다. 이 폴더는 별도 후속 트랙이다. 12월 7일 CPU 준비와 실행기 구현 및 큐 등록을 완료했다. 실제 GPU 추론·GPU smoke는 아직 하지 않았다.

## 독립 패널

- 이미 다운로드된 ProofWriter OWA depth-5 공식 test archive를 사용하므로 새 데이터 다운로드는 필요 없다.
- 기존 ProofWriter Pilot/Main 및 파라미터 메모리 train/validation의 theory_group을 합쳐 613개 그룹을 제외했다. 지원하는 증명에 공통으로 포함된 규칙과 지원 증명 전체에 포함되지 않는 규칙이 모두 있는 722개 새 그룹을 찾았다.
- 결정론적 해시 기반으로 그룹마다 문항 하나를 선택하여 dev 20문항(true/false 각 10), 새 confirmation 100문항(각 50)을 고정했다. 현재까지 이 120문항에는 모델 출력이 없다. 독립 벤치마크가 아니라 동일 ProofWriter 내의 기존 실험과 비중복 이론 그룹이며, 본래 학습 시 노출 여부는 알 수 없다.
- target은 제공된 query proof 전체에 포함된 원문 규칙(전역적 논리 필수성까지 보증하지 않음). distractor는 제공된 query proof들에 없는 규칙(모든 가능한 추론에서 무관하다는 보증은 없음). 실제 재제시에는 출처 ID와 원문을 완전하게 사용한다. 이미 포함된 근거의 정보량이 더 늘지 않는 반복 대조에 적합하다.
- 규칙의 ID를 비의미적인 해시 ID로 바꾼다. 두 규칙을 배경에서 빼고 해당 필드에 넣는다. distractor는 모든 arm 배경에 한 번 제공된다. 후보 선택은 모델 성능을 보지 않았다. proof label·target 관련성 라벨은 evaluator/조건 생성기용이며 생성 프롬프트에는 넣지 않는다.

[고정 패널 manifest](../../runs/consolidated_20261207/prospective_panel/manifest.json) · [dev](../../runs/consolidated_20261207/prospective_panel/dev.jsonl) · [confirmation](../../runs/consolidated_20261207/prospective_panel/confirmation.jsonl)

## 실험 A: 접근성 × 재제시 내용 (2×3)

| 최초 target 위치 | 중립 재제시 | 이미 있는 distractor 반복 | target 재제시 |
|---|---|---|---|
| 부재(중립 길이 대응) | 0 copies | 0 copies | 1 copy |
| 존재 | 1 copy | 1 copy | 2 copies |

모든 조건은 질문과 배경, distractor, 생성 지시를 동일하게 한다. 의미 없는 중립 필러만 사용하여 실제 chat-template 토큰을 맞춘다. '부재'는 원문 규칙의 직접 접근성에 관한 조작이며, 배경만으로 추론이 절대 불가능하다는 뜻은 아니다.

- H-A1: present_target − present_distractor. 정보량이 같아도 관련 내용의 재강조가 효과인지 시험.
- H-A2: (absent_target − absent_neutral) − (present_target − present_neutral). 기존 접근성×재제시 상호작용의 독립 재검증.
- 보조: present_distractor − present_neutral(무관한 반복 효과), absent_target − absent_distractor, 형식 정확도, 각 arm 실제 비용.

## 실험 B: 판단 단서 × 추론 지시 (3×2)

모든 arm에 같은 원천 규칙·배경을 한 번씩 넣는다. '가상의 이전 제안'에 정답 label, 오답 label 또는 중립 text를 넣고, 자신의 추론으로 독립 검증하는 지시와 제안을 함께 평가하는 지시를 교차한다. 정답/오답 단서는 evaluator가 사전에 정하는 **통제된 개입**이고 실제 토론에서 생성된 합의가 아니다. 방법이 정답을 알고 사용할 수 있다는 주장이 아니라 단서의 인과적 영향을 조사하는 진단이다.

- H-B1: (wrong_verify − wrong_consult) − (none_verify − none_consult). 독립 추론 지시가 오답 단서의 상대적 영향을 완화하는지.
- 보조: wrong_consult − none_consult, correct_cue의 유익과 위해, parse failure, 답 라벨별 차이.
- 기존 Main에서 직전 vote mask만의 일관된 이득이 없으므로 B1이 실패하면 anchoring 기여 주장을 보류한다.

## 실측 실행 게이트와 분석 고정

1. 독립 실행기 복사본에 기존 reviewer의 실제 tokenizer 길이 대응 함수(matched_requests)를 연결했다. 두 실험은 별도 가족으로 같은 case, model, seed, agent, generation namespace에서 동일 시드와 동일한 generation cap으로 각각 길이 대응한다. 먼저 proofwriter 짧은 answer-first JSON (truth label, 짧은 근거 문장, evidence array), 생성 상한 160으로 두 dev 문항, 각 백본의 technical smoke를 수행. 모든 arm의 실제 입력 토큰·호출 수·생성 상한 일치, target occurrence와 귀속 ID 확인. 필러 매칭이 안 되거나 overflow/error가 있으면 해당 슬롯의 대응 완전 사례와 제외 이유를 구분해 보고한다. 최소 90%의 완전 대응 슬롯을 확보하는 것을 실행 품질 게이트로 둔다. 실제 생성 토큰·지연시간은 결과이며 동일하다고 가정하지 않는다.
2. dev 20문항으로 실행 안정성 및 효과 크기/분산을 확인한다. 실행 시 확정된 모델 revisions/precisions, 시드 42~46, 모델 수 4, 수치형 실질 효과 기준(5%p), inference protocol을 저장하고 난 뒤 confirmation 100문항을 한 번 평가한다. 이 패널 크기는 실무 초기 확장 규모이며 통계적 power 보장이 아니다. 효과 크기/분산에 근거한 표본 확대가 필요하면 dev만 사용하고 새로운 그룹을 선별 동결한다. confirmation을 보고 threshold 또는 대상을 변경하지 않는다.
3. 6+6 arms, 4백본×5시드×100문항이면 각 arm에서 단일 모델 응답을 쓰는 진단 기준 24,000회 생성이며 dev·smoke 제외다. 기존 다회 토론을 580 job 추가 실행하는 대신 작은 고정 상태 실험을 먼저 한다. 각 arm의 결과에서 대응 차이를 구해 문항 내 백본·시드를 평균, 문항 bootstrap CI와 양측 sign-flip을 적용한다. H-A1/H-A2/H-B1 세 primary를 한 가족으로 Holm 보정하고 효과 크기·CI·coverage와 함께 보고한다. 미완료 panel에서 primary 확정 금지. 5%p 이상 양의 효과와 CI 하한 양수·보정 p<.05를 모두 충족하면 방향성 증거, 실패하면 방법 개선으로 확대하기 전 분석 기여 범위를 좁힌다. 단일 응답 진단이 실제 3인 토론 경로에 직접 일반화되는 것은 아니다.
4. A/B 성공 후에만 새 state controller를 설계한다. 기존 H2/H3는 변경 없이 끝내며, 새 컨트롤러는 사실/증거 누락뿐 아니라 이전 판단 영향이 제어 가능한지 포함한다. independent 및 structured_exchange를 모두 강한 기본 대조로 유지하고, dev에서만 정책 선택 후 새 독립 실험에 평가한다. 이 P1 확인 패널을 본 뒤 P2를 설계한다면 다른 미관측 그룹에서 P2를 재확증해야 한다.

## 파일 및 CPU 확인

- prepare_panel.py: 기존 패널/학습 그룹 제외, 출처 증명 대응 target/distractor 선택, dev/confirmation 고정
- controls.py: 6+6개 arm의 순수 prompt field 생성기. diagnostic_runner.py: 실제 token 길이 대응, 생성 cache, 문항 chunk checkpoint 및 재개, 원본·측정 비용 export. analyze.py: 완결 job 분석, primary Holm, 효과 CI와 heatmap.
- test_controls.py: arm 생성 수, target/distractor 등장 횟수, cue 조작, 그룹 비중복과 패널 수를 점검.
- 재현: source_ws에서 기존 분석 Python 환경으로 python -m reviewer_track.prospective.prepare_panel --output runs/consolidated_20261207/prospective_panel 을 실행. python -m unittest reviewer_track.prospective.test_controls -v 는 현재 3개 통과했다.
- 실제 4개 pinned tokenizer로 smoke 16/16, dev 160/160 모델·문항·가족 조건의 길이 대응 확인. 별도 frozen runtime을 사용한 CPU mock 통합 검증 두 개(중단/재개, 완결/미완결 검정 게이트와 그림 포함) 통과. 모델 성능을 의미하지 않는다.
- 신규 큐: runs/prospective_control_20261207. smoke 4, dev 4, confirmation 20 작업 모두 등록/보류했다. 핵심 기존 트랙 완료 후 launch가 선택한 GPU pair 기존 락을 확보하고 smoke → dev → confirmation을 순서대로 release한다. Smoke와 dev의 정확한 길이/호출/format 품질 gate를 통과하지 않으면 이후 stage는 실행하지 않는다. Dev와 smoke의 효과는 최종 확증으로 보정하지 않는다.
- 현재 새 GPU 실험을 시작하지 않았다. 실행 명령과 상태 보고는 [유한 예산 실험 재정비](../../../methods/research_summary_20261210.md) 참고.

## 기존 결과와 추가 분석의 관계

HiddenBench 전체 패널에서 효과 및 원인 후보를 먼저 관측했으므로 본 단계는 사후 생성된 신규 가설이다. ProofWriter 고정 상태 실험에 성공하더라도 HiddenBench의 실제 공개·더 이른 공개의 인과 효과 또는 라우터의 배포 성능을 직접 증명하지 않는다. E1~E3와 조작 수준이 다르며 상호 검증 자료로 제시해야 한다.
