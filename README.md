# Sapiens_RL — K1 휴머노이드 코스 완주: 고정 보행 정책 위의 계층형 PPO

ROBOTIS AI Sapiens K1 Rev.1이 MuJoCo(mjlab)에서 사람의 조작 없이 **요철 → 계단 → 지그재그 벽 + 공 골인 → 낮은 허들**을 완주하도록,
**고정된 ROBOTIS 보행 정책 위에서 속도 명령 `(vx, vy, ωz)`를 내는 상위 PPO**를 학습한 강화학습 과제 프로젝트입니다. (개인 포트폴리오용)

> English summary: A hierarchical-RL project. A high-level PPO (10 Hz, 32-dim observation → 3 velocity commands) drives a *frozen* ROBOTIS K1 walking policy
> through a 4-section obstacle course in mjlab/MuJoCo. A learned gate switches to a separate low-hurdle policy. Best models: **+500** (fewest hurdle-section wall hits) and
> **C+300** (52/64 laps, median lap 53.57 s) on 64 official-referee runs (single dev seed, no respawn).

## 결과 (공식 심판 기준, 64회, 리스폰 0, 낙상 시 종료, 90초 제한)

| 모델 | 완주 | 완주 랩타임(중앙값) | 허들 구간 벽 접촉 | 3허들 발 무접촉 완주 |
|---|---:|---:|---:|---:|
| 일반 PPO Baseline (여섯 구간 100·200회, 5회 시험) | 0/5 | — | — | — |
| A200 (600초 평가 24/64 → 90초 기준 환산) | 21/64 | — | — | — |
| +500 | 40/64 | 55.04 s | **54** | **4** |
| +550 | 42/64 | 54.72 s | 63 | 0 |
| A+300 | **53/64** | 54.04 s | 95 | 2 |
| **C+300** | 52/64 | **53.57 s** | 82 | 1 |

- 두 최적 모델: **+500**(허들 구간 벽 접촉 최소) / **C+300**(종합 성능·랩타임 최고).
- 한계: 학습 시드 1개(53041), 평가 시드 1개(2026121353)로 모델을 골랐습니다. 미사용 시드 평가는 하지 않았습니다. 허들 발 무접촉 완주는 최대 4/64입니다.
- 구간별 벽 접촉·발 무접촉은 심판 기록이 아니라 자체 분석(10 Hz 기록 기반)입니다. 완주·랩타임·벽 접촉 총합은 공식 심판 기록입니다.
- 자세한 수치: [`results/`](results/), 발표 자료: [`docs/K1_presentation.pptx`](docs/K1_presentation.pptx).

## 구조

```
10 Hz  상위 PPO (학습, 입력 32 → 출력 vx,vy,ωz) ──┬─ 허들 모드 꺼짐 → ROBOTIS 보행 ONNX (고정) → 관절 목표 23개 (50 Hz)
                                                  └─ 허들 모드 켜짐 → 허들 하위 PPO (학습, 입력 86) → 관절 목표 23개
게이트 gate_16 (학습): 첫 허들 앞 1.30 m 이내에서 0.1초마다 "허들 모드 진입" 여부 결정
규칙: 정렬 → 밀기 → 득점 후 복귀 단계 전환, 허들 중 명령 (0.50, 0, ωz)
```

- 상위 관측 32개 = 목표·몸 상태 15 + 벽 거리 5 + 앞 바닥 높이 4 + 공·골문 상대 위치 4 + 진행 단계 1 + 단계 표시 3.
- Actor·Critic 512-256-128 ELU, PPO(5 epoch, 4 minibatch, γ 0.99, λ 0.95, clip 0.2, entropy 0.005).
- 학습: 구간별 균등 온라인 롤아웃 + 구간 보상 + 교사 보조 손실(Kickstarting 변형) + 허들 전환 게이트. 단계별 설정은 [`docs/`](docs/)와 `experiments/` 참고.

## 폴더

| 경로 | 내용 |
|---|---|
| `src/k1_course/` | 새로 구현한 모듈 (상위 환경, 관측, 보상, 스폰, 허들 전환, 교사 보조 PPO 등) |
| `scripts/` | 학습·평가·뷰어 스크립트 |
| `tests/` | 단위 테스트 |
| `patches/course_modifications.patch` | 과제 원본 파일 4개에 가한 수정 (diff) |
| `experiments/` | 단계별 학습·평가 코드 (정제 +450~+600, 2×2 변형 A/B/C/D) |
| `results/` | 평가 보고서, 지표 JSON/CSV |
| `weights/` | 우리가 학습한 가중치 (상위 PPO, gate_16, 허들 하위 정책) + `SHA256SUMS` |
| `docs/` | 설계·연구·실험 기록, 발표 자료 |

## 재현 방법

이 저장소는 **과제 원본 저장소 위에 덮어쓰는 방식**입니다. 과제 코드와 ROBOTIS 보행 ONNX는 포함하지 않습니다.

```bash
git clone https://github.com/lab-dream/kw_rl_termprj_2026.git && cd kw_rl_termprj_2026
git checkout 6ebcef6                       # 이 프로젝트가 기준으로 한 커밋
git apply /path/to/Sapiens_RL/patches/course_modifications.patch
cp /path/to/Sapiens_RL/src/k1_course/*.py mission/src/k1_course/
cp /path/to/Sapiens_RL/scripts/*.py       mission/scripts/
cp /path/to/Sapiens_RL/tests/*.py         mission/tests/
./setup.sh && source activate.sh
# ROBOTIS 보행 정책(k1_stairs.onnx, k1_flat.onnx)은 별도로 준비해 policies/ 에 둡니다. (policies/README.md 참고)
```

평가·뷰어는 `experiments/`의 `eval90.py`, `factorial_2x2/view_arm.py`를 사용합니다. 상위 PPO 체크포인트(`weights/*.pt`)와 `gate_16.jit`,
`hurdle_lower_400.onnx`는 `experiments/eval90.py` 상단의 경로(`LOWER`, `GATE`)에 맞게 배치해야 합니다. 로컬 GPU 없이는 CPU로 학습·평가가 매우 느립니다(학습은 V100S 사용).

## 라이선스와 출처

[`NOTICE.md`](NOTICE.md)를 참고하세요. 과제 코스·심판·로봇 모델은 교수님 제공 자료이며 이 저장소에 포함하지 않았습니다.
