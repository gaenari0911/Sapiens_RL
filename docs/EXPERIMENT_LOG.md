# 실험 기록

## 공식 코스에서 확인한 범위

공식 코스는 **요철 → 계단 → 지그재그·축구 골 → 낮은 허들 → 결승선** 순서의 한 랩이다. 높은 허들은 결승선 이후 보너스다. 기본 `CourseFollower`와 `k1_stairs.onnx`를 결합한 전체 코스 검증 CPU-07에서 두 번 결승선을 지났고, 그중 한 번이 네 체크포인트를 모두 기록해 공식 완주로 인정됐다. [전체 코스 실행 결과](#기본-드라이버의-전체-코스-실행)

| 필수 구간 | 현재까지 실제로 확인한 결과 |
|---|---|
| 1. 요철 | 전체 코스 주행에서 공식 CP1을 두 번 모두 통과했다. 초기 3초 실행 CPU-01·04는 요철 초입에서 시간 제한에 도달했다. |
| 2. 계단 | 전체 코스 주행에서 공식 CP2를 두 번 모두 통과했다. 별도 구간 시험 CPU-06에서 `k1_stairs.onnx`는 오르기와 내리기 각각 4/4회 도달했고 `k1_flat.onnx`는 오르기 4/4회 낙상, 내리기 4/4회 도달했다. |
| 3. 지그재그·축구 골 | 전체 코스 주행에서 한 번 득점해 CP3을 기록했고, 다른 한 번은 득점 없이 결승선을 지나 DNF 처리됐다. |
| 4. 낮은 허들 | 득점한 주행에서 공식 CP4를 기록했다. 두 번째 주행은 CP3을 놓친 상태로 결승선까지 이동해 채점 순서상 CP4가 집계되지 않았다. |

4단계 초기 PPO로 공식 출발점부터 실행한 CPU-11은 CP1 전 정체로 DNF였다. 위 표의 완주 기록은 기존 기본 드라이버의 결과다. [초기 PPO 구간별·공식 주행 결과](#4단계-커리큘럼-cpu-검증)

## 로컬 보행 및 실행 경로 검증

아래 실험은 미션 커밋 `6ebcef6`의 기존 코드로 수행했다. 기존 코스 이미지 변경은 실행 로직과 무관하다. 상위 PPO 훈련, GPU 사용과 비용은 해당하지 않는다.

| ID | 목적과 조건 | 측정값 및 해석 |
|---|---|---|
| CPU-01 | 기본 코스의 표준 스폰에서 시작. CPU 2환경, 계단 ONNX + reference follower, spawn noise 0, 명시 시드 없음, 출발선 통과 후 랩 제한 3초. | 요철 구간 초입의 `(1.75, −0.17) m`, `(2.12, −0.03) m`에서 각각 `lap timeout`으로 DNF. 벽 충돌은 각각 1회, 0회이고 리스폰은 각 0회다. 원본 CSV `/tmp/k1-course.XQq94T/runs.csv`. |
| CPU-02 | 기본 코스, CPU 1환경, Torch 시드 0, 두 하위 ONNX 순차 검증. Teleop에 `W` 상태를 주입해 `vx=0.5 m/s`까지 증가. 정책당 100 하위 스텝, 2초 시뮬레이션 | 계단 정책 `+0.806 m`, 평지 정책 `+0.814 m` 전진. 관절 출력은 유한했고 속도 명령이 관측의 `6:9`에 전달됐다. 좌우·회전·정지는 명령 변환까지만 확인했다. 원본 로그 `/tmp/k1-walking.VJIfn8`. |
| CPU-03 | NumPy RNG 시드 0, ONNX Runtime CPU provider, 두 정책의 원본 배치 1과 배치 축만 변경한 메모리 사본 비교, 무작위 관측 16개 | 두 정책 모두 출력 `(16, 23)`, 최대 절대 오차 0.0. 시뮬레이션 롤아웃 및 CUDA 출력 동등성은 이 실험에서 다루지 않았다. |

원본 정책 SHA-256:

- `k1_stairs.onnx` · `9412f62431693cbc85a2eda47c0f77511c04a5621bc63c41b074e2abe010d90c`
- `k1_flat.onnx` · `12f3752fedbd4c9d3b21d12c1237548d2bf3cf10be8bb5f68503a85d86b7715e`

임시 로그는 제거될 수 있어 재현에 필요한 조건과 결과를 위 표에 남겼다.

## 1단계 코드 기반 보행 측정

미션 커밋 `6ebcef6`에서 기존 이미지 변경과 신규 `mission/scripts/probe_locomotion.py`가 있는 작업 트리를 사용했다. 위의 두 원본 ONNX 해시가 일치함을 확인했다. CPU 단일 환경에서 기존 `CourseController`, `OnnxPolicy`, RSL-RL 래퍼를 사용했다. 물리는 200 Hz, 하위 제어 및 기록은 50 Hz로 실행했다.

**CPU-04 · 공식 직진 드라이버.** 기본 코스의 표준 스폰 `(0, 0)`에서 `straight_driver.py`가 전진 `0.5 m/s`, 횡이동 0, 중앙선 방향으로 보정하는 회전 명령을 만들었다. `k1_stairs.onnx`가 명령을 받아 관절을 제어했다. 시작 노이즈 0, 명시 시드 없음. 출발선 `x=1.0 m`를 넘은 뒤 랩 시계 3초 제한으로 요철 초입 `(2.49, 0.16) m`에서 `lap timeout` DNF가 기록됐다. 벽 접촉 0회, 리스폰 0회였다. [공식 결과 CSV](kw_rl_termprj_2026/mission/logs/locomotion_probe/straight-driver.csv)

**CPU-05·06 공통 실행 절차.** 시험마다 로봇을 지정 위치·방향으로 리셋했다. 같은 시험에서 `k1_stairs.onnx`와 `k1_flat.onnx`에 동일한 시작 조건과 리셋 시드를 적용했다. 스크립트가 몸체 기준 속도 명령 `(vx, vy, ωz)`을 만들면 기존 `CourseController`가 명령을 하위 관측에 전달했고, 선택된 ONNX의 출력으로 관절을 제어했다. 제어 스텝마다 입력 명령과 물리 진행 후 위치, 실제 속도, 자세, 벽 접촉, 낙상 여부를 CSV에 적었다. 평균·MAE(평균 절대 오차)는 각 궤적의 뒤 절반을 집계한다. `wall_contact_steps`는 벽 센서가 활성화된 제어 스텝 수다.

**CPU-05 · 평지 명령 추종, 시드 0.** 하단 폭을 `4.0 m`로 넓히고 요철 시작을 `x=5.0 m`로 옮긴 실험 설정을 사용했다. 매번 `(1.5, 0.0) m`에서 동쪽을 바라보게 리셋하고, 정책당 정지·전진·횡이동·회전·복합 명령 14개를 각각 2초씩 실행했다. 전환 시험 1회는 정지 0.8초 → 전진 1.2초 → 정지 0.8초 → 왼쪽 1초 → 오른쪽 1초 → 정지 0.8초 순서로 실행했다. 이 시험의 종료 기준은 정해진 명령 시간 경과 또는 낙상이다.

아래는 계단 ONNX의 몸체 기준 목표 축 평균과 MAE다. 정지 명령에서는 2초 동안 약 3 cm 이동했다. 복합 명령 `(0.65, 0.25, 0.6)`은 실제 평균 `(0.660, 0.280, 0.501)`, 축별 MAE `(0.033, 0.094, 0.110)`을 기록했다.

| 목표 축 | 명령 | 측정 평균 | MAE |
|---|---:|---:|---:|
| 전진 m/s | 0.40 / 0.65 / 1.00 / 1.50 | 0.407 / 0.653 / 0.975 / 1.350 | 0.019 / 0.027 / 0.045 / 0.150 |
| 횡이동 m/s | −0.50 / −0.25 / +0.25 / +0.50 | −0.267 / −0.089 / +0.254 / +0.412 | 0.235 / 0.168 / 0.099 / 0.142 |
| 회전 rad/s | −1.00 / −0.60 / +0.60 / +1.00 | −0.890 / −0.529 / +0.543 / +0.893 | 0.142 / 0.090 / 0.081 / 0.115 |

평지 정책을 포함한 30개 평지 롤아웃에서 벽 접촉과 낙상이 0건이었다. 5.6초 전환 시험에서 계단 ONNX의 구간 후반 평균은 전진 `0.609 m/s`, 좌우 `+0.188 / −0.088 m/s`였다. 정지에서 출발할 때 `t=0.80 s`의 보행 위상은 0이었고 `t=0.82 s`부터 활성화됐다. 이동 중 정지할 때는 `t=2.00 s`에 활성 위상이 남았고 `t=2.02 s`부터 0이 됐다. 두 정책에 같은 전환 시점이 기록됐다.

**CPU-06 · 기본 코스 계단 비교, 시드 0·1.** 모든 시도에서 계단 통로 중앙 `x ≈ 9.33 m`를 기준으로 북쪽을 향해 시작했다. 오르기는 첫 단 0.65 m 전인 `y ≈ 0.91 m`에서 시작해 플랫폼에서 `y ≥ 3.46 m`에 도달하면 끝냈다. 내리기는 플랫폼 위 `y ≈ 4.01 m`에 새로 배치해 마지막 단 이후 `y ≥ 6.76 m`에서 끝냈다. 각 시도에서 `vx`를 0.45 또는 0.65 m/s로 고정하고 `vy`와 `ωz`는 0으로 뒀다. 목표 도달, 낙상, 10초 경과 중 먼저 발생한 조건에서 종료했다. 아래 시간은 각 시도의 종료까지 걸린 시뮬레이션 시간이고, 괄호는 벽 접촉 스텝 수다.

| 구간·명령 `vx` | 계단 ONNX · 시드 0 / 1 | 평지 ONNX · 시드 0 / 1 |
|---|---|---|
| 오르기 0.45 m/s | 도달 5.14 / 5.36초 (47 / 46) | 낙상 2.18 / 2.28초 (0 / 0) |
| 오르기 0.65 m/s | 도달 4.16 / 3.86초 (0 / 0) | 낙상 1.76 / 1.82초 (0 / 0) |
| 내리기 0.45 m/s | 도달 6.12 / 5.86초 (0 / 0) | 도달 3.92 / 4.60초 (2 / 0) |
| 내리기 0.65 m/s | 도달 4.64 / 4.66초 (0 / 0) | 도달 3.12 / 3.52초 (0 / 0) |

평지 ONNX의 오르기 시험은 모두 두 번째 단의 시작 경계 `y ≈ 1.86 m` 근처에서 종료됐다. 네 시도의 마지막 `y`는 `1.847–1.868 m`였고, 그 지점에서 지면 기준 몸통 높이가 낙상 기준 `0.45 m` 아래로 내려갔다. 계단 ONNX의 오르기 `0.45 m/s`에서는 시드별로 47개와 46개 제어 스텝에 벽 접촉이 기록됐고 `0.65 m/s`의 두 시도에는 접촉이 없었다. 평지 ONNX의 시드 0 내리기 `0.65 m/s`에서는 도달 플래그가 기록됐고 구간 내 최대 기울기는 `60.9°`였다.

시드 0에서 평지와 계단을 합쳐 38개 롤아웃의 4,912행, 시드 1에서 계단 8개 롤아웃의 1,598행을 수집했다. `samples.csv`와 `summary.csv`에서 유한값, 20 ms 시간 간격, 종점 플래그, 벽 접촉 합계를 대조했다. [시드 0 샘플](kw_rl_termprj_2026/mission/logs/locomotion_probe/stage1-seed0/samples.csv) · [시드 0 요약](kw_rl_termprj_2026/mission/logs/locomotion_probe/stage1-seed0/summary.csv) · [시드 1 샘플](kw_rl_termprj_2026/mission/logs/locomotion_probe/stage1-seed1-stairs/samples.csv) · [시드 1 요약](kw_rl_termprj_2026/mission/logs/locomotion_probe/stage1-seed1-stairs/summary.csv) · [재현 명령](PROGRESS.md#1단계-실행-명령)

## 기본 드라이버의 전체 코스 실행

**CPU-07 · `CourseFollower` + `k1_stairs.onnx`.** 기존 `CourseFollower`의 첫 `PathTask`는 요철·계단을 지난 뒤 지그재그 벽 사이의 통로 중심을 차례로 추종한다. 이어 두 `PoseTask`로 공 뒤에 정렬하고 `PushTask`로 골대 방향으로 밀며, 마지막 `PathTask`로 낮은 허들과 결승선까지 이동한다. 명령 `(vx, vy, ωz)`은 고정 계단 ONNX에 전달된다. [기본 드라이버 구현](kw_rl_termprj_2026/mission/src/k1_course/follower.py)

CPU에서 기본 `CourseCfg()`, 기본 속도 배율 1.0, 표준 스폰, 스폰 노이즈 0, 명시 시드 없음, 기본 랩 제한 600초로 각 1환경을 실행했다. 한 실행은 headless 기본값으로 낙상 시 즉시 종료하고, 다른 실행은 `--fall respawn`으로 시뮬레이션 1초 뒤 자동 리스폰한다. 공식 채점 CSV의 `split_1_rough_s`부터 `split_4_hurdles_s`까지는 순서대로 인정된 체크포인트 기록이며, `goal_scored`는 실제 공의 득점 판정이다. 세 번째 체크포인트가 비어 있으면 네 번째 체크포인트도 비어 있으므로, 해당 경우 허들 통과 여부는 종료 위치 및 로그와 함께 확인한다.

| 실행 조건 | CP1 요철 | CP2 계단 | CP3 득점 | CP4 낮은 허들 | 결승선 | 벽 접촉 / 리스폰 |
|---|---:|---:|---:|---:|---|---:|
| 낙상 시 종료 | 18.18초 | 37.28초 | 76.46초 | 101.06초 | **공식 완주 106.18초** | 0 / 0 |
| 자동 리스폰 허용 | 18.26초 | 36.66초 | 득점 없음 | 채점 순서상 미집계 | 105.06초에 `(0.04, −1.01) m`로 결승선을 지났으나 공식 DNF | 4 / 0 |

표의 시간은 출발선 통과 기준 누적 시뮬레이션 시간이다. 완주한 실행은 이후 높은 허들 보너스에서 시간 제한에 도달했다. 두 실행 모두 리스폰은 0회였고 명시 시드를 사용하지 않았으므로, 이 결과만으로 리스폰 설정이 득점 차이를 만들었다고 판단할 수 없다. [낙상 종료 CSV](kw_rl_termprj_2026/mission/logs/course_reference/cpu-07/official.csv) · [낙상 종료 로그](kw_rl_termprj_2026/mission/logs/course_reference/cpu-07/official.log) · [자동 리스폰 CSV](kw_rl_termprj_2026/mission/logs/course_reference/cpu-07/respawn.csv) · [자동 리스폰 로그](kw_rl_termprj_2026/mission/logs/course_reference/cpu-07/respawn.log)

## 2단계 상위 환경 CPU 전이 검증

**CPU-08 · `NavigationEnv` + 고정 `k1_stairs.onnx`.** 미션 소스 `6ebcef6` 위에 `navigation_env.py`와 공유 보행 명령 경로를 추가한 작업 트리에서 실행했다. CPU 1환경 및 2환경, 시드 0, 기본 목표 `(1.5, 0.0) m`의 도달 반경 `0.20 m`를 사용했다. PPO 대신 고정 상위 액션을 입력했다. 로봇은 50 Hz 보행 ONNX로 구동했고 각 상위 스텝은 최대 5번의 보행 스텝으로 구성했다.

| 검증 | 입력과 절차 | 결과 |
|---|---|---|
| 정지 | 표준 스폰에서 상위 액션 `[0, 0, 0]`을 5개 하위 스텝 동안 적용 | 목표 거리 `1.500164 m`, 보상 `−0.001164`, 종료 없음. |
| 목표 접근·도달 | 정지 시험 직후 상위 액션 `[1, 0, 0]`으로 전진 `0.65 m/s`를 명령 | 24번째 전진 상위 스텝의 세 번째 하위 스텝에서 도달. 리셋 전 거리는 `0.194841 m`, 보상 `+1.034663`. 리셋 직후 목표 거리는 `1.50 m`. |
| 벽 접촉 | `(1.1, 0.50) m`에 북향으로 배치하고 북쪽 벽 방향으로 전진 명령을 적용 | 첫 상위 스텝에서 접촉 시작 1회, 접촉 보상 `−0.20`, 총 보상 `−0.188419`, 종료 없음. |
| 낙상 | 스폰 `x=0.4 m`에서 기본 몸통 높이를 `0.47 m` 낮추고 정지 명령 | 첫 하위 스텝에서 낙상 종료. 낙상 보상 `−1.0`, 총 보상 `−1.035908`. |
| 2환경 시간 제한·부분 리셋 | 최대 3 상위 스텝의 두 환경을 구동하고 환경 0의 상위 카운터만 앞당김 | `done=[1, 0]`, `time_outs=[True, False]`. 환경 0의 명령과 관절 액션이 초기화됐고, 환경 1의 자세·관측·명령은 해당 스텝의 물리 진행 후 상태를 유지했다. 이어 환경 0만 첫 하위 스텝에서 낙상시켰을 때도 하위 스텝 수가 `[1, 5]`로 기록됐다. |
| 보행 입력·PPO 시간 제한 계약 | 학습과 위상 동기화 평가 경로에 같은 상태와 명령을 적용. RSL-RL 5.0.1에는 합성 timeout 전이를 전달 | 80차원 ONNX 입력이 일치했다. RSL-RL은 timeout에 행동 직전 가치 `V(s)`를 사용했다. 보상 1, 가치 2, `γ=0.9`에서 저장 보상은 `2.8`이었고 일반 종료 보상은 `1.0`이었다. |

전체 테스트 22개가 통과했다. 기존 직진 드라이버도 공식 실행기로 재실행해 출발, 벽 접촉 0회, 랩 제한 DNF와 CSV 출력을 확인했다. [전이 수치 로그](kw_rl_termprj_2026/mission/logs/navigation_stage2/transitions.log) · [테스트 로그](kw_rl_termprj_2026/mission/logs/navigation_stage2/pytest.log) · [직진 회귀 CSV](kw_rl_termprj_2026/mission/logs/navigation_stage2/straight-driver.csv)

## 3단계 CPU PPO 학습·복원·ONNX 검증

**CPU-09 · 평지 목표 상위 PPO.** CPU 2환경, 시드 0, 목표 `(1.5, 0.0) m`, 상위 5초 에피소드, 기존 `k1_stairs.onnx` 고정. RSL-RL 5.0.1의 일반 PPO로 업데이트당 환경별 상위 전이 16개를 수집했다. actor와 critic은 각각 정규화와 `(64, 64)` ELU MLP를 사용했다. PPO 5 epochs, 미니배치 4개, Gaussian 초기 표준편차 0.5, TensorBoard 로컬 기록을 사용했다.

| 검증 | 실행 결과 |
|---|---|
| 초기 학습 | 10회 업데이트, 실제 상위 전이 320개. actor와 critic의 최대 MLP 가중치 변화는 각각 `0.0449543`, `0.0345589`. 마지막 value loss `0.002144`, surrogate loss `−0.064923`, 로그의 완료 에피소드 평균 보상 `0.153771`. |
| 체크포인트 복원 | `train/model_9.pt`로부터 새 프로세스에서 actor·critic·정규화·Adam을 복원했다. Adam의 저장 학습률 `1.5e−5`를 적응 스케줄에 다시 적용한 뒤 반복 번호 10에서 PPO를 한 번 더 업데이트했다. Adam 스텝 `200 → 220`, actor와 critic 최대 가중치 변화 `0.0083293`, `0.0061496`. 마지막 value loss `0.001898`, surrogate loss `−0.052173`, 전이당 항목 합산 평균 보상 `0.004505`. 두 실행의 기록된 손실과 보상 항목은 모두 유한했다. |
| ONNX | `resume-verified/model_10.pt`의 정규화 포함 actor를 내보냈다. 실제 CPU 롤아웃 16개와 합성 관측 16개 및 단일 배치로 비교했다. 최대 절대 오차는 raw actor 출력 `2.86e−6`, 스케일링한 속도 명령 `4.17e−7`. |
| 공식 실행기 연결 | `--navigation-onnx`와 하위 `k1_stairs.onnx`로 기본 코스의 표준 스폰에서 출발했다. 시작 노이즈 0, 시드 0. `x=1.0 m` 출발선을 통과하고, 출발선 이후 **검증용으로 설정한 3초 랩 제한**에 도달해 `(1.18, −0.11) m`에서 `lap timeout` DNF로 CSV를 기록했다. 벽 접촉 0회, 리스폰 0회, 공식 체크포인트 0개. 이 실행의 범위는 상위 ONNX 제어와 공식 CSV 연결이다. |

코스·전이 회귀 테스트 23개가 통과했다. 새 테스트는 상위 ONNX 드라이버가 하위 5스텝에 한 번씩 명령을 바꾸고 리스폰 시 직전 명령을 초기화하는지 확인했다. [학습 로그](kw_rl_termprj_2026/mission/logs/navigation_stage3/train.log) · [복원 로그](kw_rl_termprj_2026/mission/logs/navigation_stage3/resume-verified.log) · [ONNX 비교](kw_rl_termprj_2026/mission/logs/navigation_stage3/export-verified.log) · [공식 CSV](kw_rl_termprj_2026/mission/logs/navigation_stage3/course-verified.csv) · [테스트 로그](kw_rl_termprj_2026/mission/logs/navigation_stage3/pytest-final.log)

**CPU-10 · CPU 추가 학습 확인.** 공식 실행 검증을 준비하는 동안 복원 체크포인트에서 같은 설정으로 24회 업데이트를 추가했다. `extended/model_34.pt`는 누적 상위 전이 1,120개와 Adam 스텝 700을 기록했다. 마지막 완료 에피소드 평균 보상은 `0.442883`이며 추가 롤아웃에서 목표 도달 보상은 0이었다. 단계별 환경 검증과 성능 평가를 거쳐야 학습 성능을 판정할 수 있다. [추가 학습 로그](kw_rl_termprj_2026/mission/logs/navigation_stage3/extended.log) · [TensorBoard 수치와 체크포인트 확인](kw_rl_termprj_2026/mission/logs/navigation_stage3/verification.log)

## 4단계 커리큘럼 CPU 검증

**CPU-11 · 29차원 상위 PPO와 고정 ROBOTIS `k1_stairs.onnx`.** 미션 `6ebcef6` 작업 트리, 기본 `CourseCfg()`, CPU에서 실행했다. 학습은 시드 0, 2환경, 환경당 4개 상위 전이(0.4초), PPO 업데이트 1회였다. 전체 실주행 표의 상위 정책은 이 **평지 전이 8개로 업데이트한 동일한 결정론적 actor**다. 각 실험의 하위는 고정 계단 ONNX이고 상위 결정 주기는 0.1초다. 명령·체크포인트 경로는 [진행 기록](PROGRESS.md#4단계-구현과-재현-명령)에 있다.

| 구현 검증 | 실제 절차와 결과 |
|---|---|
| 평지 학습 및 구간 전환 | 29차원 actor·critic을 새로 학습해 MLP 최대 변화 `0.002582 / 0.003244`를 기록했다. 별도 복원 시험에서 평지 체크포인트를 코너로 불러와 8전이를 더 수집하고 1회 업데이트했다. 최대 변화는 `0.0002704 / 0.0002403`이었다. 코너 복원 모델은 아래 주행에 사용하지 않았다. |
| ONNX | 새 평지 actor의 정규화를 포함해 실제 관측 16개·합성 입력 16개·단일 배치를 비교했다. 전체 최대 절대 차이는 actor `5.72e−6`, 속도 명령 `1.21e−6`였다. 최초 검사에서 합성 입력 1개가 절대허용오차 `1e−6`와 상대허용오차 `1e−5`의 결합 범위를 벗어났다. 새 계약의 합성 입력만 절대허용오차를 `3e−6`로 조정했다. 실제 롤아웃에는 기존 허용오차를 적용했고 통과했다. 기존 15차원 3단계 체크포인트도 다시 내보내 최대 속도 명령 차이 `4.17e−7`을 확인했다. |
| 구간 판정·리셋 | 구간마다 CPU 2환경에서 시작 위치·방향을 확인하고, 한 로봇을 목표나 판정선에 배치한 뒤 실제 보행 스텝과 물리를 실행했다. 축구에서는 공이 선에 걸친 상태와 공 전체가 선을 넘은 상태를 구별했다. 전체 랩에서는 CP 누락 DNF와 순서대로 CP1~4를 거친 성공을 각각 발생시켰다. 종료한 행만 로봇·공·진행 상태를 초기화하고 다른 행은 계속 주행했다. 이 검사의 성공 횟수는 정책 주행 성적에 포함하지 않는다. |

[평지 학습](kw_rl_termprj_2026/mission/logs/navigation_stage4/flat.log) · [코너 복원](kw_rl_termprj_2026/mission/logs/navigation_stage4/corner-verified.log) · [새 ONNX 수치 비교](kw_rl_termprj_2026/mission/logs/navigation_stage4/export-verified.log) · [기존 모델 재검증](kw_rl_termprj_2026/mission/logs/navigation_stage4/legacy-check.log) · [전체 회귀 테스트](kw_rl_termprj_2026/mission/logs/navigation_stage4/pytest-final.log)

**평지 진급 평가.** 출발 위치 오차 ±0.05 m, 방향 오차 ±0.10 rad에서 목표 `(1.15, 0) m`의 0.20 m 이내에 도달하는지 평가했다. 각 시드의 시간 예산은 리셋 후 시뮬레이션 7초다.

| 시드 | 종료 좌표 (x, y), m | 종료 | 벽 접촉 시작 횟수 |
|---:|---:|---|---:|
| 101 | (−0.004, −0.011) | 시간 초과 | 0 |
| 102 | (−0.023, 0.024) | 시간 초과 | 0 |
| 103 | (−0.474, 0.988) | 시간 초과 | 5 |
| 104 | (0.539, 0.347) | 시간 초과 | 14 |
| 105 | (0.211, 0.760) | 시간 초과 | 4 |

성공 0/5, 벽 접촉이 있었던 에피소드 3/5, 낙상 0/5다. 진급 기준인 성공 4회 이상, 벽 접촉·낙상 각 1회 이하를 충족하지 못해 평지에 유지한다. 접촉 시작 횟수는 학습 환경의 접촉 상태가 꺼졌다 다시 켜진 횟수다. 공식 심판은 0.3초 간격을 적용해 별도로 집계한다. [시드별 시작·종료 좌표, 정책 해시, 판정 JSON](kw_rl_termprj_2026/mission/logs/navigation_stage4/flat-evaluation.json)

**개별 구간에서 실제로 걸은 결과.** 시드 101을 고정하고 매번 해당 구간에서 새로 시작했다. 로봇과 공을 종료 위치로 이동시키는 조작 없이 동일한 평지 상위 ONNX와 고정 계단 ONNX로 성공·낙상·시간 초과까지 실행했다.

| 연습 구간 | 실제 시작 (x, y), m | 실제 종료 (x, y), m | 시뮬레이션 시간과 종료 이유 | 벽 접촉 시작 횟수 |
|---|---:|---:|---|---:|
| [벽·코너](kw_rl_termprj_2026/mission/logs/navigation_stage4/corner-101.json) | (8.45, -0.00) | (9.43, 1.09) | 2.74초 · 목표 도달 | 0 |
| [지그재그](kw_rl_termprj_2026/mission/logs/navigation_stage4/zigzag-101.json) | (9.30, 9.33) | (9.78, 6.43) | 60.00초 · 시간 초과 | 122 |
| [계단](kw_rl_termprj_2026/mission/logs/navigation_stage4/stairs-101.json) | (9.30, 0.90) | (9.41, 2.16) | 3.66초 · 낙상 | 5 |
| [낮은 허들](kw_rl_termprj_2026/mission/logs/navigation_stage4/hurdles-101.json) | (-0.03, 7.70) | (-0.47, 11.26) | 40.00초 · 시간 초과 | 82 |
| [공 밀어 득점](kw_rl_termprj_2026/mission/logs/navigation_stage4/soccer-101.json) | (1.17, 9.45) | (1.24, 8.98) | 30.00초 · 시간 초과 | 19 |

코너는 이 시드에서 목표에 도달했다. 지그재그는 돌출벽 뒤의 목표에 도달하지 못했고 계단은 오르다가 낙상했다. 낮은 허들은 CP4 뒤 목표에 도달하지 못했고 축구는 득점하지 못했다. 독립 구간의 표본은 각각 1회다.

**공식 출발점에서 연속 주행한 결과.** 기본 코스, headless 1환경, 시드 101, 스폰 노이즈 0.05 m, 낙상 시 DNF, 기본 랩 제한 600초와 공식 정체 판정을 사용했다. 평지 모델에 전체 코스 목표와 공식 CP 진행도를 입력했다. 출발선은 통과했으나 **CP1 요철을 통과하기 전에 `(−0.23, −1.74) m`에서 `stuck (no progress)`로 DNF**였다. 심판의 정체 기준은 40초 동안 기준 위치에서 0.5 m를 넘게 벗어나지 못하는 것이다. 공식 CP1~4 기록은 모두 비어 있고 득점 0, 완주 0/1, 벽 접촉 51회, 리스폰 0회다. 계단·지그재그·축구·허들의 독립 시작 시험은 위 표에 기록했다. 이 실행은 전이 8개의 초기 정책 평가이며 6단계 Baseline 본학습과 7단계 원인 분석이 남는다. [공식 CSV](kw_rl_termprj_2026/mission/logs/navigation_stage4/course.csv) · [상·하위 정책과 주행 로그](kw_rl_termprj_2026/mission/logs/navigation_stage4/course.log)

## 5단계 CPU 배치 검증

**CPU-12 · 보행 출력 동등성.** 평지 4환경, 시드 101에서 고정 `k1_stairs.onnx`를 원본 배치 1로 실행했다. 정지·전진·횡이동과 회전이 포함된 서로 다른 상위 고정 명령을 13회 유지하면서 50 Hz의 실제 80차원 입력을 수집했다. 동일한 입력의 마지막 1·16·64·256행을 각 모델에서 원본의 행별 호출과 동적 배치의 단일 호출에 각각 넣고 23개 관절 출력을 모두 대조했다. 평지 ONNX에도 같은 입력을 재생했다. 원본 두 파일의 실행 전후 SHA-256은 일치했다.

| 정책의 최대 절대 차이 | 1행 | 16행 | 64행 | 256행 |
|---|---:|---:|---:|---:|
| 계단 | 0 | 2.98e−8 | 2.38e−7 | 1.19e−7 |
| 평지 | 0 | 1.19e−7 | 1.19e−7 | 2.38e−7 |

**CPU-13 · 실제 시뮬레이션 처리량.** 시드 101, 기본 전체 코스의 공식 출발점에서 각 규모를 별도 프로세스로 실행했다. 상위 입력은 정규화 명령 `[1,0,0]`, 하위는 동적 배치 `k1_stairs.onnx`다. CPU 코어 0–3, OMP·OpenBLAS 스레드 1. 상위 2스텝 예열 후 8스텝(환경당 시뮬레이션 0.8초)의 물리·보행·거리 관측·랩 판정을 포함해 처리량을 측정했다. 추론 열은 실제 배치 하나를 20회 반복한 평균이다. CPU 메모리는 전체 프로세스 최고 RSS다. 측정은 규모당 1회이며 일부 회차에는 다른 코어에서 회귀 테스트도 실행했다.

| 실제 병렬 환경 | 상위 전이/초 | 유효 보행 전이/초 | 원본 행별 추론 ms/배치 | 동적 추론 ms/배치 | CPU RSS MiB |
|---:|---:|---:|---:|---:|---:|
| [1](kw_rl_termprj_2026/mission/logs/navigation_stage5/cpu-1.json) | 4.26 | 21.30 | 0.041 | 0.031 | 1932 |
| [16](kw_rl_termprj_2026/mission/logs/navigation_stage5/cpu-16.json) | 21.28 | 106.42 | 0.390 | 0.072 | 1936 |
| [64](kw_rl_termprj_2026/mission/logs/navigation_stage5/cpu-64.json) | 26.54 | 132.71 | 1.119 | 0.171 | 1950 |
| [256](kw_rl_termprj_2026/mission/logs/navigation_stage5/cpu-256.json) | 30.01 | 150.03 | 9.744 | 3.075 | 2009 |

각 규모에서 별도 점검으로 0번 로봇을 `(1.1, 0.5) m`에 북향으로 배치하고 벽 쪽으로 전진시켰다. 전방 거리 약 0.096 m와 벽 접촉 시작 1회를 관측했다. 0번만 시간 제한에 도달하게 해 해당 행의 명령·카운터·출발 위치 초기화를 확인했고 다른 행의 에피소드 카운터는 한 스텝 증가했다. 측정 주행은 위치를 다시 전체 리셋한 뒤 실행했다. 이 실험의 측정 대상은 인프라 처리량이며 PPO 학습이나 네 체크포인트 완주 시험은 이후 6단계에서 수행한다.

**CPU-14 · Warp 거리 관측.** 4환경에서 요철·계단·지그재그 벽·낮은 허들 앞에 측정점을 두고, 행 순서를 바꿔 2회 비교했다. 같은 장면의 CPU MuJoCo와 CPU Warp가 산출한 9개 거리·높이 입력의 최대 차이는 `1.20e−6 m` 이내였다. 전체 회귀 테스트 33개 통과. 로컬 CUDA 진입점은 NVIDIA 장치와 CUDA provider가 없어 초기화에서 종료했다. GPU VRAM·전송 시간·속도 측정값은 아직 없다. [테스트 로그](kw_rl_termprj_2026/mission/logs/navigation_stage5/pytest-final.log) · [로컬 CUDA 확인](kw_rl_termprj_2026/mission/logs/navigation_stage5/local-cuda.log)

## 5단계 GPU 배치 검증

**GPU-01 · OVHcloud NVIDIA A10, 1환경.** 사용자 터미널에서 원격 실행한 결과 JSON을 기준으로 기록했다. Ubuntu 24.04.4 LTS, NVIDIA 드라이버 595.112.07, PyTorch 2.15.0+cu132, ONNX Runtime 1.32.0, MuJoCo 및 MuJoCo Warp 3.5.0, Warp 1.12.0, 시드 101, 전체 코스 설정, 고정 `k1_stairs.onnx`를 사용했다. 상위 8스텝을 측정했으며 벽 접촉·리셋은 별도 점검으로 재현했다. 이 실행에서 훈련은 수행하지 않았다.

| 측정 항목 | GPU 1환경 |
|---|---:|
| ONNX CUDA I/O Binding | 활성 |
| CPU 원본 대비 관절 출력 최대 절대 차이 | 4.17e−7 |
| CPU 광선 대비 최대 절대 차이 | 2.38e−7 m |
| 전방 벽 거리, 접촉 시작, 리셋 행 | 0.096 m, 1회, 0번 |
| 상위 전이 / 보행 전이 | 20.89 / 104.45회/초 |
| GPU 상주 입력 보행 추론 / 배치 광선 | 0.303 / 0.524 ms |
| H→D 입력 / D→H 출력 단독 복사 | 0.0117 / 0.0114 ms |
| 측정 시점 장치 메모리 사용량 / 가용 총량 | 496.25 / 22589.625 MiB |

서버 아티팩트는 `~/k1-stage5/mission/logs/navigation_stage5/gpu-1-curand.json`과 같은 이름의 `.log`다. 첫 실행의 CUDA 커널 컴파일은 처리량 측정 구간 앞에서 발생했다. 다른 배치 규모의 결과는 아래에 기록했다.

**GPU-02 · 같은 OVHcloud A10, 16환경.** 전체 코스, 시드 101, 같은 CUDA I/O Binding 및 하위 정책. 상위 8스텝으로 전이 128개를 0.4765초에 처리했다. 전방 벽 거리 0.096 m, 접촉 시작 1회, 리셋 행 0번을 확인했다. 나머지 행은 진행을 유지했다.

| 측정 항목 | GPU 16환경 |
|---|---:|
| CPU 대비 관절 출력 / 광선 최대 차이 | 5.96e−7 / 5.36e−7 m |
| 상위 전이 / 보행 전이 | 268.60 / 1343.01회/초 |
| GPU 상주 입력 보행 추론 / 배치 광선 | 0.293 / 0.550 ms |
| H→D 입력 / D→H 출력 단독 복사 | 0.0125 / 0.0127 ms |
| 측정 시점 장치 메모리 사용량 / 가용 총량 | 496.25 / 22589.625 MiB |

서버 결과는 `~/k1-stage5/mission/logs/navigation_stage5/gpu-16.json`과 `gpu-16.log`다. CPU-13과 같은 배치의 상위 전이율은 21.28회/초였다. GPU 수치는 짧은 단일 롤아웃 기준이며 PPO 업데이트는 포함하지 않는다.

**GPU-03 · 같은 OVHcloud A10, 256환경.** 시드 101, 전체 코스, 고정 `k1_stairs.onnx`와 CUDA I/O Binding을 사용했다. 상위 8스텝으로 2,048개 전이를 0.9140초에 처리했다. 전방 벽 거리 0.096 m와 접촉 시작 1회를 관측했고, 0번 행만 리셋됐다.

| 측정 항목 | GPU 256환경 |
|---|---:|
| CPU 대비 관절 출력 / 광선 최대 차이 | 7.15e−7 / 5.96e−7 m |
| 상위 전이 / 보행 전이 | 2240.65 / 11203.27회/초 |
| GPU 상주 입력 보행 추론 / 배치 광선 | 0.149 / 0.540 ms |
| H→D 입력 / D→H 출력 단독 복사 | 0.0207 / 0.0130 ms |
| 측정 시점 장치 메모리 사용량 / 가용 총량 | 912.25 / 22589.625 MiB |

서버 결과는 `~/k1-stage5/mission/logs/navigation_stage5/gpu-256.json`과 `gpu-256.log`다. `bash -se`와 `pipefail`로 실행한 순차 명령이 256환경까지 도달했으므로 선행 64환경 명령은 종료 코드 0으로 끝났다. 64환경의 상세 수치는 서버 JSON 회수 후 추가한다. 위 수치는 짧은 롤아웃이며 PPO 처리량은 6단계에서 측정한다.

## 6단계 평지 Baseline 학습

**GPU-04 · PPO 학습·저장 점검.** OVHcloud NVIDIA A10, 평지 구간, 시드 0, 256환경, 환경당 16스텝, PPO 3회 업데이트. 29차원 상위 관측에서 3축 명령을 학습하고 고정 `k1_stairs.onnx`를 보행에 사용했다. 상위 전이 12,288개, 업데이트별 처리량 2,061 / 2,489 / 2,332 전이/초. actor·critic MLP 최대 파라미터 변화는 각각 0.0025341 / 0.0024962였다. 세 업데이트의 목표 도달 보상은 모두 0이었다. 이 실행은 학습 경로와 저장 검증이며 고정 시드 진급 평가는 이후에 수행한다. 서버 체크포인트는 `~/k1-stage5/mission/logs/navigation_stage6/flat-smoke-20261205T061736Z/model_2.pt`다.

**GPU-05 · 평지 Baseline 진급 평가.** GPU-04의 체크포인트에서 상위 PPO 업데이트를 100회 추가하는 실행을 거쳐 내보낸 정책을 기존 CPU 평가 경로에서 시드 101~105로 평가했다. 각 에피소드의 시간 예산은 상위 70스텝이다. 목표 도달 5/5, 벽 접촉 0/5, 낙상 0/5로 코너 진급 기준을 충족했다. 시드 순서대로 도달 시간은 1.88 / 1.90 / 1.82 / 1.78 / 1.84초이며 평균은 1.844초다. 이 결과의 범위는 고정 시드 평지 평가다. 서버 경로는 `~/k1-stage5/mission/logs/navigation_stage6/flat-baseline-20261205T061912Z/`이며, `policy.onnx` SHA-256은 `95af31893f762dca1dc381bf875c3a468c6d85f1d1f21568ab08b4898a2371a2`다. 다음 코너 학습 후 같은 정책으로 평지도 재평가한다.

**GPU-06 · 코너 학습 후 평지 재평가.** `corner-baseline-20261205T062628Z/policy.onnx`를 기존 평지 조건과 동일한 시드 101~105에서 평가했다. 목표 도달은 5/5에서 3/5, 벽 접촉 에피소드는 0/5에서 2/5로 변했고 낙상은 0/5를 유지했다. 시드 101·102는 7초 시간 초과였으며 종점 x는 3.407 m와 3.514 m, 벽 접촉 시작은 4회와 6회였다. 구간 중 목표 반경에 들어갔는지와 최초로 벗어난 궤적은 종점 로그만으로 판단할 수 없다. 시드 103·104·105는 각각 1.88 / 1.84 / 2.04초에 성공했다. 상위 ONNX SHA-256은 `8e2341c7420c0d104eec7d02f7d7afad1577eb32cb3d738771b9633c47a91ea7`다. 서버 결과는 같은 실행 디렉터리의 `eval-flat.json`에 있다. 동일 ONNX의 `eval-corner.json`에서는 시드 101~105 모두 목표에 도달했고 벽 접촉과 낙상은 각각 0/5였다. 코너 도달 시간은 시드 순서대로 2.38 / 2.34 / 2.32 / 2.26 / 2.40초였다. 코너 기준은 통과했지만 이전 평지 기준은 유지하지 못했다. 평지 체크포인트의 코너 성적은 아직 측정하지 않았다.

**지그재그 GPU 수치 오류 진단.** 코너 체크포인트로 재시작한 지그재그에서 환경 191번, 상위 에피소드 스텝 445, 하위 스텝 인덱스 3의 MuJoCo Warp 물리 실행 직후 `qpos`가 최초 검사 실패 항목이었다. 하위 ONNX 입력·출력은 직전 검사를 통과했다. 실패한 실행의 모델은 보존하고 원래 코너 체크포인트를 복구 재실행의 시작점으로 쓴다. 수치 오류는 일반 낙상·시간 초과와 별도 결과로 기록하며 평가에서 발생하면 진급에 실패한다.

**CPU-15 · 코너 정책의 전체 코스 출발 재현.** 사용자 GUI 관찰 후 GPU-06과 SHA-256이 같은 상위 ONNX를 로컬 기본 코스에서 재실행했다. CPU 1환경, 시드 101, 스폰 노이즈 0, GUI 기본값과 같은 수동 리스폰 모드 및 고정 계단 ONNX를 사용했다. `run_course.py`의 제어 명령과 몸체 속도를 10 Hz로 기록하고 시뮬레이션 10초에서 종료했다. 100개 상위 명령 모두 전진 0.65 m/s, 횡이동 +0.25 m/s로 상한에 붙었다. 첫 벽 접촉 관측은 4.7초의 (2.98, 0.36) m였다. 센서가 접촉을 표시한 상위 샘플은 17개였고 접촉 중에도 두 축 명령은 최대치였다. 9.9초에는 (6.06, 0.07) m였고 CP1은 아직 기록되지 않았다. 이번 재현은 반복 접촉과 명령 포화를 확인했으며 GUI에서 보고한 완전 정체나 낙상은 이 10초 동안 재현되지 않았다. [명령·자세·접촉 기록](kw_rl_termprj_2026/mission/logs/navigation_stage6/gui-diagnostic/corner-seed101.csv) · [실행 로그](kw_rl_termprj_2026/mission/logs/navigation_stage6/gui-diagnostic/corner-seed101.log) · [재현 스크립트](kw_rl_termprj_2026/mission/logs/navigation_stage6/gui-diagnostic/replay_trace.py)

**사용자 GUI 비교 관찰.** 고정 `k1_stairs.onnx`에 기존 `StraightDriver`를 연결했을 때, 사용자는 요철에서 몸체가 중앙을 벗어나거나 방향이 틀어져도 다시 중앙과 진행 방향을 되찾는 동작을 관찰했다. 이 드라이버는 코스 좌표의 횡오차와 yaw로 회전을 보정하고, 전진 0.5 m/s와 횡이동 0 m/s를 지시한다. 사용자 관찰은 CPU-15의 PPO 명령 포화 기록과 함께 보존한다. 두 제어기는 전진 명령도 달라 이 비교에는 방향 보정과 속도의 영향이 함께 들어 있다. 접촉률과 회복 시간은 아직 동일 조건에서 정량 대조하지 않았다.

## 학습·평가 실험 양식

- **실험 ID / 목적 / 구분**. Baseline, 개선 방법 또는 평가용 참고 드라이버.
- **주행 범위와 종료 기준**. 사용한 상위 명령 소스와 하위 정책, 시작 좌표와 방향, 주행 구간, 공식 체크포인트 여부, 도달·실패 좌표와 종료 조건.
- **코드 및 환경**. 커밋, 미커밋 변경 기록, 설정 파일, 명령, 의존성, 코스와 시작 조건, 하위 ONNX 해시.
- **학습 구성**. Observation, Action, Reward, 종료 조건, PPO 하이퍼파라미터, 시드, 환경 수, 상위 전이 수와 하위 물리 진행량, 체크포인트 경로.
- **자원**. 학습·평가 시간, GPU 모델·VRAM·사용량, 과금 확인 시점과 통화, 예상·실제 비용.
- **평가**. 평가 에피소드와 시드 목록, 완주·득점률, 완주 시간, 충돌 발생률·횟수, 낙상률, 이동 거리, 에피소드 보상, 샘플 효율, 학습 안정성, 일반화 평가 여부.
- **결과와 차이**. 로그·CSV·영상·체크포인트, 실패 원인, 이전 실험과 바뀐 조건 및 비교 해석.

**GPU-07 · 지그재그 수치 복구.** 2026-12-05 OVHcloud A10, 시드 0, 256환경 × 16스텝 × 100회. 서버 mission/에서 python -u scripts/train_navigation.py --device cuda:0 --resume logs/navigation_stage6/corner-baseline-20261205T062628Z/model_202.pt --stage zigzag --iterations 100 --output logs/navigation_stage6/zigzag-recovery-20261205T070805Z 실행. 203~302회차 완료, 학습 로그 경과 3분 17초. 같은 이름의 .log에 K1_NUMERICAL_RESET 3건. 환경/상위 에피소드 스텝/하위 인덱스/마지막 xy(m)는 62/217/4/(6.1965,8.9713), 137/264/2/(6.1895,8.9712), 54/210/4/(6.1948,8.9651). 서버 최종 체크포인트는 ~/k1-stage5/mission/logs/navigation_stage6/zigzag-recovery-20261205T070805Z/model_302.pt. 진급 평가 미실행.

**GPU-07 체크포인트의 CPU 진급 평가.** 2026-12-05 서버 mission/에서 scripts/export_navigation.py로 model_302.pt를 policy.onnx로 내보내고 scripts/evaluate_curriculum.py policy.onnx --stage {flat,corner,zigzag}를 각 구간에서 실행했다(시드 101~105). 32개 관측에서 PyTorch 대비 속도 명령 최대 절대 오차 4.32e−7. 평지 성공 5/5·벽 접촉 0/5, 코너 성공 5/5·벽 접촉 3/5, 지그재그 성공 0/5·벽 접촉 5/5. 전 구간 낙상·수치 오류 0. 지그재그 5회 모두 60초 시간 초과, 벽 접촉 시작 16/13/15/16/12회. CPU 결과·정책·체크포인트는 로컬 mission/logs/navigation_stage6/zigzag-recovery-20261205T070805Z/에도 보존했다. 이전 서버 자료 zigzag-baseline-20261205T064717Z-before-corner.json을 확인한 결과 평지 학습 직후 코너 성공 5/5·충돌 0/5였다.

### CPU-16 · 상위 PPO 실패 재현과 두 번째 돌출벽 보상 검증

2026-12-05 로컬 CPU에서 시드 101, 고정 계단 보행 ONNX, 10 Hz 상위/50 Hz 하위 제어로 실행했다. 기존 참고 정책은 GPU-07의 `model_302.pt`에서 내보낸 ONNX다. 새 PPO 학습은 이 실험의 범위 밖이다. [실행 스크립트](kw_rl_termprj_2026/mission/scripts/audit_navigation_rewards.py) · [8개 궤적 검산](kw_rl_termprj_2026/mission/logs/navigation_stage6/reward-audit-01/checks.json) · [궤적 및 점수 그림](kw_rl_termprj_2026/mission/logs/navigation_stage6/reward-audit-01/trajectory-returns.png)

- **평지·지그재그 재현.** 기존 평가와 동일한 시작 방식으로 상위 ONNX를 실행해 두 구간 모두 원본 JSON의 시드 101 종점(허용 오차 1e−5 m), 접촉 수, 종료 종류를 확인했다. 평지는 목표 도달·무접촉, 지그재그는 60초 시간 초과·접촉 시작 16회·종점 (6.1851, 8.9510) m였다. 첫 접촉은 4.7~4.8초 전이였다. 10~60초의 500개 명령 모두 vx=0.65, vy=+0.25 m/s. 전방·우측·좌측 광선의 해당 기간 평균은 0.152 / 2.649 / 0.243 m였다. 명령을 실제 yaw로 세계 좌표계에 돌리면 476/500개에서 남북 성분이 음수였고 열린 틈은 북쪽이었다. 몸체 위치는 x=6.155~6.212, y=8.934~9.023 m에 머물렀다.
- **요철.** 실제 기본 코스의 전체 랩 모드에서 (0.75, 0) 동향으로 시작해 출발선을 건너도록 했다. 같은 초기 상태에서 참고 ONNX와 시험용 직진 명령을 각각 23.5초간 실행했다. 참고 정책은 12.7초에 CP1, 13.2초에 회복선 x=8.53을 넘고 23.5초에 CP2까지 기록했다. 요철 내(상위 스텝 시작 x 기준) 벽 접촉 시작은 6회였다. 시험용 명령은 18.6초에 CP1, 19.0초에 회복선을 넘었고 요철 내 접촉 시작은 7회였다. 두 행 모두 정해 둔 시간 예산으로 종료됐다. 평지 한 회 성공과 긴 요철 구간에서의 무접촉 통과는 별도 지표다.
- **관측·보상·종료 검산.** 각 스텝의 코스 좌표·yaw·현재 CP로 목표의 몸체 좌표와 거리를 독립 계산했다. CP가 바뀌지 않은 전이는 실제 이동에 따른 거리 변화와 진행 보상도 대조했다. 8개 궤적의 최대 절대 오차는 1.2e−6 미만이었다. 매 전이에서 항목별 보상 합이 실제 보상과 일치했고, 종료 좌표는 자동 리셋 전 terminal_xy를 사용했다. 이 범위에서 데이터 생성 오류를 확인하지 못했다.
- **동일 조건 행동 비교.** 두 번째 벽 끝 근처 (6.689, 10.137) m, 서향, 각 12초·120 상위 스텝. 전신 qpos·qvel, 보행 및 상위 초기 관측의 결합 해시가 네 경우 같았다. 상위 명령만 시험용으로 지정했다. 열린 쪽에서 벽 중심 평면을 지나 서쪽 확인선에 도달한 최초 전이에만 보너스를 적용했다. 추가 물리 재생에서 통과 시 로봇 충돌 형상의 보수적 경계와 벽 서쪽 면 사이 여유는 무접촉 0.135 m, 복구 0.132 m였다. 아래 전이 수에는 통과 뒤 정지 구간도 포함된다. 원래 CPU 평가처럼 이 짧은 진단의 마지막 전이는 시간 초과다.

| 실제 행동 | 접촉 시작 | 기존 할인 보상 | 통과 +1, 무접촉 추가 +1 | 통과 +5, 무접촉 추가 +1 |
|---|---:|---:|---:|---:|
| 무접촉 우회·통과 | 0 | 0.267 | 0.896 | 2.156 |
| 접촉 후 복구·통과 | 14 | −1.378 | −1.050 | 0.261 |
| 정지 | 0 | −0.047 | −0.047 | −0.047 |
| 벽을 향해 계속 전진 | 38 | −3.765 | −3.765 | −3.765 |

할인은 γ=0.99, 첫 전이 지수는 0이다. 통과 전이 인덱스는 115와 111이었다. 이 복구 궤적이 정지보다 높은 점수를 받으려면 통과 시점 기본 보너스가 약 4.06보다 커야 한다. +5는 이 데이터를 보고 택한 후보이고 다른 스폰·장애물·에피소드 길이에서 검증할 값이다. [점수 CSV](kw_rl_termprj_2026/mission/logs/navigation_stage6/reward-audit-01/score-comparison.csv)

재현은 mission/에서 다음처럼 새 출력 디렉터리로 실행한다. 원본 로그 디렉터리의 summarize.py와 plot_audit.py는 저장된 CSV를 다시 검산하고 그림을 만든다.

```bash
source ~/강화학습TermProject/kw_rl_termprj_2026/activate.sh
export WARP_CACHE_PATH=/tmp/k1-stage1-warp MPLCONFIGDIR=/tmp/k1-stage1-mpl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
policy=logs/navigation_stage6/zigzag-recovery-20261205T070805Z/policy.onnx
d=$(mktemp -d logs/navigation_stage6/reward-audit-XXXXXX)
for case in reference flat rough_reference rough clean recover stop push; do
  taskset -c 4-7 python -u scripts/audit_navigation_rewards.py "$case" --onnx "$policy" --output "$d" > "$d/$case.log" 2>&1 || break
done
```

### CPU-17 · 구간 보상 v1의 실제 전이 검증

2026-12-05 로컬 CPU에서 기본 코스·고정 ROBOTIS 보행 ONNX에 `section_v1`을 적용했다. 평지와 요철 참고 주행은 기존 GPU-07 상위 ONNX, 장애물별 비교는 속도 시험 명령을 사용했다. 점수는 환경이 매 전이 반환한 보상을 γ=0.99로 할인한 합이다. 허들·요철 항목 자체의 발생 횟수와 거리 합은 할인 없이 집계했다. [실행 코드](kw_rl_termprj_2026/mission/scripts/audit_navigation_rewards.py) · [검산 JSON](kw_rl_termprj_2026/mission/logs/navigation_stage6/section-v1-cpu/checks.json) · [두 번째 벽의 궤적과 점수](kw_rl_termprj_2026/mission/logs/navigation_stage6/section-v1-cpu/second-fin.png)

**지그재그.** 두 번째 돌출벽 앞에서 위치·방향이 같은 네 행동을 12초씩 시험했다. 시작점별로 초기 전신 위치·속도·상하위 관측의 해시가 같았다. 두 번째 시작점은 첫 시작점에서 (−0.12 m, +0.07 m, +0.08 rad) 옮겼다. 각 시작점에서 우회와 복구만 벽을 통과했고, +5 통과 보상은 각각 한 번, 무접촉 +1은 우회에만 한 번 발생했다. 원래 시작점의 네 주행과 요철 두 주행에서 CPU-16과 매 전이의 종료 xy와 접촉 수가 일치했다. 기본 보상 복원 오차의 최댓값은 6×10⁻⁸ 미만이었다.

| 같은 12초 동안의 행동 | 원래 시작점의 할인 보상 | 이동한 시작점의 할인 보상 |
|---|---:|---:|
| 무접촉 우회 | 2.156 | 2.533 |
| 접촉 후 복구·통과 | 0.261 | 0.723 |
| 제자리 정지 | −0.047 | −0.054 |
| 벽을 향해 계속 전진 | −3.765 | −4.793 |

**직진과 코너.** 평지 참고 ONNX는 무접촉으로 5.06초에 목표에 도착해 출구 가점 +1을 받았다. 같은 코너 시작 상태에서 아래 세 주행 모두 출구에 도착했다. 시간은 마지막 상위 스텝의 실제 하위 제어 횟수를 포함한다.

| 코너 접근 명령 | 출구까지 시간 | 벽 접촉 시작 횟수 | 할인 보상 |
|---|---:|---:|---:|
| 0.55 m/s, 벽 전에 회전 | 4.84초 | 0 | 2.012 |
| 0.32 m/s, 벽 전에 회전 | 6.08초 | 0 | 1.778 |
| 0.65 m/s, 접촉 뒤 회전 | 6.44초 | 8 | −0.018 |

**요철.** 같은 (0.75, 0) 동향 스폰에서 참고 상위 ONNX와 시험용 직진 명령 모두 CP1과 출구 뒤 회복선을 넘었다. 허용 자세·벽 여유 조건에서 새로 전진한 거리 보상은 각각 +5.491, +6.071이었다. 출구 이후에도 가점이 발생했다. 2환경 경계 시험으로 제자리, 후진 후 같은 위치까지 재전진, 방향·기울기·각속도·측면 여유 위반에서 해당 가점이 0임을 확인했다. 측면 여유 계산에는 몸체 중심과 어깨 폭을 사용한다.

**허들.** 세 개의 실제 낮은 허들 지형에 양발 접촉 센서를 연결했다. 표의 시도는 한 번의 허들 구간 주행이며 통과·접촉은 개별 허들 수다. 센서의 현재 접촉과 200 Hz 물리 스텝의 힘 이력을 함께 검사하고, 같은 허들의 접촉 비용은 한 번만 부과한다. 양발이 장애물을 벗어나고 안정 조건을 충족해야 순서대로 통과한다.

| 전진 명령 | 시드 | 발이 닿은 허들 | 안정 통과 | 그중 무접촉 | 주행 종료 |
|---|---:|---:|---:|---:|---|
| 0.25 m/s | 101 | 3 | 3 | 0 | 낙상 |
| 0.35 m/s | 104 | 3 | 3 | 0 | 시간 초과 |
| 0.45 m/s | 101 | 3 | 3 | 0 | 시간 초과 |
| 0.65 m/s | 101 | 3 | 2 | 0 | 시간 초과 |

착지 뒤 안정 통과 11건 중 무접촉은 0건이었다. 고정 보행의 다른 진입 자세·보행 위상에서의 가능성은 열려 있다. 이 자료를 근거로 발 접촉 비용을 크게 올리는 변경은 보류한다. 허들 통과 수와 에피소드 목표 도달은 따로 집계했다.

재현은 mission/에서 새 출력 디렉터리로 실행한다. 모든 궤적은 스텝별 CSV와 로그를 남긴다. 로그의 `environment_return`이 실제 v1 점수이고, `candidate`는 CPU-16용 +1 사후 계산이다.

```bash
source ~/강화학습TermProject/kw_rl_termprj_2026/activate.sh
export WARP_CACHE_PATH=/tmp/k1-stage1-warp MPLCONFIGDIR=/tmp/k1-stage1-mpl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=$(mktemp -d logs/navigation_stage6/section-v1-replay-XXXXXX)
policy=logs/navigation_stage6/zigzag-recovery-20261205T070805Z/policy.onnx
probe() {
  folder=$1
  case_name=$2
  shift 2
  mkdir -p "$d/$folder"
  taskset -c 4-7 python -u scripts/audit_navigation_rewards.py "$case_name" --output "$d/$folder" --reward-mode section_v1 "$@" > "$d/$folder/$case_name.log" 2>&1
}
for c in clean recover stop push; do
  probe wall "$c"
  probe offset "$c" --offset -.12 .07 .08
done
probe flat flat --onnx "$policy"
probe turn corner_careful --speed .32
probe turn-fast corner_careful --speed .55
probe turn corner_late --speed .65
probe terrain rough
probe terrain rough_reference --onnx "$policy"
probe final-025 hurdle --speed .25
probe final-035 hurdle --speed .35 --seed 104
probe final-045 hurdle --speed .45
probe final-065 hurdle --speed .65
taskset -c 4-7 python -u scripts/train_navigation.py --stage hurdles --reward-mode section_v1 --num-envs 2 --steps-per-env 4 --iterations 1 --output "$d/ppo"
taskset -c 4-7 python -u scripts/train_navigation.py --resume "$d/ppo/model_0.pt" --iterations 1 --output "$d/ppo-resume"
taskset -c 4-7 python -m pytest -q -p no:cacheprovider tests
```

**학습 경로와 회귀.** CPU 2환경 × 4스텝으로 PPO 1회 업데이트 후 `model_0.pt`를 저장했다. 옵션을 다시 지정하지 않고 복원해 같은 보상으로 다음 1회 업데이트와 `model_1.pt` 저장을 확인했다. 재개한 업데이트의 actor·critic MLP 최대 파라미터 변화는 각각 0.002698, 0.002566이었다. 전체 40개 테스트 통과(43.25초, 경고 18개). 벽 통과 순서·역주행·후방 미이탈·부분 리셋, 허들 접촉 이력·양발 이탈·정지·낙상, 요철 경계 왕복을 검사했다. 계단·축구 단독은 같은 시드·액션에서 기존·신규 모드의 관측·보상 항목·종료가 동일했다. GPU에서의 학습 효과는 5단계 비교 대상이다. [회귀 결과](kw_rl_termprj_2026/mission/logs/navigation_stage6/section-v1-cpu/regression.log) · [재개 결과](kw_rl_termprj_2026/mission/logs/navigation_stage6/section-v1-cpu/ppo-resume.log)

### CPU-18 · 전역 스폰과 부분 목표

2026-12-05 로컬 CPU에서 기본 코스와 고정 보행 ONNX를 사용했다. 직선·요철·코너·계단·지그재그·축구·허들·결승 접근과 계단 뒤 연결 통로를 포함한 39개 구역에 훈련 자세 4,992개를 만들었다. 전체 코스에서 훈련 자세와 겹치지 않는 평가 자세 100개를 정해 실제 환경에 리셋했다. 같은 구역 안에서도 위치와 몸체 방향을 바꿨다. 선택 구간 단독 평가에도 최대 100개 미사용 시작 자세가 제공된다. [스폰 지도](kw_rl_termprj_2026/mission/logs/navigation_stage6/spawns-cpu/spawn-map.png) · [전체 코스 확인 CSV](kw_rl_termprj_2026/mission/logs/navigation_stage6/spawns-cpu/held-out-starts.csv)

4환경 × 4스텝으로 `full + diverse + section_v1 + partial_goals`와 `zigzag + diverse + baseline`에서 각각 CPU PPO 업데이트를 1회 실행했다. 전체 코스 체크포인트는 다시 불러와 스폰과 부분 목표 설정을 복원하고 다음 업데이트까지 실행했다. [전체 코스 로그](kw_rl_termprj_2026/mission/logs/navigation_stage6/spawns-cpu/ppo-final.log) · [지그재그 기존 보상 로그](kw_rl_termprj_2026/mission/logs/navigation_stage6/spawns-cpu/ppo-baseline.log) · [재개 로그](kw_rl_termprj_2026/mission/logs/navigation_stage6/spawns-cpu/resume.log)

```bash
source ~/강화학습TermProject/kw_rl_termprj_2026/activate.sh
export WARP_CACHE_PATH=/tmp/k1-stage1-warp MPLCONFIGDIR=/tmp/k1-stage1-mpl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=$(mktemp -d logs/navigation_stage6/spawns-replay-XXXXXX)
taskset -c 4-7 python -u scripts/train_navigation.py --stage full --spawn-mode diverse --partial-goals --reward-mode section_v1 --num-envs 4 --steps-per-env 4 --iterations 1 --output "$d/ppo"
taskset -c 4-7 python -u scripts/train_navigation.py --resume "$d/ppo/model_0.pt" --iterations 1 --output "$d/resume"
taskset -c 4-7 python -u scripts/train_navigation.py --stage zigzag --spawn-mode diverse --num-envs 4 --steps-per-env 4 --iterations 1 --output "$d/ppo-baseline"
taskset -c 4-7 python -u scripts/evaluate_curriculum.py logs/navigation_stage6/zigzag-recovery-20261205T070805Z/policy.onnx --stage zigzag --spawn-suite 2 --output "$d/held-out-evaluation.json"
taskset -c 4-7 python -m pytest -q -p no:cacheprovider tests
```

미사용 100개 자세에서 첫 물리 제어 구간까지 벽 접촉과 즉시 종료가 0건이었다. 각 실제 리셋의 충돌 형상도 MuJoCo에서 다시 검사했다. 회귀 테스트는 45개 통과했다. 목표 변경 시 이전 목표와의 거리 차이가 보상으로 들어가지 않는지, 부분 제한 시간과 수치 리셋이 다른 환경을 건드리지 않는지, 종료 전이의 스폰 정보가 보존되는지 확인했다. ONNX 변환 뒤 시뮬레이션 관측 16개와 합성 관측 16개에서 PyTorch와 비교했다. 최대 명령 차이는 5.66×10⁻⁷이었다. [스폰 검사 코드](kw_rl_termprj_2026/mission/logs/navigation_stage6/spawns-cpu/audit.py) · [검사 요약](kw_rl_termprj_2026/mission/logs/navigation_stage6/spawns-cpu/audit.json) · [테스트 로그](kw_rl_termprj_2026/mission/logs/navigation_stage6/spawns-cpu/final-validation.log) · [ONNX 검증](kw_rl_termprj_2026/mission/logs/navigation_stage6/spawns-cpu/export.log)

요철 후반의 첫 검산 주행은 횡방향 보정이 없는 명령으로 22초 안에 회복선 목표에 들어오지 못했다. 다른 미사용 자세 (7.760, −0.113), 동향 0.016 rad에서 통로 중심 보정을 넣어 다시 실행했다. 1.8초에 요철에서 코너로 목표가 전환됐고, 같은 에피소드의 7.2초에 벽 접촉 없이 코너 출구에 도달했다. 평지 미사용 자세 2개는 기존 참고 ONNX로 각각 시간 초과와 목표 도달을 기록했다. 해당 평가의 진급 판정은 비어 있다. [연결 주행 재현](kw_rl_termprj_2026/mission/logs/navigation_stage6/spawns-cpu/replay.py) · [평지 미사용 자세 평가](kw_rl_termprj_2026/mission/logs/navigation_stage6/spawns-cpu/flat-evaluation.json)

### CPU-19 · 전역 스폰의 코스별 배분 검사

공식 네 과제 구간을 기준으로 출발 직선은 요철 쪽, 동남 코너와 계단 뒤 연결 통로는 계단 쪽, 결승 접근은 허들 쪽에 포함했다. CPU에서 학습용 리셋 이벤트를 시드 0~3으로 각각 400회 × 16환경 호출했다. 별도로 환경 전체를 시드 400~419에서 20회 × 16환경 리셋해 실제 몸체 좌표가 해당 구역의 자세 목록과 2 µm 이내로 일치함을 확인했다. 이 320개 리셋은 위치 검산용이다. 표의 실측 비율에는 25,600회 학습용 이벤트 호출을 사용했다.

| 공식 과제 기준 | 구역 수 | 이론 시작 비중 | 실측 시작 비중 | 전체 코스 미사용 평가 수 | 전부 제한 시간까지 진행할 경우의 전이 비중 |
|---|---:|---:|---:|---:|---:|
| 평지·요철 | 7 | 17.95% | 17.67% | 21 | 16.07% |
| 코너·계단·연결 통로 | 9 | 23.08% | 23.16% | 27 | 24.04% |
| 지그재그·축구 | 15 | 38.46% | 38.75% | 36 | 42.67% |
| 낮은 허들·결승 접근 | 8 | 20.51% | 20.42% | 16 | 17.21% |

구역 균등 표집 때문에 지그재그·축구는 평지·요철의 약 2.14배 빈도로 배정된다. 지그재그 단독은 13구역, 공 접근은 2구역이다. 전이 비중 열은 부분 목표 모드에서 각 구역의 기본 시간 한도를 모두 소진한다고 가정한 값이다. 실제 PPO의 전이 비율은 정책의 성공·낙상·시간 초과 시점에 따라 달라진다. 전체 코스의 미사용 평가 목록은 39구역을 순서대로 순회하고 100개에서 멈춘다. 목록의 첫 22구역은 3개씩, 나머지 17구역은 2개씩 포함됐다.

지그재그 구역에서 다음 장애물이 1~4번 벽인 스폰을 각각 2,007 / 1,948 / 2,015 / 1,963회 뽑았고, 마지막 벽을 이미 지난 자세는 669회였다. 낮은 허들 구역에서는 다음 장애물이 1~3번인 스폰이 1,337 / 1,313 / 1,285회였고 마지막 허들을 지난 자세는 662회였다. 벽의 열린 틈 중앙에 배치한 시작만 보면 남쪽 1,336회, 북쪽 1,279회였다. 전체 훈련 자세의 yaw 오차 부호는 양쪽에 각각 2,496개였다. yaw는 구역마다 설정한 진행 방향의 ±0.32 rad 범위에서 표집한다. 정반대 방향에서 시작하는 복구 과제에는 별도 시작 조건이 필요하다.

[구간별 CSV](kw_rl_termprj_2026/mission/logs/navigation_stage6/spawns-cpu/balance-by-stage.csv) · [구역별 CSV](kw_rl_termprj_2026/mission/logs/navigation_stage6/spawns-cpu/balance-by-region.csv) · [배분 그림](kw_rl_termprj_2026/mission/logs/navigation_stage6/spawns-cpu/spawn-balance.png) · [수치 JSON](kw_rl_termprj_2026/mission/logs/navigation_stage6/spawns-cpu/balance.json)

```bash
source ~/강화학습TermProject/kw_rl_termprj_2026/activate.sh
export WARP_CACHE_PATH=/tmp/k1-stage1-warp MPLCONFIGDIR=/tmp/k1-stage1-mpl MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 4-7 python -u logs/navigation_stage6/spawns-cpu/audit_balance.py
```

### CPU-20 · 코스 균형 연속 스폰

`coverage`에서 네 코스의 배정 순서를 섞어 한 번씩 뽑고 각 코스의 셀도 한 순회마다 배정한다. 실제 시작 자세는 셀 내부 연속 좌표와 yaw에서 뽑아 컴파일된 MuJoCo 충돌 형상으로 검사한다. [샘플 지도](kw_rl_termprj_2026/mission/logs/navigation_stage6/coverage-cpu/coverage-map.png) · [좌표 기록](kw_rl_termprj_2026/mission/logs/navigation_stage6/coverage-cpu/positions.csv) · [검산 JSON](kw_rl_termprj_2026/mission/logs/navigation_stage6/coverage-cpu/audit.json)

| 코스 | 유효 셀 | 실제 학습 스폰 검사 | 미사용 평가 스폰 검사 |
|---|---:|---:|---:|
| 평지·요철 | 66 | 504 | 25 |
| 코너·계단·연결 통로 | 72 | 504 | 25 |
| 지그재그·축구 | 168 | 504 | 25 |
| 낮은 허들·결승 접근 | 87 | 504 | 25 |
| 합계 | 393 | 2,016 | 100 |

16환경의 실제 학습 리셋을 코스당 504회 검사했다. 모든 유효 셀이 최소 3회 표집됐다. 초기 벽 접촉, 로봇–장애물 충돌 또는 지면 관통 허용치 위반은 0건이었다. 24번 재추첨 뒤 같은 셀의 검증 자세를 사용한 경우 1건이 있었으며, 이 검증에서 2,016개 자세는 모두 달랐다. 100개 평가 자세의 별도 적용과 좌표 일치도 확인했다. 물리 검산을 포함한 2,016개 학습용 리셋에 14.79초가 걸렸다. GPU 리셋 처리량은 후속 검증 항목이다.

4환경 × 4스텝으로 구간별 보상·부분 목표·적응 표집을 켠 상태에서 PPO 1회 업데이트 후 체크포인트로 다음 업데이트를 재개했다. 두 실행의 `spawn_stats.json`에서 코스마다 시작 1회와 상위 전이 4개를 확인했다. 실제 본학습에서는 종료 시간에 따라 코스별 전이 비중이 달라질 수 있다. 적응 표집의 임계값과 코스별 비중 유지 여부는 회귀 테스트에서 검증했다. 재개 체크포인트를 CPU에서 ONNX로 검산한 최대 명령 오차는 4.17×10⁻⁷이었다. [실행 로그](kw_rl_termprj_2026/mission/logs/navigation_stage6/coverage-cpu/ppo-final.log) · [스폰 통계 예시](kw_rl_termprj_2026/mission/logs/navigation_stage6/coverage-cpu/ppo-final/spawn_stats.json) · [ONNX 검증](kw_rl_termprj_2026/mission/logs/navigation_stage6/coverage-cpu/export.log)

```bash
source ~/강화학습TermProject/kw_rl_termprj_2026/activate.sh
export WARP_CACHE_PATH=/tmp/k1-stage1-warp MPLCONFIGDIR=/tmp/k1-stage1-mpl MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=$(mktemp -d logs/navigation_stage6/coverage-replay-XXXXXX)
taskset -c 4-7 python -u scripts/train_navigation.py --stage full --spawn-mode coverage --partial-goals --reward-mode section_v1 --adaptive-spawns --num-envs 4 --steps-per-env 4 --iterations 1 --output "$d/ppo"
taskset -c 4-7 python -u scripts/train_navigation.py --resume "$d/ppo/model_0.pt" --iterations 1 --output "$d/resume"
taskset -c 4-7 python -u scripts/export_navigation.py "$d/resume/model_1.pt" --output "$d/policy.onnx"
taskset -c 4-7 python -u logs/navigation_stage6/coverage-cpu/audit.py
taskset -c 4-7 python -m pytest -q -p no:cacheprovider tests
```

최종 회귀 49개 통과(50.48초, 경고 20개). 단독 구간 6개에도 `coverage`를 적용해 CPU 첫 전이를 확인했다. 평지의 새 미사용 자세 2개를 기존 상위 ONNX로 평가해 두 시작점에서 모두 목표에 도달했다. [회귀 로그](kw_rl_termprj_2026/mission/logs/navigation_stage6/coverage-cpu/tests-final.log) · [단독 구간 확인](kw_rl_termprj_2026/mission/logs/navigation_stage6/coverage-cpu/sections.log) · [미사용 스폰 평가](kw_rl_termprj_2026/mission/logs/navigation_stage6/coverage-cpu/flat-evaluation.json)

### CPU-21 · 단일 PPO 혼합 수집과 배포 명령

2026-12-05. 고정 ROBOTIS 하위 파일 SHA-256 `9412f62431693cbc85a2eda47c0f77511c04a5621bc63c41b074e2abe010d90c`을 로컬과 서버에서 확인했다. 상위 정책은 스크래치로 시작했다. 아래 경로는 mission/ 기준이며 같은 명령을 재실행할 때는 새 출력 디렉터리를 지정한다.

```bash
d=logs/navigation_stage6/mixed-stage4
python scripts/train_navigation.py --stage full --spawn-mode coverage --partial-goals --rollout-mix balanced --reward-mode section_v1 --num-envs 8 --steps-per-env 16 --iterations 2 --seed 41 --output "$d/cpu"
python scripts/train_navigation.py --resume "$d/cpu/model_1.pt" --iterations 1 --output "$d/cpu-resume"
python scripts/export_navigation.py "$d/cpu-resume/model_2.pt" --output "$d/cpu-resume/policy.onnx"
```

각 코스 64전이, 합계 256전이에서 actor·critic MLP 최대 파라미터 변화량은 각각 0.01064·0.01185였다. 저장한 두 번째 업데이트를 재개해 코스당 32전이를 추가했다. 세 번째 업데이트에서도 actor·critic이 모두 바뀌었다. 두 실행 모두 종료된 에피소드가 0개여서 성공률을 산출할 수 없다. 같은 시뮬레이션 상태·이전 명령을 사용해 CP0~4에서 배포 드라이버 명령과 학습 actor 명령을 대조한 최대 절대 차이는 5.96×10⁻⁸이었다. 전체 393개 유효 셀에서 진행 방향 범위 내 기준 자세를 찾았다. 테스트에서는 특정 행의 시간 제한만 만료시켜 나머지 행의 목표와 셀이 유지되는지 확인했다. 인위적으로 만든 종료 결과로 수치 오류 시 범위 유지, 12/16 성공 시 두 번째 범위 개방, 이전 범위 유지와 상태 복원을 검증했다.

### GPU-08 · 두 번째 벽과 이전 구간 혼합 점검

OVHcloud A10, 64환경 × 16스텝 × 12회 = 12,288전이. 아래 명령은 실험 소스의 train_navigation.py를 사용한다. 원격 실행 폴더는 `~/k1-stage5/mission/logs/navigation_stage6/mixed-stage4-ljRa9KwO`다. CUDA 라이브러리 설정과 activate.sh를 적용한 뒤 해당 폴더의 mission/src를 PYTHONPATH로 선택했다.

```bash
python scripts/train_navigation.py --stage full --spawn-mode coverage --partial-goals --rollout-mix zigzag-history --reward-mode section_v1 --num-envs 64 --steps-per-env 16 --iterations 12 --seed 41 --device cuda:0 --output "$d/gpu"
python scripts/export_navigation.py "$d/gpu/model_11.pt" --locomotion-onnx ../policies/k1_stairs.onnx --output "$d/gpu/policy.onnx"
```

| 시작 구간 | 시작 | 종료 | 부분 목표 성공 | PPO 전이 | 벽 접촉 시작 | 낙상 | 수치 리셋 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 평지·요철 | 26 | 17 | 14 | 2,176 | 217 | 0 | 0 |
| 코너·계단 | 26 | 10 | 8 | 3,128 | 523 | 0 | 0 |
| 지그재그 | 53 | 14 | 14 | 6,984 | 1,719 | 0 | 0 |
| 합계 | 105 | 41 | 36 | 12,288 | 2,459 | 0 | 0 |

64개 에피소드가 수집 종료 시 진행 중이었다. 종료된 41개 중 성공 36개와 실패 5개 모두 PPO에 들어갔다. 축구·허들 시작은 이 집중 설정에서 0회다. 지그재그 시작의 목표 비중은 50%였고 실제 전이는 56.84%였다. 두 번째 벽 담당 셀에서 11회 시작·4회 종료·부분 목표 도달 4회였고, 열린 틈과 로봇 전신 이탈을 확인하는 실제 통과 사건은 7회였다. 물리 통과 직후에도 부분 목표 반경에 닿기 전까지 에피소드가 이어질 수 있다. 같은 셀에서 벽 접촉 시작 336회를 기록했다. 접촉 시작은 접촉이 끊어졌다 재개될 때마다 센다. 독립된 충돌 에피소드 수로 환산하지 않았다. 어떤 과제도 범위 확장에 필요한 16회 종료에 도달하지 않았다. 수치 리셋 0회는 이 실행에서 관찰한 빈도다. 자연 발생 오류에서 GPU 복구를 재검증한 결과는 없다.

학습 루프는 약 22초였다. 시작 자세 105개를 선택하고 충돌을 검사하는 호스트 구간은 합계 0.122초였다. 전체 물리 리셋과 커널 초기화 시간은 그 수치에서 제외한다. actor·critic MLP 최대 변화량은 0.03731·0.09185였다. GPU 체크포인트를 로컬로 받아 동일한 하위 ONNX로 내보냈다. CP0~4 배포 명령 차이는 최대 1.19×10⁻⁷이었다. 별도 32개 입력에서 PyTorch/ONNX 속도 명령 차이는 최대 3.58×10⁻⁷이었다. GPU 체크포인트의 누적 난이도 판정 창을 로컬 CPU 재개 후 대조해 일치함을 확인했다(4환경 × 4스텝, 새 종료 0회).

[GPU 학습 로그](kw_rl_termprj_2026/mission/logs/navigation_stage6/mixed-stage4/gpu.log) · [셀별 원자료](kw_rl_termprj_2026/mission/logs/navigation_stage6/mixed-stage4/gpu/spawn_stats.json) · [최종 GPU 체크포인트](kw_rl_termprj_2026/mission/logs/navigation_stage6/mixed-stage4/gpu/model_11.pt) · [로컬 배포 ONNX](kw_rl_termprj_2026/mission/logs/navigation_stage6/mixed-stage4/gpu/policy.onnx)

**결정론적 ONNX 재생.** 첫 업데이트와 12번째 업데이트의 GPU 상위 정책을 로컬에서 비교했다. 시드 101에서 과제별 초기 qpos·qvel·상하위 관측의 결합 해시가 두 정책에서 같았다. 두 번째 벽 앞 진단은 CPU-16의 서향 시작 자세에서 12초, 평지는 기존 단독 출발점에서 최대 7초를 허용했다.

| 시작 조건 | 1회 업데이트 | 12회 업데이트 |
|---|---|---|
| 두 번째 벽 앞 | 통과 0, 접촉 시작 28회, 시간 초과 | 통과 0, 접촉 시작 29회, 시간 초과 |
| 짧은 평지 | 접촉 시작 3회, 7초 시간 초과 | 접촉 없이 2.6초에 목표 도달 |

이 두 개발 사례는 각각 1개 시작 자세다. 혼합의 인과 효과와 이전 코스 유지율은 5단계 공통 초기 가중치·고정 시드 A~D 비교에서 평가한다. [두 번째 벽 궤적 그림](kw_rl_termprj_2026/mission/logs/navigation_stage6/mixed-stage4/second-fin-replay.png) · [12회 업데이트 실패 궤적 CSV](kw_rl_termprj_2026/mission/logs/navigation_stage6/mixed-stage4/replay-12/fin_reference.csv)

```bash
python scripts/audit_navigation_rewards.py fin_reference --onnx "$d/gpu/policy.onnx" --seed 101 --reward-mode section_v1 --output "$d/replay-12"
python scripts/audit_navigation_rewards.py flat --onnx "$d/gpu/policy.onnx" --seed 101 --reward-mode section_v1 --output "$d/replay-12"
python scripts/evaluate_curriculum.py "$d/gpu/policy.onnx" --stage zigzag --gate-metrics --diagnostic-seed 101 --output "$d/zigzag-seed101.json"
```

**GPU 수치 복구 시험.** 학습 실행을 종료한 뒤 별도 GPU 4환경의 두 번째 하위 물리 스텝 직후 1번 환경 qpos에 NaN을 주입했다. 해당 행만 종료했고 마지막 위치 (5.709, 0.339) m와 원래 셀에 수치 리셋 1개를 기록했다. 다른 세 행은 각각 하위 스텝 5회를 채웠다. 다음 상위 스텝에서 네 행 모두 계속 진행했고 관측·보상이 유한했다. 최초 물리 불안정의 원인은 미확인이다. [주입 코드](kw_rl_termprj_2026/mission/logs/navigation_stage6/mixed-stage4/check_numerical.py) · [별도 GPU 주입 로그](kw_rl_termprj_2026/mission/logs/navigation_stage6/mixed-stage4/gpu-inject.log)

최종 코드에서 `taskset -c 4-7 python -m pytest -q -p no:cacheprovider tests`를 실행해 50개 통과, 경고 21개(52.92초)를 확인했다. 병렬 작업과 함께 실행한 중간 회귀 프로세스는 종료 코드 137로 중단되어 이 판정에서 제외했다. [최종 회귀 로그](kw_rl_termprj_2026/mission/logs/navigation_stage6/mixed-stage4/regression.log)

지그재그 구간의 원래 출발점에서도 최종 ONNX를 시드 101로 진단했다. (9.303, 9.328) m에서 출발해 (7.674, 10.541) m에서 60초 시간 초과, 접촉 시작 91회, 두 번째 벽 물리 통과 0회였다. 낙상과 수치 종료는 0회다. 단독 개발 시드 1개이므로 진급 판정은 비워 두었다. [원래 출발점 평가](kw_rl_termprj_2026/mission/logs/navigation_stage6/mixed-stage4/zigzag-seed101-first.json)

같은 시드를 단독 재실행해 시작·종료 좌표, 접촉 횟수, 시간과 통과 횟수를 포함한 JSON 전체가 일치했다. 두 실행은 같은 시작 조건 한 개로 센다. [재실행 결과](kw_rl_termprj_2026/mission/logs/navigation_stage6/mixed-stage4/zigzag-seed101.json)

### GPU-09 · 5단계 A~D 첫 비교 시작

OVHcloud A10의 격리 실행 경로는 `~/k1-stage5/mission/logs/navigation_stage6/ablation-RUS97hRs`다. 시드 41, 256환경, 환경당 16스텝, 조건별 100회. 아래 명령은 고정 하위 ONNX를 사용하고 초기 모델 해시를 비교한다. 로컬 4환경 × 4스텝 × 1회 시험에서 A~D가 모두 체크포인트를 생성했으며, 초기 actor와 critic 전체 상태 및 정규화 상태의 SHA-256은 네 조건에서 `1730b4ae0bd0b4c795e4bd65414260cb97c810084881082e92d9506b2a9ca0fe`로 일치했다. 첫 원격 호출은 기존 스크립트를 가리키는 상대 경로 때문에 인자 검사에서 중단됐다. 실행기 위치의 스크립트를 직접 지정했고 새 출력 폴더 `seed41-screening`에서 정상 학습을 확인했다. 기존 비교에는 첫 호출의 전이가 없다.

```bash
bash scripts/run_zigzag_ablation.sh "$run/seed41-screening" 41 100
bash scripts/finish_zigzag_screening.sh "$run/seed41-screening"
```

첫 기준선의 측정치는 약 1.9초/업데이트다. A~D 학습은 약 15~25분, 결정론적 평가·배포 검증까지 약 25~40분으로 예상했다. 복수 시드 본비교는 이 첫 비교를 바탕으로 후보 조건을 정한 뒤 이어진다. [공통 실행 설정](IMPLEMENTATION_PLAN.md#5단계-첫-비교-실행-설정)

A 기준선은 학습 루프 3분 17초에 100회를 완료했다. 체크포인트 `model_99.pt`를 로컬에서 ONNX로 내보냈고 32개 검증 입력에서 PyTorch와 속도 명령 최대 오차는 1.79×10⁻⁷이었다. A와 B의 GPU 초기 해시는 CPU 교차 점검과도 일치했다. 같은 두 번째 벽 자세의 CPU 단일 스텝에서 B/C/D의 배우 입력과 종료가 같고, 모의 통과 시 C/D에만 +6이 더해지는 것을 확인했다. 최종 회귀 테스트 50개 통과(67.43초). [A 체크포인트](kw_rl_termprj_2026/mission/logs/navigation_stage6/ablation-RUS97hRs/A/model_99.pt) · [회귀 로그](kw_rl_termprj_2026/mission/logs/navigation_stage6/ablation-RUS97hRs-cpu/regression.log) · [보상 조건 대조 로그](kw_rl_termprj_2026/mission/logs/navigation_stage6/ablation-RUS97hRs-cpu/paired-reward-check.log)

A ONNX를 시드 101의 기존 두 번째 벽 난관 자세에서 12초 동안 재생했다. CPU-21/ GPU-08 진단과 동일한 초기 해시 `1c43a35101cbd65816f7eda83ae531b88f130a9d9cbc353b6f0310738f957460`에서 벽 통과 1회, 접촉 시작 2회였다. 최종 위치는 (5.366, 10.881) m였다. 두 번째 벽 진단과 지그재그 종점 도달은 서로 다른 판정이다. 이 진단은 기존 단일 자세 재현이며 공식 출발점 및 5개 자세의 A~D 성능 차이를 나타내지 않는다. [A 난관 진단 로그](kw_rl_termprj_2026/mission/logs/navigation_stage6/ablation-RUS97hRs/quick-baseline.log)

원래 지그재그 출발점의 시드 101도 A ONNX로 단독 실행했다. 두 번째 돌출벽을 실제로 한 번 통과했고 벽 접촉 시작은 4회였다. 구간 종점에는 60초 이내 도달하지 못했고 마지막 위치 (4.775, 11.031) m에서 시간 초과했다. 이 결과는 단독 진단이며 진급 판정은 비워 두었다. [원래 출발점 시드 101 결과](kw_rl_termprj_2026/mission/logs/navigation_stage6/ablation-RUS97hRs/A-official-seed101.json)

B와 C는 각각 409,600전이에서 학습 중 두 번째 벽 물리 통과를 142회, 333회 기록했다. B는 두 번째 벽의 거리 범위 1까지, C는 범위 2까지 확장했다(0부터 센 인덱스). B/C의 훈련 중 접촉 시작은 33,969회/37,952회였다. 두 정책의 시드 101 기존 벽 앞 자세에서 12초 결정론적 시연은 둘 다 미통과였다. B는 벽 접촉 시작 10회, C는 11회였다. 같은 단일 자세에서 A는 통과 1회·접촉 시작 2회였다. 훈련 스폰과 탐색이 포함된 통과 횟수와 공통 결정론적 성능을 각각 기록했다. [B 난관 진단](kw_rl_termprj_2026/mission/logs/navigation_stage6/ablation-RUS97hRs/B-quick-fin.log) · [C 난관 진단](kw_rl_termprj_2026/mission/logs/navigation_stage6/ablation-RUS97hRs/C-quick-fin.log)

A~D 100회 학습은 모두 완료됐다. 네 초기 모델 해시가 동일했고 각 예산은 409,600전이였다. D의 PPO 실제 비중은 지그재그 320,663전이(78.3%), 평지·요철 45,708전이(11.2%), 코너·계단 43,229전이(10.6%)였다. 5개 공식 지그재그 출발점과 같은 5개 난관 자세의 결정론적 예비 결과는 아래와 같다. 모두 같은 공통 평가용 초기 qpos 해시를 확인했다. 접촉 시작 횟수는 해당 자세별 제한 시간 또는 종료 시점까지 누적했다.

| 조건 | 원래 출발점에서 구간 성공 | 원래 출발점에서 두 번째 벽 통과 | 두 번째 벽 앞 12초 통과 | 벽 앞 무접촉 통과 |
|---|---:|---:|---:|---:|
| A | 0/5 | 4/5 | 4/5 | 3/5 |
| B | 1/5 | 3/5 | 0/5 | 0/5 |
| C | 1/5 | 5/5 | 2/5 | 0/5 |
| D | 2/5 | 5/5 | 2/5 | 0/5 |

D는 원래 출발점에서 구간 종점을 가장 자주 도달했으며 모든 조건의 구간 성공이 진급 최소 기준 4/5에 못 미쳤다. A가 벽 앞에서 시작하는 진단에서 가장 자주 통과했다. 벽에 진입하는 경로와 자세가 성능 차이에 관여할 가능성이 있어 전체 구간과 벽 앞 출발 결과를 함께 해석한다. 동일 벽 앞 시드 101의 CPU ONNX 진단에서도 A 1회 통과, B/C/D는 모두 미통과였다. [고정 자세 평가 JSON](kw_rl_termprj_2026/mission/logs/navigation_stage6/ablation-RUS97hRs/evaluation) · [CPU ONNX 난관 궤적](kw_rl_termprj_2026/mission/logs/navigation_stage6/ablation-RUS97hRs/fin-2-seed101-ablation.png)

이전 구간 고정 시드 101~105의 목표 도달 횟수다. 평지 접촉 에피소드는 A/B/C/D 각각 5/5, 5/5, 4/5, 2/5였다. 요철은 네 조건 모두 목표에 도달하지 못했고 D가 1회 낙상했다. 코너는 A와 D가 5회 모두 무접촉 도달했다. D의 계단은 3회 도달, 4/5 접촉 에피소드, 낙상 0회였다. 모든 개발 평가에서 수치 오류는 0회였다.

| 구간 | A | B | C | D |
|---|---:|---:|---:|---:|
| 평지 | 0/5 | 0/5 | 0/5 | 0/5 |
| 요철 | 0/5 | 0/5 | 0/5 | 0/5 |
| 코너 | 5/5 | 0/5 | 0/5 | 5/5 |
| 계단 | 0/5 | 0/5 | 0/5 | 3/5 |

정해 둔 후보 선택 순서에 따라 D가 본비교 후보로 선택됐다. A와 D를 새 학습 시드 42~44에서 비교하고 100·200·400회 체크포인트를 검증한다. 시드 41의 결과로 계단 일반화나 일관된 능력 유지를 확정하지 않는다. 허들·공 밀기에는 이번 실험의 스폰이나 학습 전이가 배정되지 않았다. 전체 코스 정책 확보는 해당 두 과제의 실제 훈련과 평가를 요구한다. [시드 41 집계](kw_rl_termprj_2026/mission/logs/navigation_stage6/ablation-RUS97hRs/screening-summary.json)

네 100회 모델의 원격 ONNX 내보내기와 검증을 완료했다. 복수 시드 본비교는 후보 D를 선택하고 원격 폴더 `ablation-RUS97hRs/confirmation/seed42`에서 시작했다. 같은 실행기는 시드 43·44, 100·200·400회 체크포인트의 동일 평가와 최종 내보내기를 이어간다. A와 D의 100회 실측 시간(3분 17초·4분 04초)으로 환산한 학습 루프 예산은 약 88분이다. GPU 평가·내보내기를 포함한 예상은 본비교 시작부터 약 1시간 45분~2시간 15분이다.

사용자 요청으로 A/D 본비교를 시드 42 A에서 일시정지했다. 서버의 실험 프로세스 그룹 57621 전체가 정지 상태(`T`), GPU 사용률 0%, GPU 컨텍스트 메모리 955 MiB였다. 마지막 업데이트 로그는 인덱스 243이며 디스크의 최신 체크포인트는 인덱스 200이다. A의 체크포인트 7개, 설정, 초기 해시, 로그를 로컬로 복사하고 SHA-256이 모두 일치함을 확인했다. [로컬 백업 해시](kw_rl_termprj_2026/mission/logs/navigation_stage6/ablation-RUS97hRs/confirmation-pause-seed42/SHA256SUMS)

### CPU-22 · 여섯 구간 평가 조건과 시작 자세 고정

기존 개발 시드 101~105로 여섯 구간의 자세 30개와 두 번째 돌출벽 진단 자세 5개를 저장했다. 같은 시드와 설정으로 반복 리셋했을 때 각 배치의 초기 qpos 해시가 일치했다. 별도 표집 시드 851643으로 구간마다 미사용 평가 자세 10개씩 총 60개를 만들었다. 기존 coverage 셀과 양발 지지·충돌 검사를 재사용했다. 미사용 자세는 셀의 기존 기준 자세와 미사용 목록 및 해당 과제에서 이미 고른 평가 위치와 간격을 두고 표집했다. CPU에서 이 60개를 실제 적용해 목표 xyz와 방향의 사인·코사인을 허용오차 1e-5 이내로 확인했다. 이 목록은 평가용 초기 표본이다. 훈련 리셋에서 이 위치를 제외하는 처리는 2단계 배정과 연결한다. [평가 목록](kw_rl_termprj_2026/mission/docs/six_task_evaluation_poses.json) · [리셋 검증](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage1/freeze.log)

```bash
python scripts/freeze_navigation_evaluation.py --output docs/six_task_evaluation_poses.json
```

확장한 평가기에서 고정 자세를 적용하고 영(0) 상위 명령으로 각 과제 및 두 번째 벽 진단에 대해 5환경 × 2스텝을 실행했다. 일곱 배치의 35개 시험이 모두 예상대로 시간 초과했고, 요약 JSON과 궤적에 종료 사유와 좌표가 기록됐다. 축구에는 공의 시작·마지막 위치와 골 방향 전진량을 추가했다. 지그재그에는 벽별 접근·전신 통과 기록을 추가했다. 짧은 출력 검증이므로 정책의 구간 성공률을 측정하지 않았다. [평가 실행 로그](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage1/evaluation-smoke.log)

최종 CPU 회귀 테스트는 50개 통과했다. 평가 확인과 동시에 돌린 첫 회귀 프로세스는 137로 종료되어 단독으로 다시 실행했다. [최종 회귀 로그](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage1/regression-final.log)

#### CPU-22 보완 · 네 돌출벽의 대칭 평가

대표 난관 평가를 네 벽에 적용했다. 기존 두 번째 벽 앞 시드 101~105의 벽 끝 기준 거리와 방향 오차를 네 벽에 적용하고, 열린 쪽이 반대이면 y와 yaw 오차를 대칭으로 배치했다. CPU 리셋에서 벽별 5개 자세의 충돌 검사·양발 지지 조건, 목표 벽 번호와 초기 qpos 해시 일치를 확인했다. 제한은 벽별로 120 상위 스텝이다. 여섯 과제의 개발 자세 30개와 다른 다섯 구간 미사용 자세 50개는 기존 파일과 일치한다. 지그재그 미사용 자세는 네 벽에 3개씩 12개로 갱신했다. 현재 평가 목록은 전체 112개다. [평가 자세 목록](kw_rl_termprj_2026/mission/docs/six_task_evaluation_poses.json) · [CPU 자세 검증 로그](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage1/four-wall-freeze.log)

평가기의 네 벽 개발 목록을 실제 적용해 영(0) 명령으로 벽별 5환경 × 2스텝의 궤적과 미통과 종료를 확인했다. 구간 보상 회귀 테스트 6개가 통과했다. 이 실행은 좌우 평가 경로를 점검했으며 정책 주행 성적은 이후 비교에서 측정한다.

#### CPU-22 보완 · 여섯 구간 미사용 위치와 방향 분포

이전 미사용 목록의 코너는 진입 8개·회전 2개였고, 계단은 출구 연결부 5개·플랫폼 하강 3개·상승 2개였다. 위치와 방향의 표본 균형을 확인하기 위해 구간별 24개, 총 144개를 새로 고정했다. 요철의 세 구역은 각각 8개, 코너 진입·회전은 각각 12개, 계단의 네 구역과 지그재그의 네 벽은 각각 6개다. 축구는 공 뒤 셀과 좌·우 측면 셀에서 각각 8개다. 각 구간에서 정렬, 왼쪽 오차, 오른쪽 오차 자세를 8개씩 뽑았다. 방향 오차 기준은 진행 방향 기준 ±0.11 rad 이내와 각 방향의 0.11~0.32 rad다. 평지에서는 서로 다른 셀 12개에 서로 다른 좌표 24개를 배치했다. 개발 자세 50개는 이전 파일과 일치한다. CPU에서 새 목록의 양발 지지·충돌 검사와 리셋 좌표·방향 검증을 마쳤다. [평가 목록](kw_rl_termprj_2026/mission/docs/six_task_evaluation_poses.json) · [분포 집계](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage1/stratified-coverage.json)

coverage 스폰 회귀 테스트 5개가 통과했다. MuJoCo 수직 시점에 평가 위치와 몸체 방향을 겹쳐 저장했다. [회귀 로그](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage1/stratified-regression.log) · [평가 자세 분포 그림](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage1/stratified-held-out-top.png)

### CPU-23 · 여섯 과제의 실제 PPO 전이 균등 배분

기본 보상과 고정 계단 ONNX로 상위 PPO를 스크래치에서 1회 업데이트했다. CPU에서 과제별 42행, 행당 16스텝이다. RSL-RL의 업데이트 직전 `RolloutStorage`에서 해당 행동을 선택할 때의 과제 번호를 읽어 모든 스텝의 행별 배정과 4,032전이를 확인했다. actor·critic의 최대 파라미터 변화는 각각 0.004843과 0.004995였다. 시뮬레이션 수집 126.66초, 최적화 0.073초였다.

| 출발 과제 | 시작 에피소드 | 이번 업데이트 중 완료 | PPO 전이 | 출발한 셀 / 유효 셀 |
|---|---:|---:|---:|---:|
| 평지 | 46 | 4 | 672 | 12/12 |
| 요철 | 43 | 1 | 672 | 30/54 |
| 코너 | 46 | 4 | 672 | 14/15 |
| 계단 | 42 | 0 | 672 | 31/57 |
| 지그재그 | 42 | 0 | 672 | 38/126 |
| 축구 | 42 | 0 | 672 | 27/42 |

지그재그 1~4번 벽 앞 시작은 11·10·10·11회, 해당 에피소드의 전이는 176·160·160·176개였다. 축구의 공 뒤·좌측·우측 셀은 각각 14회 시작, 각각 224전이였다. 총 261회 시작에서 검증 자세로 대체한 횟수는 0회였다. 시작 셀 기준 집계와 이동 중 실제 위치 기준 방문은 다르다. 여섯 과제에서 실제로 방문한 셀은 211개였다. 이번 짧은 실행에서 완료한 9회는 부분 목표 성공이었고, 경쟁 모델 성능이나 공식 코스 성공률은 이후 평가에서 측정한다.

재현은 `kw_rl_termprj_2026/mission`에서 아래 명령으로 수행한다. 출력 디렉터리는 새 경로를 사용한다.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 4-7 ../.venv/bin/python scripts/train_navigation.py \
  --stage full --spawn-mode coverage --partial-goals --rollout-mix six-task-transitions \
  --num-envs 252 --steps-per-env 16 --seed 41 --iterations 1 --output logs/six-task-quota-check
```

[실행 로그](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage2/quota-252.log) · [과제·세부 지형·셀·방향별 집계와 PPO 버퍼](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage2/quota-252/spawn_stats.json)

회귀 시험은 실제 환경에서 평지 부분 목표 달성, 요철 시간 제한, 계단 낙상, 지그재그 qpos NaN을 같은 상위 스텝에 유도해 해당 네 환경만 리셋되고 원래 셀·방향에 전이가 남는지 확인했다. 스폰 시험에서는 과제별 세부 지형과 세 방향 조합을 순회해 모든 유효 셀에 도달하고, 평가 위치에서 1 cm 이상 떨어진 시작 좌표를 쓰는지 확인했다. 시작 횟수 대조 조건은 같은 행만 반복해서 재설정해도 여섯 번의 새 에피소드마다 여섯 과제가 모두 선택됐다. [부분 리셋과 셀 순회 시험](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage2/reset-tests.log)

동일 체크포인트에서 6환경 × 2스텝으로 2회 재개해 두 번 모두 과제별 2전이를 확인했다. 시작 균등 대조 조건도 시드 41로 실제 PPO 1회를 실행했고, 두 조건의 초기 actor·critic·정규화 상태 SHA-256이 일치했다. 해당 짧은 대조 실행의 전이 수는 과제별 2개였다. ONNX와 PyTorch의 시뮬레이션·합성 입력 32개에서 속도 명령의 최대 절대 오차는 3.88×10⁻⁷, 공식 실행기 CP0~4 대조에서는 4.48×10⁻⁸ 이내였다. 로컬 전체 테스트는 53개 통과했다. 다음 단계는 현재 골 보상과 접근·정렬·공 전진 항목의 검증이다. [재개](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage2/resume.log) · [시작 균등 대조](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage2/starts-6.log) · [ONNX 검증](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage2/export.log) · [전체 테스트](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage2/full-tests.log)

### CPU-24 · 통합 축구 보상과 득점 후 연속 주행

새 여섯 구간 학습의 기본 보상은 `course_v2`다. 동일 정책과 동일 PPO 버퍼에서 해당 구간 항목과 전역 비용을 더한다. 축구 준비 위치는 현재 공에서 골 방향 반대로 0.38 m 뒤다. 그 위치에 새로 가까워진 거리당 +0.4(거리 범위 3 m), 근접도와 두 방향 코사인의 곱이 달성한 최고치 증가량당 +1.5를 적용한다. 로봇–공 간격 0.20~0.50 m, 횡오차 0.12 m 이내, 로봇→공·몸체 정면·공→골문 사이의 각도가 각각 20° 이내일 때 최초 정렬 +1을 준다. 초기부터 정렬된 자세의 기준은 리셋 시 설정한다. 벽 접촉 중에는 접근·정렬 보상을 지급하지 않는다. 공의 실제 이동 방향을 연장한 선이 공식 골문 폭에 들어오면 새로 전진한 거리당 +3, 첫 공식 득점 +8이다. 득점 스텝에서는 같은 사건에 대한 기존 목표·CP3 보상 몫을 제외한다. 공통 시간 비용·조작 변화 비용·접촉·낙상 항목도 총보상에 반영한다.

실행은 `kw_rl_termprj_2026/mission`에서 `../.venv/bin/python scripts/audit_soccer_rewards.py --start behind_ball --steps 140 --output /tmp/k1-behind.json`, `--start last_fin --steps 300 --output /tmp/k1-exit.json`으로 재현한다. 각 장면에서 고정 계단 ONNX와 참조 주행기의 상위 속도 명령을 사용한다. 마지막 벽 장면은 CP2 이력을 설정하고 마지막 벽 동쪽 0.55 m에서 출발해 실제 물리 스텝으로 출구를 지난다. 할인율은 PPO 설정과 동일한 0.99다. 재현 시드 101의 결과는 훈련된 상위 PPO의 득점률과 별도로 해석한다.

| 행동 | 공 뒤 시작 할인 누적 보상 | 마지막 벽 앞 시작 할인 누적 보상 |
|---|---:|---:|
| 정지 명령 | -0.023 | -0.072 |
| 접근 후 정지 | 0.458 | 5.448 |
| 정렬 후 정지 | 1.489 | 6.310 |
| 골문 옆을 향한 밀기 | 1.423 | 6.128 |
| 공을 움직인 뒤 밀기 중단 | 1.451 | 6.041 |
| 정렬 후 득점 | 9.540 | 8.621 |

각 열은 지정한 행동 1회씩이며 득점 궤적은 득점한 스텝까지, 다른 궤적은 정해진 관측 시간까지 누적했다. 마지막 벽에서 시작한 궤적에는 벽 통과와 무접촉 가점도 포함된다. 공 뒤 출발 득점 궤적에서 공 전진 보상 합은 4.179, 골문 옆 밀기에서는 0이었다. 동일 골 사건의 축구 보상은 +8, 기존 목표·CP3 보상은 각각 0이었다.

마지막 벽 앞에서 시작한 득점 명령은 15.9초에 공식 CP3를 기록했다. 로봇을 리셋하지 않고 허들 진입 통로에 도달할 때까지 83개 상위 스텝을 더 실행했다. 진행 관측은 0.75, 공·골문 상대 위치 입력은 0이었고 득점 이후 축구 보상 절댓값의 합은 0이었다. 공 뒤 단독 장면의 득점은 4.5초였다. 추가로 같은 자세에서 무접촉 정렬과 벽을 거친 정렬을 각각 한 번 실행했다. 23초 창에서 무접촉 정렬의 할인 합은 1.410, 벽에 10회 접촉한 후 정렬한 경우는 −0.592였다. 두 행동은 접촉 횟수와 정렬에 걸린 시간도 달라진다. [벽 접촉 궤적 집계](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage3/integrated/wall.json) · [마지막 벽에서 허들 통로까지](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage3/integrated/checked-last_fin.json)

`scripts/train_navigation.py --stage full --spawn-mode coverage --partial-goals --rollout-mix six-task-transitions --num-envs 6 --steps-per-env 4 --seed 41 --iterations 1`에 새 출력 경로를 지정해 CPU PPO 업데이트를 실행했다. 보상 기본값이 `course_v2`로 기록됐고 여섯 과제에서 각 4전이가 같은 업데이트에 들어갔다. actor·critic MLP 최대 가중치 변화는 0.004005·0.003898이었다. [PPO 실행 기록](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage3/integrated/ppo.log)

위 CPU 1회 체크포인트를 개발용 공 뒤 자세 5개에서 결정론적으로 실행했다. 4/5회가 정렬 조건에 들어갔지만 정렬 후 골문을 향한 공 전진은 0/4, 득점은 0/5였고 다섯 번 모두 30초 시간 초과였다. 평가 JSON에 최초 정렬 시간과 정렬 후 최초 골 방향 전진 시간을 기록한다. 참조 명령으로 얻은 득점과 구분한다. [5개 개발 자세의 PPO 평가](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage3/integrated/development/soccer-ppo-model_0.json) · [같은 시작 상태의 공 뒤 행동 시험](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage3/integrated/checked-behind_ball.json)

전체 회귀 시험의 첫 단일 프로세스 실행은 종료 코드 137로 끝났다. 모든 테스트 파일을 두 묶음으로 순차 재실행해 14개와 41개, 총 55개가 통과했다. 새 회귀 시험은 반대편 정렬, 반복 회전과 공 왕복, 접촉 중 정렬, 다른 다섯 과제의 보상·관측·종료, 혼합 배치의 실제 득점·부분 리셋·중복 가점을 검사한다. [보상 관련 테스트](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage3/integrated/reward-tests.log) · [코스 관련 테스트](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage3/integrated/course-tests.log)

### GPU-10 · 여섯 구간 통합 정책의 첫 100회

OVHcloud NVIDIA A10, PyTorch 2.15.0+cu132, CUDAExecutionProvider, 시드 41. 실행 폴더는 `~/k1-stage5/mission/logs/navigation_stage6/six-task-stage4-r1hKZCPw`다. 네 돌출벽을 포함한 고정 개발 자세는 1단계 파일을 사용했다. 로컬과 서버의 Python 소스 37개, 보행 ONNX, 평가 자세 파일의 SHA-256이 일치했다.

```bash
python -u scripts/train_navigation.py --device cuda:0 --stage full \
  --spawn-mode coverage --partial-goals --rollout-mix six-task-transitions \
  --num-envs 252 --steps-per-env 16 --seed 41 --iterations 100 \
  --reward-mode course_v2 --output ../train
python -u scripts/evaluate_zigzag_ablation.py ../train/model_99.pt --device cuda:0 \
  --pose-manifest docs/six_task_evaluation_poses.json --development --output ../development
```

100회 학습은 4분 57초가 걸렸다. 실제 PPO 버퍼에서 100개 업데이트 모두 과제별 672전이였고 누적 과제당 67,200전이, 전체 403,200전이였다. 306개 유효 셀 모두에서 한 번 이상 새 에피소드가 시작됐고 사전 검증 자세로 대체한 횟수는 0이었다. 축구 학습 중에는 214개 완료 에피소드에서 6골이 나왔다. 요철 환경 행 43에서 물리 스텝 수치 리셋 1회가 발생했고 학습은 100회까지 이어졌다. 마지막 체크포인트는 업데이트 인덱스가 0부터 시작하는 `train/model_99.pt`다. [전이 및 종료 집계](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage4-r1hKZCPw/train/spawn_stats.json) · [학습 로그](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage4-r1hKZCPw/train.log)

| 개발 평가 | 목표 도달 또는 득점 | 벽에 접촉한 시도 |
|---|---:|---:|
| 평지 | 5/5 | 0/5 |
| 요철 | 5/5 | 3/5 |
| 코너 | 5/5 | 0/5 |
| 계단 | 5/5 | 3/5 |
| 지그재그 종점 | 5/5 | 5/5 |
| 축구 | 0/5 | 0/5 |

지그재그 종점 평가의 다섯 시도는 네 벽을 모두 통과했다. 벽 앞에서 바로 시작한 진단의 통과 수는 1~4번 순서로 5/5, 4/5, 5/5, 5/5였다. 2번 벽 앞 시드 102는 마지막 6초 동안 전진 명령 약 0.65 m/s를 냈지만 시작·끝 몸체 위치 간 변위가 약 2 cm였다. 표본 1회의 정체 사례이며 탐색 부족 여부는 미확정이다. 축구 평가에서는 공 0.35~0.49 m 앞까지 접근했지만 정렬 0/5, 골 방향 밀기 0/5, 득점 0/5였고 모두 30초 시간 초과였다. 전체 개발 평가 50회에서 낙상·수치 실패는 0회였다. 미사용 자세 144개는 최종 후보 평가에 사용한다. [50회 평가 집계](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage4-r1hKZCPw/report.json) · [여섯 구간 주행 궤적](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage4-r1hKZCPw/development-trajectories.png)

학습·평가 산출물 24개 파일의 SHA-256이 서버와 로컬에서 일치했다. 로컬 ONNX와 PyTorch의 관측 32개에서 속도 명령 최대 절대 오차는 1.79×10⁻⁷, 공식 실행기 CP0~4 명령 대조에서는 2.99×10⁻⁸ 이하였다. [ONNX 검증](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage4-r1hKZCPw/export.log)

### GPU-11 · 누적 200회와 지그재그 출구 목표 진단

GPU-10의 `model_99.pt`에서 정책·정규화·Adam을 복원해 다음 100회를 실행했다. 명령은 같은 미션 소스에서 `python -u scripts/train_navigation.py --device cuda:0 --resume ../train/model_99.pt --iterations 100 --output ../stage5-200/train`이다. 추가로 버퍼에서 구간별 67,200전이, 총 403,200전이를 확인했다. 학습 루프 5분, 수치 리셋 0회였다. 누적 200회 체크포인트는 `stage5-200/train/model_199.pt`다. 기존 평가의 초기 상태 SHA-256이 여섯 구간과 벽 앞 네 진단에서 각각 일치했다. [100·200회 개발 평가 대조](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage4-r1hKZCPw/stage5-200/comparison.json)

| 지표 | 누적 100회 | 누적 200회 |
|---|---:|---:|
| 평지 성공 | 5/5 | 3/5 |
| 요철 무접촉 성공 | 2/5 | 5/5 |
| 코너 성공 | 5/5 | 5/5 |
| 계단 성공 | 5/5 | 3/5 |
| 지그재그 네 벽 전체 통과 | 5/5 | 5/5 |
| 지그재그 종점 도달 | 5/5 | 0/5 |
| 축구 정렬·득점 | 각각 0/5 | 각각 0/5 |

지그재그의 접촉 시작 횟수는 21회에서 9회로 줄었다. 200회차 다섯 시도는 마지막 벽까지 넘었지만 종점 반경 안에 들어가지 못했다. 마지막 5초의 평균 전진 명령은 다섯 시도 모두 0.003 m/s 이하였다. 훈련용 마지막 벽 과제는 기존에 벽 뒤 목표에서 종료했다. 누적 200회에서 두 조건으로 분기해 동일 50회·201,600전이를 배정했다. 실험군의 `--zigzag-exit-waypoint`는 마지막 벽 목표에 이어 기존 평가 종점을 같은 에피소드에서 요구한다. 스폰 셀과 판정 반경·상위 관측·나머지 과제는 두 조건에 공통이다.

축구에서 가장 큰 골 방향 변위는 0.455 m였지만 정렬과 득점은 기록되지 않았다. 별도 밀기 진단은 공 뒤 0.32~0.46 m에 정렬된 충돌 없는 다섯 자세를 고정해 CPU에서 평가했다. 100회와 200회 PPO 모두 다섯 번 공이 움직이지 않았고, 같은 시작 상태에서 참조 밀기 명령은 5/5 득점했다. [고정 정렬 자세](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage4-r1hKZCPw/stage5-200/aligned-poses.json) · [참조 주행 결과](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage4-r1hKZCPw/stage5-200/aligned-reference.json)

250회 분기에서는 `train_navigation.py --device cuda:0 --resume ../../stage5-200/train/model_199.pt --iterations 50`에 `--no-zigzag-exit-waypoint` 또는 `--zigzag-exit-waypoint`를 적용했다. CPU 확인에서 마지막 벽 목표 도달은 에피소드를 유지하고 다음 목표를 종점으로 바꿨다. 관련 기존 테스트 10개 통과. 두 GPU 학습이 끝난 뒤 첫 평가 호출에서 격리 실행 폴더의 기본 보행 ONNX 경로가 존재하지 않아 시뮬레이터 초기화가 중단됐다. 같은 원본 보행 ONNX를 명시해 평가를 다시 실행했다. [CPU 회귀 테스트](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage4-r1hKZCPw/stage5-200/pytest.log) · [100회와 200회 주행 경로](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage4-r1hKZCPw/stage5-200/trajectory-comparison.png)

| 250회차 개발 시험 | 대조군 | 종점 목표 추가 |
|---|---:|---:|
| 평지 성공 | 4/5 | 5/5 |
| 요철 성공 | 5/5 | 5/5 |
| 코너 성공 | 5/5 | 5/5 |
| 계단 성공 | 1/5 | 2/5 |
| 지그재그 네 벽 전체 통과 | 5/5 | 5/5 |
| 지그재그 종점 도달 | 0/5 | 0/5 |
| 지그재그 전체 접촉 시작 횟수 | 15회 | 7회 |
| 축구 일반 시작 득점 | 0/5 | 0/5 |
| 축구 정렬 시작 득점 | 0/5 | 0/5 |

두 분기에서 업데이트당 구간별 672전이, 조건별 총 201,600전이와 같은 개발 시작 상태를 확인했다. 학습 중 수치 리셋은 두 조건 모두 0회였다. 새 목표 조건에서 완료된 마지막 벽 시작 에피소드 36개는 종점 성공이 0회였다. 대조군의 마지막 벽 성공 15/46은 벽 뒤 중간 목표에 대한 값이다. 이 실행에서는 새 목표가 종점 회복으로 이어지지 않았다. 축구 정렬 시작 추가 시험에서 두 조건 모두 공이 움직이지 않았다. 누적 400회까지의 자동 연장을 보류하고 다섯 이동 과제를 각각 5/5 달성한 100회 체크포인트를 현재 기준으로 보존했다. 최종 후보가 정해질 때까지 미사용 평가 144개는 보관한다. [250회 비교 집계](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage4-r1hKZCPw/stage5-branch/comparison.json) · [250회 정렬 시작 평가](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage4-r1hKZCPw/stage5-branch/aligned)

### CPU-25 · 공식 출발 조건의 연속 주행 (사용자 요청으로 중지)

네 체크포인트에 공식 기본 맵, 동일한 고정 하위 ONNX, 결정론적 상위 ONNX, headless 출발 분포를 적용했다. 시드 101로 만든 다섯 환경의 초기 qpos·qvel SHA-256이 정책별로 모두 일치했다. 시도 중 리스폰은 0회였다. 같은 공식 실행기에 0.1초 간격의 궤적·명령 기록을 추가했다. 250회 두 버전은 내보내기 후 실제 관측 16개·합성 관측 16개와 CP0~4 배포 명령을 검증했다.

| 상위 정책 | 요철 CP1 | 계단 CP2 | 심판 종료 | 사용자 중지 당시 진행 중 |
|---|---:|---:|---:|---:|
| 100회 | 5/5 | 5/5 | 5 | 0 |
| 200회 | 5/5 | 5/5 | 1 | 4 |
| 250회 기본 | 5/5 | 1/5 | 4 | 1 |
| 250회 출구 목표 | 5/5 | 3/5 | 5 | 0 |

완료된 15회는 모두 공식 정체 DNF였다. 중도 중지한 5회는 최종 성공률 계산에서 제외한다. 중지 시점까지 득점·완주는 관측되지 않았다. 100회는 다섯 번 모두 네 번째 벽 서쪽으로 빠져나와 몸체 중심이 공에 0.22~0.29 m까지 접근했다. 네 번은 공이 초기 위치에서 1.96~3.20 m 움직였고 한 번은 허들 통로로 굴러갔다. 250회 기본은 네 번 첫 계단 직전에 정체했다. 출구 목표 버전은 첫 계단 전과 상승 중에 한 번씩 정체했고 나머지 세 번은 마지막 벽 너머 x=2.06~2.12 m에서 마지막 5초 평균 전진 명령이 0이었다. 다음 실험 후보는 100회에서 마지막 벽 접근부터 공 뒤 정렬·골 방향 밀기까지 같은 에피소드로 학습하는 분기다. 코너 회전부터 첫 계단 상승까지 이어 걷는 비율도 같은 출발 조건에서 추적한다. 추가 학습은 시작하지 않았다.

재현은 mission에서 `scripts/run_course.py --device cpu --no-viewer --runs 5 --seed 101 --spawn-noise 0.05 --fall dnf --onnx ../policies/k1_stairs.onnx --navigation-onnx <정책> --csv <심판.csv> --trace <새궤적.csv>`를 프로젝트 Python으로 실행한다. [모델 해시와 정책별 궤적·심판 CSV](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage4-r1hKZCPw/official-continuous)


### CPU-26 · 200회 PPO의 여섯 구간 학습 신호 비교

누적 200회 `model_199.pt`를 로컬 CPU에서 진단했다. 시드 241~246, 매 배치 48환경 × 16 상위 스텝, 구간당 128전이와 전체 4,608전이다. 실제 학습 배치는 252환경과 구간당 672전이였다. 매 배치 시작에 상위 actor·critic과 관측 정규화 상태를 동일하게 복원했고, 하위 ROBOTIS ONNX 및 체크포인트에 저장된 보상·PPO 설정을 사용했다. RSL-RL의 가치 목표와 전역 advantage 정규화를 사용하고, PPO의 actor 손실(엔트로피 포함)과 critic 손실을 각각 구간별로 미분했다. 여섯 구간 gradient의 평균이 전체 손실을 직접 미분한 gradient와 일치하는지 매번 검증했다. 옵티마이저 스텝은 실행하지 않았다.

음수 코사인은 두 구간의 gradient가 서로 반대인 성분을 가진다는 뜻이다. `≤ −0.10` 횟수도 같이 적어 0 근처의 값과 구분했다. 이 문턱은 통계 검정 기준이 아니다.

| 구간 쌍 | Actor 평균 | Actor 음수 | Actor ≤ −0.10 | Critic 평균 | Critic 음수 | Critic ≤ −0.10 |
|---|---:|---:|---:|---:|---:|---:|
| 평지–요철 | -0.007 | 3/6 | 3/6 | -0.293 | 4/6 | 4/6 |
| 평지–코너 | 0.114 | 3/6 | 2/6 | -0.266 | 5/6 | 5/6 |
| 평지–계단 | 0.030 | 3/6 | 2/6 | 0.086 | 1/6 | 0/6 |
| 평지–지그재그 | 0.049 | 2/6 | 1/6 | 0.204 | 1/6 | 1/6 |
| 평지–축구 | 0.080 | 1/6 | 0/6 | 0.009 | 2/6 | 2/6 |
| 요철–코너 | 0.157 | 2/6 | 1/6 | 0.188 | 3/6 | 1/6 |
| 요철–계단 | 0.025 | 2/6 | 1/6 | 0.105 | 1/6 | 1/6 |
| 요철–지그재그 | 0.020 | 3/6 | 0/6 | -0.088 | 4/6 | 3/6 |
| 요철–축구 | -0.121 | 5/6 | 3/6 | -0.143 | 5/6 | 5/6 |
| 코너–계단 | 0.019 | 3/6 | 1/6 | -0.036 | 3/6 | 2/6 |
| 코너–지그재그 | -0.042 | 3/6 | 2/6 | -0.188 | 5/6 | 4/6 |
| 코너–축구 | -0.024 | 4/6 | 0/6 | -0.226 | 5/6 | 5/6 |
| 계단–지그재그 | -0.006 | 3/6 | 2/6 | -0.050 | 4/6 | 3/6 |
| 계단–축구 | -0.014 | 3/6 | 1/6 | -0.026 | 4/6 | 2/6 |
| 지그재그–축구 | 0.090 | 2/6 | 1/6 | 0.118 | 2/6 | 2/6 |

전체 코사인은 구간 gradient와 여섯 구간 평균 gradient 사이에서 계산했다. 이 값이 음수인 배치에서는 전체 평균 gradient를 따라 아주 작은 경사하강 스텝을 가정하면 해당 구간 손실이 1차 근사에서 증가한다. ‘나머지 5 음수’는 자기 구간을 뺀 다른 구간의 gradient 합이 해당 구간에 반대 성분을 가진 배치 수다. Norm은 배치별 gradient L2 크기의 평균이다.

| 구간 | Actor 전체 평균 | Actor 전체 음수 | Actor 나머지 5 음수 | Actor norm | Critic 전체 평균 | Critic 전체 음수 | Critic 나머지 5 음수 | Critic norm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 평지 | 0.255 | 0/6 | 1/6 | 0.976 | 0.134 | 1/6 | 2/6 | 1.228 |
| 요철 | 0.287 | 1/6 | 4/6 | 1.959 | 0.214 | 0/6 | 4/6 | 4.583 |
| 코너 | 0.219 | 1/6 | 2/6 | 1.096 | -0.096 | 4/6 | 5/6 | 1.311 |
| 계단 | 0.318 | 0/6 | 3/6 | 2.123 | 0.333 | 0/6 | 4/6 | 6.036 |
| 지그재그 | 0.696 | 0/6 | 3/6 | 4.038 | 0.745 | 0/6 | 3/6 | 10.661 |
| 축구 | 0.440 | 0/6 | 3/6 | 2.750 | 0.372 | 1/6 | 3/6 | 6.821 |

- 요철–축구의 actor 방향은 5/6에서 충돌했다(평균 −0.121). 그래도 전체 평균 actor 방향은 축구 손실을 6/6에서 낮추는 쪽이었다.
- 계단–지그재그는 actor 평균 −0.006으로 부호가 3/6만 음수였다. Critic도 평균 −0.050, 음수 4/6이었다. 나머지 다섯 구간의 합은 계단 actor 3/6, critic 4/6에서 반대 성분을 가졌지만, 계단 자체까지 포함한 전체 평균은 두 모델 모두 6/6에서 계단 손실을 낮추는 방향이었다.
- 코너 critic은 전체 평균과 4/6에서 반대 방향이었다(평균 −0.096). 평지–코너, 코너–지그재그, 코너–축구의 critic 쌍도 각각 5/6에서 음수였다. 이 조건에서 전체 평균의 불리한 방향이 가장 자주 관측된 과제는 코너의 가치 예측이다.

이 측정은 한 체크포인트의 새 CPU 배치에서 본 국소적인 손실 방향이다. 실제 Adam 모멘텀·경사 클리핑·여러 미니배치와 최적화 epoch를 거친 정책 행동, 과거 200→250회의 성능 저하 원인은 검증 범위에 포함하지 않았다. 계단 문제의 인과 검증에는 같은 체크포인트와 롤아웃에서 원래 PPO 업데이트와 코너→첫 단 경험을 별도로 보강한 업데이트를 대조하고, 공식 경계 자세에서 첫 단 진입을 비교할 수 있다.

미션 디렉터리에서 재현한다.

```bash
audit=logs/navigation_stage6/six-task-stage4-r1hKZCPw/gradient-audit
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  ../.venv/bin/python "$audit/audit_gradients.py" \
  logs/navigation_stage6/six-task-stage4-r1hKZCPw/stage5-200/train/model_199.pt \
  "$audit/metrics.json" --envs 48 --seeds 241 242 243 244 245 246
```

[배치별 원본 수치](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage4-r1hKZCPw/gradient-audit/metrics.json) · [실행 로그](kw_rl_termprj_2026/mission/logs/navigation_stage6/six-task-stage4-r1hKZCPw/gradient-audit/audit.log)

### CPU-27 · 넓은 상위 Actor 업데이트 확인

여섯 구간의 6환경에서 상위 16스텝을 수집해 구간별 16개의 실제 PPO 전이를 확인했다. 새 Actor `29 → 512 → 256 → 128 → 3`, Critic `29 → 64 → 64 → 1`, ELU 설정으로 CPU PPO 업데이트 1회와 체크포인트 저장이 완료됐다. Actor와 Critic의 최대 MLP 가중치 변화는 각각 0.00451193, 0.0045024231이었다. 신규 체크포인트의 저장 설정과 기존 누적 200회 체크포인트의 저장 설정을 읽어 각 Actor 크기를 대조했다. 이 실행은 모델 연결과 업데이트 검증이며 주행 성능은 평가하지 않았다.

미션 디렉터리에서 아래처럼 재현한다.

```bash
run_dir=$(mktemp -d /tmp/k1-wide-actor.XXXXXX)
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  ../.venv/bin/python -Bu scripts/train_navigation.py --device cpu --stage full \
  --spawn-mode coverage --partial-goals --rollout-mix six-task-transitions \
  --num-envs 6 --steps-per-env 16 --seed 41 --iterations 1 \
  --reward-mode course_v2 --output "$run_dir/run"
```

### GPU-12 · T4 넓은 Actor 200회 연속 학습

Tesla T4에서 Actor `512 → 256 → 128`로 스크래치 학습했다. Critic `64 → 64`, ELU, 시드 41, 구간당 42환경 × 상위 16스텝, 여섯 구간 균등 수집과 `course_v2`를 사용했다. 기존 200회 실험의 환경·보상·스폰 소스와 하위 ONNX 및 자세 목록을 대조했다. 하드웨어는 A10에서 T4로 바뀌었고, 이번에는 100회 저장 후 같은 프로세스에서 계속 학습했다.

252환경으로 3회 시험한 뒤 새 프로세스에서 200회를 연속 완료했다. 본학습 루프는 17분 56초였다. 200개 PPO 버퍼 전체에서 매번 구간당 672전이, 누적 구간당 134,400전이와 합계 806,400전이를 확인했다. 수치 리셋 0건, 훈련 중 축구 440개 완료 에피소드에서 득점 21건이었다. 이 수치는 학습 중 스폰과 탐색을 포함한 집계다. 고정 자세와 공식 연속 주행 성능은 측정 전이다.

미션 디렉터리에서 GPU 의존성을 활성화한 뒤 실행한다.

```bash
python -u scripts/train_navigation.py --device cuda:0 --stage full \
  --spawn-mode coverage --partial-goals --rollout-mix six-task-transitions \
  --num-envs 252 --steps-per-env 16 --seed 41 --iterations 200 --milestones 100 \
  --reward-mode course_v2 --output ../train
```

100회와 200회 체크포인트는 각각 `model_99.pt`, `model_199.pt`다. 두 파일의 서버·로컬 SHA-256을 대조했고 로컬에서 업데이트 인덱스와 Actor·Critic 구조를 읽어 확인했다. [100회 체크포인트](kw_rl_termprj_2026/mission/logs/navigation_stage6/wide-actor-t4-20261207/train/model_99.pt) · [200회 체크포인트](kw_rl_termprj_2026/mission/logs/navigation_stage6/wide-actor-t4-20261207/train/model_199.pt) · [학습 로그](kw_rl_termprj_2026/mission/logs/navigation_stage6/wide-actor-t4-20261207/train.log) · [훈련 집계](kw_rl_termprj_2026/mission/logs/navigation_stage6/wide-actor-t4-20261207/train/spawn_stats.json)

### GPU-12 보완 · 400회 연장 중지

T4에서 동일한 200회 가중치·옵티마이저를 복원해 훈련했으며 사용자 요청으로 중지했다. 마지막 완료 로그는 인덱스 268(누적 269회), 마지막 저장 재개점은 `model_250.pt`(누적 251회)였다. 종료 후 학습 프로세스 부재와 GPU 사용률 0%를 확인했다. 마지막 저장 파일과 로그를 로컬에 백업하고 서버의 SHA-256과 대조했다. 체크포인트 인덱스 250, 옵티마이저와 기존 확대 Actor 구조를 로컬에서 읽었다. [재개 체크포인트](kw_rl_termprj_2026/mission/logs/navigation_stage6/wide-actor-t4-20261207/interrupted-to-400/train-400/model_250.pt) · [중지까지의 로그](kw_rl_termprj_2026/mission/logs/navigation_stage6/wide-actor-t4-20261207/interrupted-to-400/train-400.log)

### CPU-28 · 계단 방향 보상 검증

기존 요철 보상은 동쪽 방향과의 정렬을 새 전진 거리의 조건으로 평가한다. 계단에는 북쪽 진행 방향 ±20° 안으로 정렬한 무접촉 전진을 같은 거리 단위로 평가하는 `--stairs-heading-reward`를 추가했다. 계단 0.30m 전부터 마지막 하강 단 끝까지 적용하고, 전체 코스에서는 CP1 뒤에만 활성화한다. `pytest -q -p no:cacheprovider tests/test_section_rewards.py`에서 8개가 통과했다. 각도, 정지, 후진과 재진입, 접촉, 구간 끝과 CP2 이후 지급 경계를 검증했다. 단독 계단 CPU 환경에서 시작 위치를 첫 단 0.24m 앞으로, yaw를 북쪽으로 고정하고 시드 103에서 상위 명령 `[1, 0, 0]`을 12스텝 적용했다. 12스텝 모두 가점이 발생했고 총 보상 항은 0.50030이었다. GPU 재학습은 시작하지 않았다.

### CPU-29 · 여섯 구간 공통 벽 감점

`NavigationEnv.step`의 공통 `wall_contact` 항을 접촉 시작당 −0.2에서 −0.5로 변경했다. 기존 실제 접촉 회귀 테스트 `tests/test_navigation_env.py::test_wall_contact_and_fall`이 통과했다. 별도로 여섯 과제를 한 행씩 배정한 CPU `six-task-transitions` 배치에서 벽 센서 신호를 주입해 접촉 시작·유지·해제·재접촉의 보상이 각 행에서 각각 −0.5·0·0·−0.5임을 확인했다. GPU 학습은 재개하지 않았다.

### CPU-30 · 축구 정렬 후 전진 보상 실행 검증

`--soccer-commit-reward`를 추가했다. `pytest -q -p no:cacheprovider tests/test_soccer_rewards.py`에서 4개가 통과했다. 이미 정렬된 시작, 정지, 각도 이탈, 후진·재전진, 벽 접촉, 공 이동 후 가점 종료, 득점 및 일부 행 리셋을 확인했다. 두 조건에서 평지·요철·코너·계단·지그재그·축구 각각 16전이로 CPU PPO 1회를 실행했다. 체크포인트를 저장했고 초기 actor·critic·정규화 상태 해시와 설정이 일치했다. 설정에서 달라진 항목은 축구 가점 옵션 하나였다. [CPU PPO 로그](kw_rl_termprj_2026/mission/logs/navigation_stage6/soccer-commit-cpu/ppo-smoke.log)

- CPU 공 뒤 참조 주행(시드 101, 행동 6가지). 정지와 정렬 전 접근까지만 한 경우의 새 가점은 0이었다. 득점 궤적은 20~30스텝에 전진 가점 +0.75, 33스텝에 첫 기존 골 방향 공 이동 보상, 45스텝에 득점이었다. 두 조건의 모든 기존 보상 항 합계는 항목별 차이 `1e-5` 미만이었고 득점 시점이 같았다. [기존 보상](kw_rl_termprj_2026/mission/logs/navigation_stage6/soccer-commit-cpu/behind-control.json) · [개선 보상](kw_rl_termprj_2026/mission/logs/navigation_stage6/soccer-commit-cpu/behind-commit.json)
- T4 마지막 벽부터 참조 주행(시드 101, 행동 6가지). 새 전진 가점은 132~143스텝에 합계 +0.75였다. 두 조건 모두 득점 궤적의 첫 골 방향 공 이동 보상은 149스텝, 득점은 158스텝이었다. 이후 86스텝 동안 축구 보상은 0이고 허들 통로에 들어갔다. 빗나간 행동도 공을 건드리기 전 들어맞은 전진에는 가점을 받았고 두 조건 모두 득점은 없었다. 독립 GPU 재생의 물리 상태가 조금씩 달라 일부 기존 항의 합은 일치하지 않았다. [기존 보상](kw_rl_termprj_2026/mission/logs/navigation_stage6/soccer-commit-cpu/t4-last-fin-control.json) · [개선 보상](kw_rl_termprj_2026/mission/logs/navigation_stage6/soccer-commit-cpu/t4-last-fin-commit.json)

`scripts/audit_soccer_rewards.py`에 `--soccer-commit-reward`와 `--device` 옵션을 추가했다. 공 뒤 검증은 `--start behind_ball --steps 100 --seed 101`, T4 연결 검증은 `--start last_fin --steps 255 --seed 101 --device cuda:0`로 재현한다. 새 보상의 PPO 득점률 개선은 아직 측정하지 않았다. GPU에서 새 보상으로 PPO 본학습을 실행하지 않았다.

### GPU-13 · 축구 정렬 후 전진 보상 병렬 비교

원격 작업 디렉터리는 `/root/k1-wide-actor-t4/soccer-commit-t4-20261207T141824Z`이다. 전송 후 훈련 코드, 보상 코드, 스폰 자세 목록과 고정 하위 ONNX의 SHA-256을 확인했다. 공통 실행은 `run.sh`에 보존했다. 두 조건 모두 `--device cuda:0 --stage full --seed 41 --spawn-mode coverage --partial-goals --rollout-mix six-task-transitions --reward-mode course_v2 --stairs-heading-reward --num-envs 252 --steps-per-env 16 --iterations 400 --milestones 200`을 사용한다. `control`은 `--no-soccer-commit-reward`, `commit`은 `--soccer-commit-reward`다. 초기 상태 SHA-256은 두 작업 모두 `bbed62a584032de3061e9299790bd3a6378ffd98e987c528c5599215abb31856`이었다. 시작 후 각 두 업데이트와 GPU 메모리 1,421MiB, 순간 GPU 사용률 91%를 확인했다. 정책 성능 평가는 별도 작업이다.

2026-12-08 00:16 KST에 두 조건이 400회 학습을 완료했다. 두 조건 모두 총 400개 배치가 여섯 구간별 672전이였으며 수치 리셋과 학습 예외는 없었다. 로컬 자동 복사 첫 실행은 프로세스 종료와 파일 확인이 겹친 시점에 종료되어 새 전진 보상의 마지막 체크포인트를 놓쳤다. 서비스를 다시 실행해 00:17 KST에 복사했고 두 조건의 200·400회 체크포인트와 최종 로그의 SHA-256을 검증했다. [학습 산출물](kw_rl_termprj_2026/mission/logs/navigation_stage6/soccer-commit-t4-20261207T141824Z)

### GPU-14 · V100S Actor·Critic 확대 학습

V100S에서 `wide-critic-v100-20261209T123156Z` 스크래치 학습을 시작했다. Actor와 Critic 모두 `512 → 256 → 128`이다. 시드 41, 252환경, 환경당 16스텝, 기존 축구 보상, 계단 방향 보상, 벽 감점과 여섯 구간 전이 할당을 이전 Original Soccer 실험과 맞췄다. 200·400회 체크포인트를 저장한다. 비교 기준인 T4 로그의 인덱스 10~189 중앙값은 단독 넓은 Actor 5.39초, 두 작업 병렬 Original Soccer 8.61초였다. 단독 T4 실험에는 벽·계단 보상 차이가 있다.

V100S 학습을 22:04 KST에 완료했다. 400개 배치 모두 여섯 과제별 672전이였으며 오류와 수치 리셋은 0건이었다. 회당 시간 중앙값은 전체 4.65초, T4와 같은 인덱스 10~189 구간 4.63초였다. 단독 T4의 5.39초보다 약 14% 짧았다. 전체 업데이트 시간 합은 1,870.2초였고, 두 체크포인트를 로컬에 복사해 SHA-256을 검증했다. [산출물](kw_rl_termprj_2026/mission/logs/navigation_stage6/wide-critic-v100-20261209T123156Z)

### CPU · 후속 축구·허들 보상 검증

`pytest -q tests/test_soccer_rewards.py tests/test_section_rewards.py --tb=short`에서 14개가 통과했다. 새 축구 테스트는 코스 좌표계에서 공 뒤 공간이 부족한 경우, 정렬·실제 전진, 한쪽 발 접촉, 빗나간 뒤 재정렬·재시도, 득점 중복 방지를 확인했다. 새 허들 테스트는 CP3 정렬·전진, 왕복과 CP2 제외, CP4 결승 전진을 확인했다. 낮은 허들 2환경으로 1회 PPO를 실행해 허들 전진 가점 0.0148과 저장을 확인했다. 전체 코스 6환경에서 Wide Critic 400을 복원하고 두 옵션을 켜 1회 PPO를 실행해 6개 과제당 16전이와 별도 `model_400.pt`를 확인했다. CP4부터 물리로 주행한 별도 시험은 11스텝에 결승선을 통과했고 `finish_advance` 합은 0.29760이었다. [CPU 로그 디렉터리](kw_rl_termprj_2026/mission/logs/soccer-hurdle-rewards-check)

최종 축구 보상은 `scripts/audit_soccer_rewards.py --start behind_ball --steps 50 --soccer-recovery-reward`로 참조 명령을 재생했다. 정지 조건은 전진 가점 0, 빗나간 밀기는 골 방향 이동 가점 0이었다. 득점 궤적의 첫 전진 가점은 8스텝, 첫 발–공 접촉은 30스텝, 골 방향 가점은 33스텝, 득점은 45스텝이었다. [축구 참조 재생](kw_rl_termprj_2026/mission/logs/soccer-hurdle-rewards-check/soccer-final.json)

### GPU-15 · Wide Critic 일곱 과제 추가 학습

20환경 검증에서 이전 400회 가중치·옵티마이저를 복원했다. 1회 PPO의 실제 버퍼 전이는 허들·축구 각각 80, 나머지 각각 32였고 별도 체크포인트 저장을 확인했다. 본학습 경로는 `logs/navigation_stage6/wide-critic-seven-task-20261209T132910Z`이며 허들·축구 각 25%, 기존 다섯 구간 각 10% 조건으로 추가 400회를 실행한다. 중간과 최종 체크포인트는 로컬에 자동 복사하여 해시를 대조한다.

누적 800회를 완료했다. 실제 버퍼 기록 400개에서 축구·낮은 허들 각각 960전이, 기존 다섯 구간 각각 384전이를 확인했다. 축구 공 시작 분포 기록은 기본 531회, 옆 456회, 뒤 402회였다. 오류와 수치 리셋은 0건이며 두 체크포인트와 최종 로그의 로컬 SHA-256을 검증했다.

### GPU-15 후속 · 400·600·800회 축구·허들 고정 시작점 비교

시드 101에서 축구 공 뒤·마지막 벽 직후·공 옆과 낮은 첫 허들 중앙·측면, 마지막 허들 직전의 고정 시작을 모델마다 재생했다. 축구의 정렬·득점은 세 모델 모두 0/3이었다. 발–공 접촉은 400회 0/3, 600회 2/3, 800회 0/3이었다. 800회는 축구 세 자세 모두에서 마지막 돌출벽의 x 위치보다 동쪽으로 이동했다. 낮은 허들 시작 후 결승선 도달은 400회 0/3, 600·800회 각각 3/3이었다. 무접촉 허들 통과는 세 모델 모두 0회였다. 사용자 GUI에서 본 800회 낙상은 이 고정 시작 세 자세에서는 재현되지 않았다.

추가 학습을 100회 단위로 나눈 득점은 16·13·6·4건이었다. 허들 통과 로그는 각각 558·989·1,066·1,158건이고 무접촉 통과는 모두 0건이었다. 구간마다 시작 장애물이 달라 통과 수를 시도당 성공률로 취급하지 않는다. [고정 자세 결과](kw_rl_termprj_2026/mission/logs/navigation_stage6/wide-critic-seven-task-20261209T132910Z/diagnostic/compare.json)

### GPU-15 후속 · 축구 정렬과 밀기 분리 진단

시드 101, 최대 상위 160스텝에서 벽 기준 공 뒤 정렬 자세와 위치 오차 22cm, 방향 오차 약 34°, 두 오차를 함께 넣은 자세를 재생했다. 600·800회 모두 방향 오차만 있을 때 정렬 판정을 얻었고, 위치 오차만 있거나 두 오차가 있을 때 정렬하지 못했다. 처음부터 정렬된 경우 600회는 공을 건드려 뒤로 보냈고 800회는 접촉하지 못했다. 방향 오차만 있었던 자세에서 600회는 득점했고 800회는 접촉하지 못했다. 같은 하위 보행 정책에 이미 정렬된 자세에서 직진 속도 0.25·0.45·0.65m/s를 명령한 시험에서는 0.45·0.65m/s로 두 반복 모두 득점했다. 따라서 시험한 자세의 밀기는 현 하위 정책으로 가능하다. [정렬 진단 결과](kw_rl_termprj_2026/mission/logs/navigation_stage6/wide-critic-seven-task-20261209T132910Z/diagnostic/alignment-probe.json)

### CPU · ROBOTIS 보행 순수 회전 추종

`k1_stairs.onnx`에 상위 Actor 대신 `vx=vy=0`과 `ωz=±0.25, ±0.60rad/s`를 2초간 직접 입력했다. 시드 101의 평지 네 자세와 공 뒤 네 자세에서 모두 명령 방향으로 회전했으며 낙상·벽 접촉은 없었다. 공 뒤 최대 수평 변위는 5.0~10.4cm, 회전각 절댓값은 21.0~63.0°였다. [원시 결과](kw_rl_termprj_2026/mission/logs/locomotion_probe/turn-current-gait-seed101.json)

### GPU · Wide Critic 400·600·800 축구 동일 자세 비교

시드 952와 과제별 고정 자세 20개로 위치·방향 정렬, 미리 정렬한 밀기와 마지막 벽 출구를 비교했다. 정렬 시험의 정렬 성공은 400·600·800회 순으로 6·1·1/20이었다. 미리 정렬한 밀기의 접촉은 18·15·0/20, 득점은 8·1·0/20이었다. 마지막 벽 출구의 득점은 세 모델 모두 0/20이었다. 800회에 공이 닿지 않는 현상이 동일 시작 자세에서도 재현됐다. [평가 결과](kw_rl_termprj_2026/mission/logs/navigation_stage6/soccer-split-20261209T150649Z/soccer-400-600-800.json)

### GPU · Wide Critic 400에서 축구 정렬·밀기 분리 재개

800회 시작 실험과 같은 소스와 보상·스폰·전이 조건을 사용한다. 초기 체크포인트만 Wide Critic 400으로 바꿔 저장된 Actor·Critic·옵티마이저를 복원했다. 360환경 × 16스텝이며 각 업데이트는 정렬 1,328전이, 밀기 1,312전이, 기존 다섯 구간 각 624전이이고 허들 전용 스폰을 포함하지 않는다. 추가 400회 연속 실행의 누적 600·800회를 구분하여 저장하고 자동 복사한다. 원격 실행 디렉터리는 `logs/navigation_stage6/soccer-split-from400-20261209T153413Z`이다.

### GPU · 축구 정렬 보상 강화 재학습

기존 400회 출발 실험을 사용자 요청으로 마지막 완료 인덱스 458에서 종료하고 후속 학습에서 제외했다. 원본 Wide Critic 400을 다시 복원한다. `--soccer-align-position-scale 0.8`과 `--soccer-align-success-reward 5`를 적용한다. 두 계수는 정렬 과제만 바꾸고 유지 시간은 0.20초다. 360환경, 전이 배분과 밀기 보상은 직전 설정을 사용한다. 20환경 스모크에서 PPO 업데이트와 저장을 확인했다. 새 실행 디렉터리는 `logs/navigation_stage6/soccer-split-align5-from400-20261209T154043Z`이며 누적 600·800회를 저장하고 로컬로 자동 복사한다.

시드 952의 고정 자세에서 Wide Critic 400과 정렬 +5 조건의 새 600회를 비교했다. 정렬 성공은 6/20→4/20, 사전 정렬 밀기의 접촉은 17/20→19/20, 득점은 8/20→1/20이었다. 마지막 벽 출구의 접촉은 2/20→14/20, 득점은 0/20→1/20이었다. 접촉이나 출구 접근 개선은 관측됐으나 기존 밀기 득점 성능은 유지하지 못했다. [고정 자세 결과](kw_rl_termprj_2026/mission/logs/navigation_stage6/soccer-split-align5-from400-20261209T154043Z/soccer-evaluation-600.json)

### GPU · 축구 공 이동 방향 보상 비교

`--soccer-directional-push-reward`를 추가했다. 밀기 과제와 일반 축구 단계에서 골문 중앙까지 공 거리가 줄어드는 데 +3점/m, 늘어나면 −3점/m을 적용하고 공→골문 축을 가로지르는 이동에 −1점/m을 적용한다. 밀기 이전의 실제 몸체 전진 보상과 득점 +8, 정렬 과제의 ±0.8점/m·성공 +5, 스폰과 전이 할당은 직전 조건을 사용했다. CPU에서 골 방향·역방향·횡이동·정지·왕복 보상을 검증했다. V100S 20환경에서 PPO 1회와 체크포인트 저장을 확인한 뒤 원본 Wide Critic 400에서 360환경 추가 400회를 시작했다. 실행 경로는 `logs/navigation_stage6/soccer-split-directional-from400-20261209T162451Z`다. 누적 600·800회를 별도 저장하고 해시 검증과 함께 자동 복사한다.

방향 보상 600회, 이전 정렬 강화 600회 및 Wide Critic 400을 한 평가 실행에서 시드 952와 같은 위치 20개씩으로 비교했다. 400·이전 600·방향 보상 600 순으로 정렬 성공 6·3·8/20, 사전 정렬 시작의 발 접촉 16·19·0/20과 득점 7·1·0/20, 마지막 벽 출구 득점 0·1·0/20이었다. 새 보상 600회는 정렬 성공을 일부 늘렸지만 사전 정렬로 시작해도 공에 닿지 않았다. [결과](kw_rl_termprj_2026/mission/logs/navigation_stage6/soccer-split-directional-from400-20261209T162451Z/soccer-evaluation-600.json)

방향 보상 추가 400회 학습이 완료됐다. 수치 리셋·학습 오류는 0건이고 800회 로컬 체크포인트와 로그의 SHA-256을 확인했다. 800회 평가의 시드·60개 로봇 시작 자세·공 좌표가 600회 평가와 일치했다. 600→800회 정렬 성공 8→8/20, 사전 정렬 상태 접촉 0→1/20, 득점 0→0/20, 마지막 벽 출구 득점 0→0/20이었다. [800회 평가](kw_rl_termprj_2026/mission/logs/navigation_stage6/soccer-split-directional-from400-20261209T162451Z/soccer-evaluation-800.json)

### GPU · 기존 축구 보상 여섯 과제 장기 학습

V100S의 `logs/navigation_stage6/original-soccer-six-scratch-20261209T172431Z`에서 기존 Wide Critic 400과 같은 기본 축구 보상, 계단 방향 보상, 벽 접촉 감점, 고정 하위 ONNX를 사용해 새 모델을 학습한다. 환경 수를 360으로 늘려 여섯 과제별 960전이를 수집한다. `--iterations 800 --milestones 400 600`으로 이어서 학습하고 400·600·800회 모델을 로컬에 자동 복사한다.

800회 연속 학습을 완료했다. 모든 업데이트가 여섯 과제 각 960전이였으며 수치 리셋은 0건이다. 400·600·800회 체크포인트는 로컬 복사 후 SHA-256을 검증했다. V100S에서 `evaluate_soccer_split.py --device cuda:0 --cases 20 --seed 952`로 네 가중치를 같은 축구 자세 60개에서 검증했다. `evaluate_zigzag_ablation.py --device cuda:0 --suites flat rough corner stairs zigzag --development --pose-manifest docs/six_task_evaluation_poses.json`으로 나머지 구간에서 동일한 초기 상태 해시와 구간당 5자세를 확인했다.

| 지표 | 기존 Wide Critic 400 | 새 400 | 새 600 | 새 800 |
|---|---:|---:|---:|---:|
| 평지 목표 도달 / 5 | 3 | 3 | 2 | 0 |
| 요철 목표 도달 / 5 | 5 | 5 | 5 | 5 |
| 코너 목표 도달 / 5 | 5 | 5 | 5 | 4 |
| 계단 목표 도달 / 5 | 5 | 5 | 4 | 4 |
| 지그재그에서 네 벽 통과 / 5 | 5 | 5 | 5 | 5 |
| 지그재그 종점 도달 / 5 | 5 | 2 | 0 | 0 |
| 어긋난 축구 자세에서 정렬 성공 / 20 | 6 | 0 | 0 | 1 |
| 어긋난 축구 자세에서 득점 / 20 | 2 | 2 | 0 | 0 |
| 사전 정렬 자세에서 발·공 접촉 / 20 | 18 | 20 | 2 | 0 |
| 사전 정렬 자세에서 득점 / 20 | 7 | 3 | 1 | 0 |
| 마지막 벽 출구에서 득점 / 20 | 0 | 0 | 0 | 0 |

벽 접촉 시작 횟수는 계단에서 기존 400·새 400·600·800 순으로 0·7·21·14회, 지그재그에서 5·0·48·1회였다. 새 800회는 지그재그 네 벽을 5회 모두 통과했으나 전부 시간 제한 안에 종점에 도달하지 못했다. 이 단일 학습 시드와 고정 개발 평가에서는 학습을 800회로 늘려도 축구와 기존 과제의 동반 개선을 확인하지 못했다. 공식 출발부터 완주와 허들 수행은 이번 평가 범위에서 제외했다. [축구 결과](kw_rl_termprj_2026/mission/logs/navigation_stage6/original-soccer-six-scratch-20261209T172431Z/validation/soccer.json) · [구간별 결과](kw_rl_termprj_2026/mission/logs/navigation_stage6/original-soccer-six-scratch-20261209T172431Z/validation/retention)

### GPU · 공 뒤 55cm 정렬만 학습

`--stage soccer --reward-mode soccer_align55 --lap-observations --num-envs 256 --steps-per-env 16 --iterations 200 --seed 41`을 사용한다. 하위는 기존 고정 계단 ONNX다. 공 좌표를 명목 위치로부터 축별 최대 0.19m 이동시킨다. 공 주변 네 방향과 지그재그 출구를 각 네 방위로 나눠 충돌·지지 검사를 통과한 자세를 16개씩 갖췄다. 접근에는 공 뒤 목표까지의 실제 거리 감소를 보상한다. 마지막 0.8m에서 목표와 가까울수록 기하 코사인과 몸체 방향 코사인의 변화에 더 큰 비중을 둔다. 목표 12cm 이내, 몸체 각도 20° 이내, 기하 코사인 0.98 이상, 공 뒤에 위치, 벽·발 접촉 없이 0.20초 유지하면 성공 +3과 함께 종료한다. 공에 발이 닿거나 2cm 이상 공을 움직이면 -2로 종료한다. 기존 시간·명령 변화·벽 접촉·낙상 비용을 쓴다. HierKick의 기하 보상을 55cm 정렬 과제에 맞춘 실험이다. 평가 시드 952에서 초기·최종 가중치를 같은 160자세에서 비교하고, 종점 코사인과 공 뒤 조건을 별도 기록한다.

### GPU · 55cm 정렬 후 리셋 없는 고정 직진

누적 400회 상위 정책을 V100S의 시드 953·1673에서 평가했다. 두 속도에서 동일한 320개 시작 자세를 확인했다. 기존 정렬 판정 직후 다음 하위 제어 스텝에 `(vx, 0, 0)`을 적용하며 위치·보행 상태를 재설정하지 않는다. 직진 제한은 6초이고, 낙상 없이 공식 골라인을 넘으면 득점이다. 상위 정책은 정렬 구간에 사용했다. 두 속도 모두 정렬 312/320(97.5%)이며, 직진 0.45m/s는 139/312(44.6%), 0.65m/s는 173/312(55.4%) 득점했다. 전체 대비 139/320, 173/320이었다. 지그재그 출구의 정렬은 62/62, 득점은 28/62와 37/62였다. 직진 중 새 벽 접촉 시작은 각각 984회와 1,129회, 낙상은 0회와 1회였다. 같은 자세에서 0.45m/s만 득점한 경우 28회, 0.65m/s만 득점한 경우 62회였다. 원본을 로컬에 복사하고 SHA-256을 검증했다. [원본 결과](kw_rl_termprj_2026/mission/logs/navigation_stage6/soccer-align55-200-20261210/extension/straight-push.json)

### GPU · 코사인 0.99와 몸체 방향 8° 정렬 400회

55cm 목표·12cm 위치 오차·0.20초 유지와 고정 하위 ONNX를 사용했다. 시드 41, 256환경 × 16스텝에서 새 정책을 스크래치로 200회 학습하고 자체 체크포인트에서 200회를 추가했다. V100S 평가의 시드 953·1673과 시작 자세 320개가 두 모델에서 일치했고 정렬 임계값과 직진 0.65m/s·6초 조건도 동일했다. 이전→새 400회에서 정렬 성공 311→309/320, 정렬 후 득점 255/311→272/309, 전체 득점 255→272/320, 지그재그 출구 득점 50→54/62, 정렬 중 공 접촉 또는 이동 8→11, 직진 중 벽 접촉 시작 461→336, 낙상 0→0이었다. 결과와 체크포인트는 로컬에 복사하고 SHA-256을 검증했다. [비교 결과](kw_rl_termprj_2026/mission/logs/navigation_stage6/soccer-align55-tight400-20261210/comparison.json)

### GPU · 정렬 완료 스냅샷을 사용한 별도 밀기 PPO

정렬 400회 모델을 고정한 채 각 환경에서 정렬 성공 직후 적분 상태와 보행 이력을 네 건씩 저장했다. 256환경에서 총 1,024개 상태를 얻었다. 정렬 모델의 Actor·Critic을 복사하고 새 Adam과 초기 학습률 3e-4로 밀기 전이만 학습했다. 업데이트당 4,096전이, 득점 +8, 밀기 중 첫 벽 접촉 −3을 사용했다. 200회 업데이트 중 수치 실패는 기록되지 않았다. 고정 직진과 학습 정책은 시드 953·1673의 같은 320자세에서 각각 309회 정렬했다. 고정 직진은 268회 득점하고 91회 벽에 닿았다. 학습 정책은 309회 밀기 시간 초과, 득점 0회, 벽 접촉 0회였다. 코드상 성공과 접촉 보상은 학습 중 일부 전이에서 관측됐으나, 고정 평가의 실패 원인은 명령 궤적을 별도로 점검해야 한다. [평가 원본](kw_rl_termprj_2026/mission/logs/navigation_stage6/soccer-push-200-20261210/evaluation.json)

### GPU · 공 진행 중간 보상을 추가한 밀기 PPO

동일한 엄격 정렬 400회 모델에서 새 Adam으로 시작해, 실제 정렬 종료 상태 1,024개를 수집한 뒤 200회 학습했다. 공 진행 ±3점/m, 첫 접촉 전 방향 개선 0.5점/rad, 득점 +8, 첫 벽 접촉 −3을 사용했다. 수치 실패와 학습 중 득점 보상은 0건이었다. 동일한 GPU 320자세에서 고정 직진과 밀기 PPO의 정렬은 각각 309회였다. 고정 직진은 270회 득점하고 89회 시도에서 벽에 닿았다. 밀기 PPO는 309회 모두 시간 초과였고 득점·벽 접촉이 각각 0회였다. 시드 953의 32환경에서 밀기 전환 직후 하위 보행에 전달되는 명령을 추가로 계측했다. 수집한 320개 명령 중 308개의 전진 속도가 0이었고, 세 축 중앙값은 0m/s, +0.25m/s, +0.60rad/s였다. 전환 후 밀기 PPO의 명령이 적용됐으며 주로 횡이동과 회전을 지시했다. 원본 결과와 50·100·200회 가중치의 로컬 SHA-256을 확인했다. [평가 결과](kw_rl_termprj_2026/mission/logs/navigation_stage6/soccer-push-progress-200-20261210/evaluation.json)

### GPU · 첫 접촉 전 로봇 접근 보상을 적용한 밀기 PPO

동일한 정렬 400회 원본에서 밀기용 Actor와 Critic을 복사해 새 Adam으로 200회 학습했다. 첫 접촉 전 로봇→공 거리 변화 ±2점/m, 공→골문 거리 변화 ±3점/m, 득점 +8, 첫 벽 접촉 −3을 사용했다. 이전 실험의 밀기 중 방향·횡오차 항은 제거했다. 시드 953·1673의 같은 320개 시작 자세에서 고정 직진과 밀기 PPO 각각 309회 정렬했다. 고정 직진은 272/309회 득점, 밀기 PPO는 53/309회 득점이었다. 전체 320시도 중 벽 접촉 시도는 88회와 13회, 벽 접촉 없이 득점은 221회와 52회였다. 낙상은 모두 0회였다. 가중치와 원본 평가를 로컬로 복사하고 SHA-256을 검증했다. [평가 원본](kw_rl_termprj_2026/mission/logs/navigation_stage6/soccer-push-approach-200-20261210/evaluation.json)

### GPU · 밀기 코사인 정렬 보상 스모크

GPU의 미션 디렉터리에서 `python -u scripts/train_soccer_push.py logs/navigation_stage6/soccer-align55-tight400-20261210/extension/model_399.pt --num-envs 16 --snapshots-per-env 1 --iterations 1 --output logs/navigation_stage6/soccer-push-cosine-smoke-20261210T092036Z`를 실행했다. 256전이로 PPO 업데이트 한 번을 완료했다. 정렬 보상 로그 0.0023, 수치 실패 0건이며 이번 업데이트에서는 공 이동 보상과 득점이 없었다. 통제된 CPU 텐서 검증에서는 접촉 후 공 진행에 대한 보상과 공이 로봇에서 멀어졌을 때 가점 제외를 확인했다. 연속 밀기 효과를 비교하려면 동일한 평가 자세에서 득점률과 공 진행 중 로봇이 공 가까이 따라간 거리의 비율을 함께 측정한다.

### GPU · 밀기 코사인 정렬 보상 200회

엄격 정렬 400회 가중치에서 밀기 PPO 200회를 새로 시작했다. 접근 보상 비교군과 동일한 320개 출발 자세 및 그룹을 원본 JSON에서 확인했다. 정렬 성공은 양쪽 모두 309회였고, 이후 득점은 접근 보상만 적용한 모델 53회, 코사인 가점을 추가한 모델 209회였다. 무접촉 득점은 52→208회, 벽 접촉 시도는 13→6회, 낙상은 양쪽 0회였다. 같은 평가 실행에서 0.65m/s 고정 직진은 269회 득점, 벽 접촉 시도 91회였다. 학습 가중치 3개와 평가 원본의 로컬 복사 및 해시 검증을 완료했다. [평가 원본](kw_rl_termprj_2026/mission/logs/navigation_stage6/soccer-push-cosine-200-20261210T092440Z/evaluation.json)

### CPU · 높이 조건화 허들 하위 PPO 스모크

`python scripts/train_hurdle.py --init-walking ../policies/k1_stairs.onnx --num-envs 4 --heights .143 .35 --steps-per-env 24 --iterations 1 --export-onnx --output logs/hurdle-warm-smoke-20261210`으로 96전이와 PPO 업데이트 1회를 완료했다. 입력 80개가 같은 임의 샘플 16개에서 초기화한 Actor와 원본 ONNX의 관절 제어 최대 절대 차이는 9.54e−7이었다. 별도 스모크에서 0.143·0.24·0.35m로 체크포인트를 재개한 뒤 보너스 위치의 결정론 평가를 확인했다. 한 번 업데이트한 모델은 두 시도 모두 낙상했다. 실제 MuJoCo 충돌을 유도한 환경에서 접촉·여유 공간 감점을 확인했고, 허들 뒤 착지 자세를 넣은 환경에서 착지 가점과 환경별 리셋을 확인했다. 이 검증은 학습된 허들 통과를 재현한 결과와 구분한다.

### GPU · 14.3cm 하위 허들 PPO 첫 200회

V100S에서 기존 계단 ONNX Actor를 복사해 128환경 × 24스텝으로 100회 업데이트했고, Actor·Critic·Adam을 복원해 같은 높이에서 100회를 추가했다. 614,400전이를 수집했으며 순수 학습 시간은 107초와 106초였다. 각 모델을 시드 953의 64환경에서 결정론적으로 시험했다. 100회와 200회의 안정 착지는 6·56회, 무접촉 착지는 각각 0회, 허들 접촉 시도는 10·64회, 낙상은 55·8회, 시간 초과는 3·0회, 수치 실패는 각각 0회였다. 발별 통과 및 접촉은 중복 가능하다. 200회차에서 통과와 착지가 개선됐지만 모든 시도에서 허들과 접촉했다. 검증 파일은 [실행 폴더](kw_rl_termprj_2026/mission/logs/hurdle-low-200-20261210T115807Z)에 보관했다.

### CPU · CourseFollower 낮은 허들 발 접촉 진단

기본 코스의 낮은 허들 3개에서 `CourseFollower`의 마지막 경로와 원본 `k1_stairs.onnx`를 실행했다. 시드 953, 남쪽 방향으로 정렬해 정지 상태에서 허들 중심선 0.65m 앞의 통로 중앙과 0.80m 앞의 가로 오프셋 0.04m에서 각각 시작했다. 중앙 시작은 세 허들 모두 발 접촉 후 양발 통과(접촉 제어 프레임 38·40·38), 오프셋 시작은 모두 접촉 후 낙상(60·83·73)이었다. 무접촉 통과는 0/6이다. 접촉 제어 프레임은 접촉 이벤트 수가 아니며 평가 시작 자세는 하위 PPO 64시도와 다르다. 공식 완주 로그는 발 접촉을 기록하지 않으므로 이 진단을 전체 랩의 무접촉 여부로 해석할 수 없다.


### CourseFollower 허들 미리보기

`python scripts/run_course.py --device cpu --no-viewer --runs 1 --spawn-noise 0 --seed 953 --reference-hurdles low --trace <CSV>`와 같은 명령의 `high` 변형을 실행했다. 공식 맵에서 통로 중앙, 첫 대상 허들 중심 0.65m 전, 남향으로 시작했다. 두 구간 초기 전진 명령은 0.30m/s였다. 낮은 구간에서는 몸통이 세 장애물의 위치를 지났으며, 35cm 허들에서는 12초 동안 몸통이 장애물 앞에 머물렀다. 이번 추적은 몸통 위치와 속도 명령을 기록했다. 발 접촉은 앞선 낮은 허들 진단을 참조한다.


### GPU · 14.3cm 허들 1차 두 번째 발 보상

V100S에서 기존 하위 허들 200회 Actor·Critic·옵티마이저를 복원해 시드 41, 128환경 × 24스텝 × 100회(307,200전이)로 학습했다. `train_hurdle.py --reward-mode second_step --milestones 50 --iterations 100`을 사용했다. 세 정책을 시드 953의 동일한 64개 시작 상태에서 평가했다. 기준 모델에서 새 센서를 사용한 재평가의 안정 착지는 55회로, 이전 평가의 56회와 구분한다.

| 평가 | 기존 200 | +50 | +100 |
|---|---:|---:|---:|
| 안정 착지 | 55 | 63 | 61 |
| 두 번째 발 윗면 디딤 후 통과 | 15 | 7 | 21 |
| 두 번째 발 무접촉 통과 | 44 | 37 | 27 |
| 두 번째 발의 조건을 만족한 안정 착지 | 51 | 43 | 45 |
| 두 번째 발 앞면 접촉 | 2 | 19 | 16 |
| 낙상 | 7 | 0 | 3 |

수치 실패는 세 정책 모두 0회였다. 1차 학습 후 전체 안정 착지는 늘었으나, 앞면 접촉이 늘고 목표 행동과 안정 착지를 함께 충족한 횟수는 줄었다. 보상 크기나 항별 효과는 이번 단일 실험으로 분리할 수 없다. [실행 명령과 평가](kw_rl_termprj_2026/mission/logs/hurdle-second-step-100-20261210T130829Z/)


### GPU · 14.3cm 허들 보행 접근 200회

기존 1차 누적 300회 모델을 V100S에서 `--approach .85 1.20 --seconds 6.5 --reward-mode second_step --iterations 200 --milestones 100`으로 재개했다. 시드 41, 128환경 × 24스텝으로 614,400전이를 수집했다. 열마다 시드 953의 64시도를 사용했다. 진입 속도는 첫발이 앞 경계에 진입하는 제어 스텝 직전 몸체의 전진 성분이다. 긴 접근 평가에서는 세 모델 모두 64시도가 앞 경계에 도달했다.

| 평가 | 재개 전 긴 접근 | +100 긴 접근 | +200 긴 접근 | +200 짧은 접근 |
|---|---:|---:|---:|---:|
| 안정 착지 | 56 | 60 | 58 | 60 |
| 두 번째 발 조건 충족 및 안정 착지 | 47 | 42 | 48 | 55 |
| 두 번째 발 윗면 디딤 후 통과 | 4 | 12 | 18 | 2 |
| 두 번째 발 무접촉 통과 | 48 | 31 | 36 | 57 |
| 두 번째 발 앞면 접촉 | 11 | 20 | 8 | 7 |
| 양발 무접촉 안정 착지 | 0 | 0 | 0 | 4 |
| 평균 진입 속도(m/s) | 1.49 | 1.14 | 1.53 | 1.32 |

로컬 산출물 SHA-256 검증을 완료했다. [실행 명령과 평가](kw_rl_termprj_2026/mission/logs/hurdle-walk-in-200-20261210T132115Z/)


### GPU · ROBOTIS 보행 참조와 허들 PPO 혼합 200회

V100S에서 기존 500회 모델의 Actor·Critic·Adam을 복원했다. 업데이트당 64환경 × 24스텝의 ROBOTIS `k1_flat.onnx` 전이는 Actor 행동 모방에, 64환경 × 24스텝의 14.3cm 허들 전이는 PPO에 사용했다. 200회 동안 과제당 307,200개 전이를 사용했다. 허들 보상과 0.85–1.20m 접근 범위를 유지했다. 평가 시드 953이며 각 도메인은 64시도다.

| 지표 | 재개 전 | +100 | +200 |
|---|---:|---:|---:|
| 평지 5초 유지 | 25 | 51 | 64 |
| 평지 낙상 | 19 | 7 | 0 |
| 평지 통로 이탈 | 20 | 6 | 0 |
| 평지 평균 전진 속도 오차(m/s) | 1.00 | 0.86 | 0.54 |
| 허들 안정 착지 | 58 | 50 | 62 |
| 두 번째 발 조건 충족 및 허들 안정 착지 | 48 | 46 | 57 |
| 두 번째 발 앞면 접촉 | 8 | 5 | 6 |
| 허들 양발 무접촉 안정 착지 | 0 | 0 | 0 |

로컬 체크포인트 및 평가 SHA-256을 검증했다. [실행 명령과 평가](kw_rl_termprj_2026/mission/logs/hurdle-flat-teacher-200-20261210T133601Z/)


**GPU · 14.3cm 허들 2차 A–D 실행.** 네 분기 모두 누적 700회 Actor·Critic·Adam, 시드 41, 평지 64환경과 허들 64환경에서 각 24스텝으로 시작했다. 계획 평가 시드 953, +200·+400 저장. 결과는 각 실험 디렉터리의 평가 JSON에 저장한다. [명령과 결과 폴더](kw_rl_termprj_2026/mission/logs/hurdle-stage2-abcd-20261210T141254Z/)

### GPU · 낮은 허들 2차 A–D 평가

같은 64개 허들 시작 자세와 같은 64개 평지 시작 자세에서 비교했다. A는 두 추가 감점 없음, B는 첫발 앞면 −0.25, C는 두 번째 발 윗면 −0.25, D는 두 감점을 함께 적용했다. 네 실험은 동일한 초기 700회 체크포인트와 학습 시드 41에서 시작했다. 평지 속도 오차 단위는 m/s다.

| 모델 | 두 번째 발 첫 착지 무접촉 및 안정 착지 | 안정 착지 | 양발 포함 전체 무접촉 안정 착지 | 첫발 앞면 접촉 | 두 번째 발 윗면 접촉 | 두 번째 발 앞면 접촉 | 허들 시간 초과 | 평지 5초 유지 | 평지 속도 오차 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 기준 700회 | 51 | 61 | 0 | 64 | 11 | 6 | 1 | 64 | 0.54 |
| A +200 | 60 | 64 | 9 | 37 | 1 | 3 | 0 | 64 | 0.51 |
| A +400 | 63 | 63 | 25 | 22 | 1 | 0 | 0 | 64 | 0.25 |
| B +200 | 49 | 63 | 10 | 36 | 1 | 1 | 0 | 59 | 0.53 |
| B +400 | 55 | 64 | 23 | 29 | 5 | 8 | 0 | 64 | 0.54 |
| C +200 | 54 | 63 | 0 | 50 | 8 | 3 | 0 | 64 | 0.31 |
| C +400 | 48 | 60 | 3 | 48 | 9 | 9 | 0 | 62 | 0.98 |
| D +200 | 55 | 64 | 3 | 35 | 4 | 6 | 0 | 64 | 0.56 |
| D +400 | 60 | 63 | 27 | 10 | 2 | 2 | 0 | 63 | 0.75 |

최우선 지표는 A +400이 63/64로 가장 높았다. D +400은 전체 무접촉 안정 착지 27/64와 첫발 앞면 접촉 10/64를 기록했다. 각 분기 체크포인트는 +200과 +400의 두 개다. 로컬 체크섬과 8개 ONNX의 체크포인트 대비 관절 명령 일치를 확인했다. [평가 자료](kw_rl_termprj_2026/mission/logs/hurdle-stage2-abcd-20261210T141254Z/)


**GPU · 낮은 허들 2차 D 추가 400회.** D+400의 Actor·Critic·Adam을 복원해 기존 D와 같은 보상, 64환경×24스텝씩 허들 PPO와 기본 ROBOTIS 평지 행동 모방, 학습 시드 41로 재개했다. 시드 953의 허들·평지 64자세를 두 체크포인트에 적용한다. [실행 폴더](kw_rl_termprj_2026/mission/logs/hurdle-stage2-d-continue-400-20261210T152901Z/)


**GPU · 낮은 허들 2차 D 후속 평가 결과.** 시드 953의 동일 64개 자세에서 D+400·D+600·D+800 안정 착지는 63·64·63회, 전체 무접촉 안정 착지는 27·11·1회, 두 번째 발 무접촉 첫 착지 이후 안정 착지는 60·54·58회, 두 번째 발 윗면 접촉은 2·3·1회, 첫발 앞면 접촉은 10·23·26회였다. 평지 5초 유지 63·64·64회, 평균 전진 속도 오차 0.75·0.33·0.28m/s였다. 파일 해시를 확인했다. [평가 결과](kw_rl_termprj_2026/mission/logs/hurdle-stage2-d-continue-400-20261210T152901Z/D/)


**GPU · 두 번째 발 접촉 감점 강화.** 기존 D+400의 Actor·Critic·Adam을 복원해 시드 41에서 64환경×24스텝씩 평지 행동 모방과 허들 PPO를 유지했다. 둘째 발 앞면·윗면 최초 접촉 감점만 강화했다. 첫발 윗면 가감점은 0점이다. 평가 시드 953에서 기준 D+400과 추가 200·400회를 비교한다. 선행 CPU ONNX 재생 16자세에서 D+400→D+800의 첫발 윗면 10N 이상 접촉은 6→12회, 둘째 발은 1→0회였다. [실행 폴더](kw_rl_termprj_2026/mission/logs/hurdle-second-contact-400-20261210T155525Z/)


**GPU · 둘째 발 감점 강화 결과.** 앞면 −1, 윗면 −0.5, 첫발 윗면 0인 조건을 기존 D+400에서 400회 학습했다. D+400·추가 +200·추가 +400의 허들 안정 착지는 62·61·63회, 둘째 발 앞면 접촉 1·2·0회, 윗면 접촉 2·0·1회, 첫발 윗면 10N 이상 지지는 29·27·54회였다. 전체 무접촉 착지는 27·24·1회, 첫 무접촉 착지 후 안정 착지는 58·56·62회였다. 평지 속도 오차는 0.75·0.36·0.22m/s였다. +200 허들 평가의 수치 종료 1건은 64회 집계에 유지했다. [실험과 평가 복구 명령](kw_rl_termprj_2026/mission/logs/hurdle-second-contact-400-20261210T155525Z/)


**GPU · 고정 D+400 전환의 상위 PPO 실행.** 기존 상위 600회 Actor·Critic 및 입력 정규화를 복원하고 새 Adam으로 시작한다. 기존 상위 구간·중앙 정렬 보상, 고정 ROBOTIS 계단 보행과 D+400, 1.00m/s 상위 전진 상한, 64환경×16스텝, 시드 41을 사용한다. [재현 명령](kw_rl_termprj_2026/mission/logs/upper-hurdles-fixed-switch-20261212T054822Z/)


**GPU · 고정 D+400 전환 상위 PPO 평가.** 시드 10000–10006의 동일 보류 7자세로 비교했다. 초기·+200·+400 순서로 [구간 도달, 낙상, 전체 벽 접촉 시작, 모드 중 벽 접촉 시작, 안정 허들 통과, 발 무접촉 통과, 발 접촉이 발생한 허들]은 [[5, 2, 29, 7, 6, 1, 8], [5, 2, 4, 4, 7, 0, 10], [7, 0, 3, 0, 9, 0, 11]]였다. 시작 위치별 남은 허들의 수는 다르다. 전체 랩과 PPO의 모드 선택은 이 실험에서 검증하지 않았다. [평가](kw_rl_termprj_2026/mission/logs/upper-hurdles-fixed-switch-20261212T054822Z/)


**GPU · 상위 PPO와 D+400 상시 연결.** 사용자 у정에 맞춰 기존 규칙 전환 실험과 독립 재개한다. 64환경 × 16스텝, 전진 상한 1m/s, 기존 상위 허들 보상, 학습 시드 41이며 하위 제어권은 허들 구간 내내 D+400에 있다. 다음 허들 기하 입력은 양발의 물리적 통과로 갱신한다. [실행 폴더](kw_rl_termprj_2026/mission/logs/upper-hurdles-single-lower-20261212T071807Z/)


**GPU · 낮은 허들 상위 PPO 스크래치.** 상위 초기 체크포인트 없이 시드 41, 64환경×16스텝, 기존 상위 허들 보상, 전진 상한 1m/s로 실행했다. 허들 구간의 모든 상위 명령은 같은 D+400 하위에 전달한다. [실행 폴더](kw_rl_termprj_2026/mission/logs/upper-hurdles-scratch-20261212T071931Z/)


**GPU · D+400 단일 하위 상위 PPO 초기 가중치 비교.** 스크래치 실험과 동일한 소스 및 64환경×16스텝, 시드 41, 1m/s 상한을 사용하고 상위 일곱 과제 600회 Actor·Critic·정규화를 초기화에 쓴다. Adam은 새로 시작한다. 동일 7개 보류 자세를 사용한다. [실행 폴더](kw_rl_termprj_2026/mission/logs/upper-hurdles-d400-from600-20261212T084144Z/)


**D+400 단일 하위 정책 명령 진단.** 로컬 CPU MuJoCo에서 상위 600+400 ONNX와 D+400 ONNX를 사용했다. NavigationEnv의 하위 명령 전달 직전에만 고정 명령을 주입하고, 시드 101 및 보류 7자세에서 상위 원래 명령과 비교했다. 허들이 남은 6자세에서 상위 vx는 매 스텝 1.00m/s였으며 통과 0/6, 낙상 6/6이었다. 고정 (0.50, 0, 0)은 통과 5/6, 종점 3/6이었다. 무접촉 통과는 0회였다. 기준에서 허들을 한 개 이상 통과한 동일 5자세의 단일 축 비교 결과는 아래와 같다. 숫자는 허들 한 개 이상 통과 / 종점 도달 / 낙상이다.

- `vx:.35` 0/5 · 0/5 · 5/5
- `vx:.65` 0/5 · 0/5 · 5/5
- `vy:-.05` 3/5 · 3/5 · 2/5
- `vy:+.05` 4/5 · 4/5 · 1/5
- `wz:-.15` 0/5 · 0/5 · 5/5
- `wz:+.15` 1/5 · 0/5 · 5/5

[시드별 결과와 실제 명령](kw_rl_termprj_2026/mission/logs/upper-hurdles-d400-from600-20261212T084144Z/command_diagnostic.json)


**D+400 첫발 윗면 접촉 비교.** 기존 D+400의 Actor·Critic·정규화·Adam에서 이어서 V100S에서 400회 학습한다. 기존 14.3cm 허들, 전진 0.50m/s, 접근 0.85–1.20m, 64환경×24스텝과 같은 크기의 ROBOTIS 교사 배치를 사용한다. 기존 보상에서 최초 첫발 윗면 접촉 감점 0.50만 추가한다. 시드 953의 64자세에서 원본과 +100·+200·+400을 대조한다. 앞면·윗면, 첫발 무접촉 바닥 착지, 전체 무접촉 안정 착지, 낙상과 평지 보행을 기록한다. 개발용 64/64 무접촉 시 별도 256자세로 확인한다. [실행 설정과 결과](kw_rl_termprj_2026/mission/logs/hurdle-first-top-20261212T095730Z/)


**D+400 첫발 윗면 접촉 비교 완료.** 시드 953의 동일 시작 자세 64개에서 원본·+100·+200·+400의 첫발 윗면 접촉은 29·18·13·21, 첫발 앞면은 9·30·23·29, 첫발의 무접촉 바닥 착지는 28·22·35·23, 전체 무접촉 안정 착지는 27·17·26·21, 안정 착지는 62·64·64·64, 낙상은 2·0·0·0이었다. 평지 5초 유지 63·64·64·63, 전진 속도 오차 0.755·0.178·0.187·0.164m/s. 첫발 윗면 접촉은 줄었으나 앞면 접촉이 증가했고 전체 무접촉 개선은 확인되지 않았다. 최종 보류 256자세 평가 조건을 충족하지 않았다. [로컬 체크포인트와 평가](kw_rl_termprj_2026/mission/logs/hurdle-first-top-20261212T095730Z/)


**D+400 평지 교사 30%·허들 PPO 70% 비교를 시작했다.** 원본 D+400의 가중치와 Adam에서 재개하고, 직전 1:1 실험의 환경 파일과 보상을 그대로 사용한다. 24스텝마다 허들 90환경에서 2,160전이와 평지 교사 38환경에서 912전이를 수집한다. 총 3,072전이는 동일하고 모방 손실 가중치도 유지한다. V100S에서 400회 실행하고 +200·+400을 저장한다. 시드 953의 64자세로 평가하고 결과를 자동 복사한다. [실행 설정과 결과](kw_rl_termprj_2026/mission/logs/hurdle-first-top-30-70-20261212T102918Z/)


**D+400 데이터 비율 3:7 평가 완료.** 같은 개발 시드 953의 64개 자세에서 +200·+400의 전체 무접촉 안정 착지는 14·20, 안정 착지는 62·62, 낙상은 2·2, 첫발 앞면 접촉은 34·31, 윗면 접촉은 31·23이었다. 평지 5초 유지 64·63, 전진 속도 오차 0.393·0.261m/s. 1:1 동수 체크포인트와 비교해 전체 무접촉 안정 착지와 낙상이 개선되지 않았다. 착지 후 몸통 흔들림은 이 평가에서 따로 계측하지 않았다. +200·+400 ONNX의 단일 CPU 관측 출력을 체크포인트와 대조했다. [평가와 모델](kw_rl_termprj_2026/mission/logs/hurdle-first-top-30-70-20261212T102918Z/)


**D+400 1:1 +200 이후 첫발 후방 착지 보상 실험.** 이전 model_1299.pt의 가중치와 Adam을 재개해 V100S에서 400회 추가한다. 첫발과 정강이가 허들에 닿지 않았고, 첫 지면 착지에서 발 전체가 뒷면보다 3cm 이상 뒤에 있으면 +2를 한 번 준다. 기존 몸통 자세 보상, 허들 접촉 항목, 전진 0.50m/s, 허들 64환경과 평지 교사 64환경의 24스텝 배치를 유지한다. 새 +200·+400을 시드 953의 64자세에서 시작 체크포인트와 비교한다. 자세는 양발 통과 후 롤 및 에피소드 최대 중앙 이탈로 평가만 한다. [실행 설정과 평가](kw_rl_termprj_2026/mission/logs/hurdle-safe-first-landing-20261212T111813Z/)


**첫발 후방 착지 가점 평가 완료.** 동일 64자세에서 초기·+200·+400의 전체 무접촉 안정 착지는 25·25·19회, 첫발 안전 착지는 35·31·28회, 첫발 앞면 및 윗면 접촉은 각각 23·2·23회와 11·29·27회였다. 안정 착지는 64·64·64회, 낙상·수치 종료·시간 초과는 각각 0회였다. 양발 통과 후 평균 최대 절대 롤은 6.09·4.60·4.67°, 평균 최대 중앙 이탈은 0.375·0.396·0.339m였다. 평지 5초 유지는 64·64·60회였다. 첫발 안전 착지 또는 전체 무접촉의 개선을 확인하지 못했으며, +200·+400 ONNX는 체크포인트의 단일 CPU 관측 출력과 일치했다. [평가와 로컬 모델](kw_rl_termprj_2026/mission/logs/hurdle-safe-first-landing-20261212T111813Z/)


**D+400과 동일 시작점의 무접촉 착지 실험.** model_699.pt 가중치와 Adam에서 시드 41로 재개해 V100S에서 400회 학습한다. 기존 14.3cm 허들, (0.50, 0, 0) 명령, 0.85–1.20m 스폰, 64환경×24스텝 허들 PPO 및 같은 크기의 평지 교사 배치를 유지한다. 첫발 앞면·윗면 감점은 각각 0.50·0.25, 뒤쪽 무접촉 첫 착지 +2, 최종 안정 착지는 무접촉 +6과 접촉 후 회복 +1을 배타적으로 지급한다. 기존 두 번째 발 및 전진 보상은 유지한다. 기존 D+200·D+400과 새 +200·+400을 시드 953의 동일 64개 자세로 재평가한다. [실행 설정과 결과](kw_rl_termprj_2026/mission/logs/hurdle-clean-landing-vs-recovery-20261212T120004Z/)


**무접촉 +6 / 접촉 후 회복 +1 비교 평가 완료.** 같은 64개 자세를 비교했다. 기존 D+200·D+400, 새 +200·+400 순서로 전체 무접촉 안정 착지는 3·27·19·28회, 안정 착지는 64·63·61·63회, 낙상은 0·1·3·1회였다. 추가 200·400 ONNX를 체크포인트와 대조했다. [평가와 모델](kw_rl_termprj_2026/mission/logs/hurdle-clean-landing-vs-recovery-20261212T120004Z/)


**원본 D+400에서 허들 PPO만 추가 학습.** model_1099.pt의 가중치와 Adam을 재개한다. 최근 보상 전체를 유지하고 허들 64환경×24스텝의 전이 1,536개를 업데이트마다 사용한다. 평지 교사 전이와 모방 업데이트는 0이다. V100S에서 +200·+400을 저장해 자동 복사한다. 시드 953의 같은 64개 자세에서 원본 D+400과 이전 1:1 D+600·D+800을 비교하며, 평지 보행은 별도 평가한다. 이번 실행은 보상과 데이터 배분이 모두 달라 각각의 기여는 분리할 수 없다. [실행 설정과 결과](kw_rl_termprj_2026/mission/logs/hurdle-d400-ppo-only-20261212T122531Z/)


**원본 D+400 허들 PPO 단독 추가 평가 완료.** 시드 953의 동일 64개 자세에서 원본·+200·+400의 무접촉 안정 착지는 27·17·5회, 안정 착지는 63·64·64회, 첫발 앞면 접촉은 9·30·44회였다. 양발 통과 후 평균 최대 절대 롤은 7.33·8.66·10.99°, 평지 5초 유지는 63·57·48회였다. 기존 1:1 연장 체크포인트의 이 재평가에서는 무접촉 12·1회, 평지 유지 64·64회였다. 보상과 배치가 모두 달라 두 요소의 개별 효과는 분리할 수 없다. +200·+400 ONNX를 체크포인트 CPU 출력과 대조했다. [평가와 모델](kw_rl_termprj_2026/mission/logs/hurdle-d400-ppo-only-20261212T122531Z/)


**첫 허들 코너 진입 및 접근 속도 추종 비교.** D+400 가중치와 Adam, 시드 41, 64환경×24스텝에서 각 400회를 순차 실행한다. 32개 환경은 공식 첫 허들 앞 0.85–1.20m, 32개는 축구 뒤 코너를 이미 돌고 남향인 통로에서 시작한다. 단일 하위 Actor가 고정 (0.50, 0, 0)으로 접근·통과·착지 후 1초 보행을 수행하고 보상은 착지 때 1회만 지급한다. 대조군은 진행 거리 보상을 사용하고 개선군은 접근과 착지 후에 속도 추종으로 부드럽게 대체한다. 허들 통과 보상은 공통이며 별도 평지 교사는 사용하지 않는다. 로컬 CPU에서 86차원 관측과 보상, 첫 허들 좌표, 코너 스폰 격자 충돌 검사 27/27을 확인했다. +200·+400을 저장하고 시드 953의 근접·코너 64자세씩 비교한다. 학습과 평가 완료 후 자동 복사한다. [실행 설정과 결과](kw_rl_termprj_2026/mission/logs/hurdle-corridor-entry-20261212T132015Z/)


**첫 허들 코너 진입 및 속도 추종 평가 완료.** 시드 953의 기존 근접 자세와 코너 직후 자세 각 64개로 비교했다. 원본 D+400, 전진 거리 +200/+400, 속도 추종 +200/+400 순으로 코너 시작의 허들 무접촉 후 1초 보행은 3·3·47·9·3회, 근접 시작에서는 26·27·1·14·28회였다. 코너 시작의 벽 접촉 에피소드는 64·62·58·64·64회였다. 속도 추종 +400은 코너 접근 속도 오차를 전진 거리 +400의 0.717에서 0.617m/s로 낮췄으나 코너 무접촉 통과는 늘지 않았다. 근접과 코너 양쪽에서 동시에 높은 무접촉 성능을 낸 후보는 없었다. 두 학습의 모델 및 평가가 로컬에 복사됐고 SHA-256을 검증했다. [평가와 모델](kw_rl_termprj_2026/mission/logs/hurdle-corridor-entry-20261212T132015Z/)

### 2026-12-12 · D+400 실제 보행 진입 평가 1단계

[스크립트와 결과](kw_rl_termprj_2026/mission/logs/hurdle-entry-scan-20261212/)에서 V100S로 `bash launch.sh` 실행 후 로컬 mission에서 `../.venv/bin/python logs/hurdle-entry-scan-20261212/report.py`로 집계. 원본 D+400 SHA256 87f04b19… 대조 후 기존 배치 변환본 사용. 상위 정책 및 학습 없이 첫 낮은 허들 앞 1.85~2.2m에서 ROBOTIS stairs로 접근. 320개 출발 조건마다 기본 보행 유지와 앞면 0.4/0.625/0.85/1.075/1.3m 전환을 평가했다. 진입 전 명령은 0.35/0.5/0.65/0.8 중 하나, 전환 후 (0.50,0,0), 상위 환경의 안정 통과 판정 뒤 같은 명령으로 ROBOTIS 1초. 중간 리셋·조향 없음. 보행 대조도 통과 뒤 0.5 사용. 시드 1453~1457, 384환경 5회. 각 쌍 출발값 일치, 1920/1920 기록, qpos 비유한 0.
- 각 320회 중 안정 통과 257/310/305/304/295/297, 발 무접촉 0/16/22/39/45/42, 발·벽 무접촉 및 복귀 후 1초 생존 0/5/10/10/11/7. 생존에는 별도 전진량 기준 없음. 1,600회 D+400 중 진입 전 벽 접촉 133회. 나머지 1,467회 중 발 무접촉 153회, 그중 벽 접촉 110회(통과 후 접촉 83회, 최초 시점은 구분 불가). 양발 지지 255회, 왼발 626회, 오른발 586회. entries.csv의 support 값 0/1/2/3은 무지지/왼발/오른발/양발. 무접촉은 발 센서 기준.

**2026-12-12 23:24 KST · 허들 상위 진입/복귀 PPO 시작.** [실행 스크립트](kw_rl_termprj_2026/mission/logs/upper-hurdle-prep-20261212T1422Z/run.sh)와 같은 폴더의 소스 및 해시를 사용했다. 고정 전환 20261212T054822Z의 model_399.pt에서 Actor/Critic/정규화를 가져와 새 Adam으로 시작. V100S, 시드 41, 60환경×16스텝×400회. 상위 전진 명령 상한 1m/s. 신규 전진분에 진입 중심·방향과 실제 남향 속도(0.35~0.5m/s) 점수를 곱하고 전환 순간 자세 및 속도에 각각 최대 +0.4를 한 번 준다. 양발 안정 통과 후 1초 이내 보행 중 새 전진분×정렬 점수×1.5를 준다. 해당 스텝 벽 접촉 시 신규 가점은 없다. 가중치 3개 해시 일치, 첫 10회 약 27초. [비교 평가](kw_rl_termprj_2026/mission/logs/upper-hurdle-prep-20261212T1422Z/compare.py)는 학습 후 실행 예정. 비교 대상 전체에 같은 확장 종료 조건 적용. 기존 7자세 성적과 직접 비교하지 않는다.

**2026-12-12 23:53 KST · 허들 2단계 평가 완료.** 학습은 23:43:15에 400회 종료했다. 초기 평가에서 자세 float64와 시뮬레이터 float32 불일치가 발생해 pool.poses.new_tensor로 수정하고 저장한 ONNX 4개로만 [재평가](kw_rl_termprj_2026/mission/logs/upper-hurdle-prep-20261212T1422Z/reevaluate.sh)했다. 각 정책의 동일한 개발 자세 100개 및 수치 오류 0건 확인. 시작 전/+100/+200/+400 순으로 결승 도달 51/89/87/96, 낙상 9/11/13/4, 시간 초과 40/0/0/0, 벽 접촉 에피소드 88/61/61/66, 발 무접촉 안정 통과 7/15/10/8건. 마지막 허들 이후 출발 20개를 제외하면 네 정책 모두 발과 벽 무접촉 완주 0/80. 세 허들이 남은 코너 출발 20개에서 각각 결승 도달 11/16/11/19, 벽 접촉 에피소드 20/20/18/20, 벽 접촉 시작 125/105/73/96. +400의 전체 136회 전환 시점 평균 실제 남향 속도 1.052m/s, 중앙 오차 평균 8.31cm, 방향 오차 평균 6.55°. 진입 측정 세 기준 동시 만족 0/136. 공식 랩이 아닌 결승선까지의 부분 주행이다.

### 2026-12-13 · 상위 준비 +400 진입과 전환 진단

[진단 폴더](kw_rl_termprj_2026/mission/logs/upper-hurdle-prep-20261212T1422Z/diagnostic/)에서 원본 배치로 bash probe.sh, 별도 40환경에서 bash paired.sh 실행. 각각 analyze.py, paired_summary.py로 분석. 가중치와 보상은 변경하지 않았다. 첫 재주행은 기존 코너 20자세의 설정을 유지했으나 최초 평가와 19/20→20/20, 벽 접촉 시작 96→94, 전환 44→45로 달랐다. 20회 모두 첫 허들 전환 직전 0.30초 전진 명령 1.00m/s, 전환 순간 남향 실제 평균 0.969m/s. 세 허들 전환 20/11/14회. 15개 누락 중 9개는 전환 가능 거리 구간 내내 이전 허들이 목표였고 그중 8개는 D+400이 계속 실행됐다. 다른 6개는 중앙 오차 22cm 초과. 첫 벽 접촉은 D+400 11, 복귀 9, 기타 보행 0회. 모든 접촉 시작은 각각 35/57/2회.
별도 대조는 코너 20자세씩 동일 시작, 접근 거리 0.30~1.85m 내 기본 보행에만 전진 명령 상한 0.50을 적용했다. 원본/제한 순으로 첫 진입 실속 평균 0.969/0.479m/s, 전체 진입 평균 1.206/0.747m/s, 결승 17/12회, 낙상 3/8회, 발 무접촉 안정 통과 3/4건. 원본 대조도 최초 평가와 다르므로 두 대조군끼리만 비교. 두 실험 모두 수치 오류 0건. trace.npz와 paired.npz 해시 확인.

**2026-12-13 · 착지 기반 전환 비교.** [실험 폴더](kw_rl_termprj_2026/mission/logs/upper-hurdle-prep-20261212T1422Z/landing-check/)에서 GPU bash compare.sh 후 로컬 analyze.py 실행. 상위 준비 +400, ROBOTIS stairs, 하위 원본 D+400, 진입 기준 30~85cm·중앙 ±22cm·방향 ±20°·남향 0.12m/s 이상, 기존 보상식 유지. 고정 100자세와 그중 코너 20자세를 두 번 더 배치해 총 280회 비교. 짝수 행은 보상 인덱스를 사용하고 홀수 행은 독립 착지 판정을 사용했다. 100자세 기준 기존→신규 결승 도달 87→91, 낙상 13→9, 벽 접촉 시작 315→228, 전환 139→159, 이전 허들 유지로 인한 누락 18→0, 발 무접촉 안정 통과 8→9. 허들이 남은 출발에서 발과 벽 무접촉 완주 모두 0/80. 수치 오류 0.
코너 출발 20자세×3회(100자세 중 20개와 중복)에서는 결승 48→52/60, 낙상 12→8, 벽 접촉 시작 322→240, 벽 접촉 시도 60→56, 전환 137→157/180, 이전 목표로 인한 누락 15→0, 중앙 이탈 21→13, 기타 6→9, 접근 전 종료 1→1. 발 무접촉 안정 통과는 12→4건. 무접촉 완주 양쪽 0/60. 최초 20자세만 보면 결승 16→16. 반복은 독립적인 새 자세가 아니다.

### 2026-12-13 · 상위 +400과 D+400 연속 운용

상위와 두 하위 ONNX 모두 고정. 각 디렉터리에서 compare.sh를 GPU로 실행했다. 전환 시 D+400에 전진 명령 0.50m/s와 횡이동 0을 주고 허들 1~3의 관측 대상만 순서대로 바꾼다. 각 허들에서 착지 판정은 LandingTracker를 재사용한다. 마지막 착지 뒤 보행으로 복귀한다. 종전의 허들별 4초 제한은 연속 모드에 적용하지 않는다. 주행 종료 및 낙상·수치 오류 처리는 유지한다.

- 기존 스폰 풀 중 코너 32개에서 [연속 운용 12조건](kw_rl_termprj_2026/mission/logs/upper-hurdle-prep-20261212T1422Z/continuous/summary.csv), [보정 16조건](kw_rl_termprj_2026/mission/logs/upper-hurdle-prep-20261212T1422Z/corridor-correction/summary.csv), [전환 거리 12조건](kw_rl_termprj_2026/mission/logs/upper-hurdle-prep-20261212T1422Z/continuous-timing/summary.csv) 탐색. 첫 두 탐색에 MuJoCo CCD 반복 횟수 경고가 있어 결과를 최종 수치로 사용하지 않았다. 공식 환경을 변경하지 않았다.
- [85cm 비교](kw_rl_termprj_2026/mission/logs/upper-hurdle-prep-20261212T1422Z/continuous-final/summary.csv)는 코너 20자세 3회. 기존 허들별·연속 직진·연속 회전 보정의 결승 도달 50/51/42, 벽 무접촉 결승 1/1/16, 낙상 10/9/18, 벽 접촉 시작 253/376/142.
- [50cm 비교](kw_rl_termprj_2026/mission/logs/upper-hurdle-prep-20261212T1422Z/continuous-50cm/summary.csv)는 위 60회에 별도 시드 81036의 새 코너 40자세를 추가, 각 조건 100회. 기존 허들별 85cm·연속 직진 50cm·연속 회전 보정 50cm 순으로 결승 82/81/77, 벽 무접촉 결승 3/1/29, 낙상 17/19/23, 시간 초과 1/0/0, 벽 접촉 에피소드 96/99/67, 접촉 시작 412/637/248, 허들 통로 평균 절대 롤 2.63/3.63/3.83도, 중앙 절대 오차 13.87/15.89/10.42cm. 보정은 D+400을 쓰는 동안 약한 회전과 세 번째 착지 후 ROBOTIS 조향을 모두 포함한다. 두 연속 조건 모두 진입 100회씩, 중간 모드 복귀 0회. 신규 40개에서 벽 무접촉 결승 2/0/11, 일반 결승 36/35/30. 세 조건 모두 발과 벽을 전부 피한 완주 0회. 원격 집계와 소스 해시 확인. 50cm CPU 0번 재생에서 전환 1회, 세 허들 관측, 결승 도달, 벽 접촉 시작 13회.

**2026-12-13 연속 제어 기울기 보정 후속 검증.** [32자세 탐색](kw_rl_termprj_2026/mission/logs/upper-hurdle-prep-20261212T1422Z/continuous-lean/summary.csv) 후 [최종 대조](kw_rl_termprj_2026/mission/logs/upper-hurdle-prep-20261212T1422Z/continuous-balanced/summary.csv)를 실행했다. GPU에서 bash compare.sh, 로컬에서 check_playback.py로 확인. 코너 20개×3회와 시드 81037 추가 40자세에 네 조건을 같이 적용했다. 구간 주행이며 공식 전체 랩이 아니다. 허들별 85cm, 연속 50cm 직진, 연속 50cm 경로 보정, 여기에 기울기 감쇠 추가 순으로 결승 88/85/77/80, 낙상 12/15/23/20, 벽 접촉 시작 406/735/244/397, 벽 접촉 에피소드 90/98/68/83, 벽 무접촉 결승 7/1/28/13, 평균 절대 롤 2.64/3.53/3.75/3.52도, 중앙 절대 오차 13.94/17.00/10.50/12.15cm. 새 40자세에서 벽 무접촉 결승 4/0/10/5, 결승 36/33/31/31. 수치 오류 0. 연속 세 조건 각 100회 모두 진입 1회이며 허들 사이 보행 복귀 없음. 각 조건에서 발과 벽 모두 무접촉 완주 0회. 각 0번 CPU 시뮬레이션은 기울기 감쇠 비활성/활성에서 모두 완주했으나 벽 접촉 시작 13/15회. GPU와 CPU 궤적은 달라질 수 있다.

### 2026-12-13 KST · hurdle-chain-20261212T1543Z

V100S, mission/logs/hurdle-chain-20261212T1543Z/run.sh, 원본 logs/hurdle-stage2-abcd-20261210T141254Z/D/training/model_1099.pt, 고정 logs/upper-hurdle-prep-20261212T1422Z/upper_400.onnx. 입력 네 파일 SHA-256 일치. 실측 GPU 원본 롤아웃에서 전환 128개, 첫·둘째 착지 126·120개를 수집. MuJoCo integration state, 이전 행동과 보행 위상, 하위 관측을 복원하고 정적 시작 포함 51/39/19/19행 고정, 128×24×400=1,228,800개 온라인 전이 목표. 평지 교사 없음. 초기 학습률 1e-5. 00:48 KST 14회 진행 확인, 해당 로그의 수치 오류 0. 평가 예약은 기존 개발 자세 20개×3회와 추가 40개를 같은 순서로 사용한다. 독립 100자세가 아니다. 원본과 +100/+200/+400 각각에 대해 eval_*.json 저장. 학습 종료 및 성능 판정 대기.

### 2026-12-13 KST · hurdle-chain-20261212T1543Z 결과

00:59:44 학습 종료, 01:01:51 평가 완료. 원본 D+400, +100, +200, +400 순서. 동일한 60개 고유 자세(20개×3회 및 40개×1회)에서 코너 이후 결승까지 각 100회, 전부 허들 모드 진입 한 번. 결승 87/85/90/94, 낙상 13/14/10/6, 시간 초과 0/1/0/0. 벽 접촉 시작 합계 652/532/267/343, 그중 허들 모드 510/377/165/248. 벽 무접촉 결승 0/10/29/24. 허들 모드 평균 절대 중앙 오차(cm) 18.70/15.24/10.94/11.73, 절대 롤(도) 3.96/4.18/3.37/2.41. 추가 40자세 결승 34/34/36/39. 첫 허들 발 접촉 100/100/97/92. 세 허들 발 무접촉 결승 모두 0. +400의 착지 100→100→97, 낙상 6회 중 3회는 마지막 착지 뒤 발생했다. 400회 학습 로그 및 평가 수치 오류 0. eval_*.json 원시 기록과 네 모델 시작 자세 일치, SHA-256 12개 재검증 완료.

### 2026-12-13 KST · hurdle-gate-20261212T1607Z

OVH V100S에서 stage2.sh 완료. 보행/+200/+400 각 100회(100개 고유 자세 공통), 결승 66/87/82, 낙상 34/13/18, 벽 접촉 시작 338/316/254, 벽 무접촉 결승 20/22/13, 마지막 착지 67/90/92, 발 무접촉 결승 0/0/0. 모드 진입 횟수는 보행 0회, 나머지 매회 1회. 수치 오류·시간 초과 0. fixed_*.json 3개 SHA-256 확인. stage3.sh 01:11 KST 시작. 첫 GPU 롤아웃 82.92초, 256개 중 결승 227·낙상 28·시간 초과 1. 전환 256회, 선택 전이 2308개, PPO 갱신 후 평균 절대 logit 변화 0.2692. 학습 중 표본이며 최종 평가 대기.

### 2026-12-13 KST · hurdle-gate-20261212T1607Z 완료

01:25:32 학습 16회 완료, 01:29:25 비교 완료. 12개 평가 파일의 100개 고유 출발 자세 일치, artifacts.sha256 재검증 통과. 코너부터 결승까지 +400 하위 모델에서 고정 전환/초기 분기/4/8/16회 결승 도달 84/90/85/81/94. 고정 대비 16회는 낙상 16→6, 벽 접촉 시작 255→256, 벽 무접촉 결승 18→22, 세 허들 발 무접촉 결승 0→6, 벽과 발 모두 무접촉 결승 0→5. 세 번째 착지 89→98, 진입 거리 평균 49.1→58.1cm. +200 하위 모델에서는 고정 86→16회 80으로 저하. 평가 수치 오류 0. 전환 이후 유지와 복귀는 고정이다.

### 2026-12-13 · PART 1 디딤 위치 1~2단계 결과

logs/footfall-1000-20261212T1652Z/run.sh. V100S에서 새 시작 자세 1,000개, 379,267프레임, 50Hz, 모델 고정. 결승 887, 낙상 112, 시간 초과 1, 평가 수치 오류 0. 322번 리셋 1건은 해당 행 완주 후 발생. 세 허들 발 무접촉 결승 44, 벽도 무접촉 23. 첫째/둘째/셋째 무접촉 착지 239/242/426, 접촉 착지 761/741/502, 해당 구간 낙상 0/17/55. 셋째 착지 이후 40회 낙상. 원본 NPZ·JSON 해시 3개 통과.

### 2026-12-13 KST · PART 1 3~5단계 결과

V100S 02시 07분~02시 29분 학습, 02시 35분 평가 완료. 원본 model_1499.pt에서 A/B/C/D 각 128환경×24스텝×400회. 총 4,915,200전이, +200/+400 PT 및 ONNX 각 8개. gate_16에서 원본 결승 353/400, 세 허들 발 무접촉 결승 11/400, 벽도 무접촉 7/400, 낙상 47회, 벽 접촉 시작 914건. 9개 모델 3,600건 수치 오류 0건. 개발 200건에서 적격 후보 없음.

[결과와 재현 자료](kw_rl_termprj_2026/mission/logs/footfall-abcd-20261212T1703Z/REPORT.md)

### 2026-12-13 KST · PART 2 4단계 득점 후 연결 검증

V100S, 시드 2026121304, 320쌍. 정렬 310/320, 득점 209/310. 실제 득점 후 재배치 없이 통로 120, 전환 120, 착지 120·119·106, 결승 102/209. 낙상 18회, 제한 40초 초과 89회. 같은 물리 조건 코너 출발 결승 178/209. 코너 출발 전체는 279/320. 가중치 7개 해시 일치. 공식 출발 평가는 포함하지 않았다.

[연결 실험 상세와 경로 그림](kw_rl_termprj_2026/mission/logs/part2-connect-20261212T1742Z/REPORT.md)

### 2026-12-13 · PART 2 5-1 및 5-2 결과

5-1 추가 400회 160만 전이. 보류 59건 통로 진입 36→59·59, 결승 29→53·52, 별도 코너 결승 88→84·79/100. 5-2는 240×8×100으로 학생별 192,000전이. 일반·교사 보조 PPO 순서로 정렬 1·11/40, 연속 득점 0·0/40, 정렬 완료 시작 득점 1·0/40, 득점 후 결승 27·25/35.

[통합 실험 결과와 검증 자료](kw_rl_termprj_2026/mission/logs/integration-52-20261212T1816Z/REPORT.md)

### 2026-12-13 · 5-2 밀기 실패 진단

V100S에서 평가 시드 98252, 40개 정렬 완료 출발. 교사 보조 50·100회 발 접촉 32·6회, 득점 모두 0회. 교사 29골, 첫 1초만 교사 26골. 별도 실행에서 첫 1초 전진만 교사 9골, 횡이동·회전만 교사 0골, 고정 직진 5골, 고정 전진에 학생 횡이동·회전 17골. 실행 간 최초 관측의 완전 동일성은 보장되지 않는다. 별도 신호 검사는 스폰 2252, 행동 5452로 각 8배치씩 진행했다.

[5-2 진단 및 다음 실험 제안](kw_rl_termprj_2026/mission/logs/diagnosis-52-20261213/REPORT.md)

### 2026-12-13 KST 12시 59분 38초 · 5-2 A/B 400회 시작

OVH V100S에서 주행 800회 기반 두 상위 정책을 함께 학습 중이다. 첫 두 업데이트에 각각 12.99초와 13.01초 소요. 모델별 5,760전이, 밀기 시작 10스텝 표본이 각각 1회차 600개, 2회차 0개로 배치 경계를 넘어 유지됐다. 1회차 두 모델의 교사 가중치는 모두 1이며 첫 명령 일치 검사 통과. 물리 궤적은 첫 배치 내에서도 약간 달라졌으므로 단일 시드의 작은 차이는 주의해서 해석한다. 100회 평가 결과는 아직 없다. [설정과 실행 파일](kw_rl_termprj_2026/mission/logs/integration-52-ab400-20261213T0357Z/PROTOCOL.md)

### 2026-12-13 · 400회 A/B 학습 완료

A_decay와 B_push10 각각 2,304,000전이로 학습을 마쳤다. 100회 개발 평가에서 A/B 순으로 정렬 31·28/40, 정렬부터 연속 득점 7·5/40, 밀기 단독 16·9/40이다. 이후 회차는 자료형 비교 오류를 수정한 뒤 같은 시작 상태 파일로 평가를 재개했다. 재학습은 없었다. [모델 및 실행 기록](kw_rl_termprj_2026/mission/logs/integration-52-ab400-20261213T0357Z/)

### 2026-12-13 · 5-2 A/B 개발 평가 집계

| 정책 | 정렬 /40 | 정렬부터 연속 득점 /40 | 별도 밀기 득점 /40 | 득점 직후부터 결승 /35 | 주행 다섯 목표 합계 /60 |
|---|---:|---:|---:|---:|---:|
| A 100 |31|7|16|31|29|
| A 200 |34|17|21|33|32|
| A 300 |29|18|15|29|27|
| A 400 |28|12|25|26|23|
| B 100 |28|5|9|30|35|
| B 200 |29|10|20|29|31|
| B 300 |32|11|14|32|31|
| B 400 |36|13|15|32|30|

첫 1초 보조 계수를 유지한 B의 일관된 득점 우위는 확인되지 않았다. 단일 학습 시드에서 개별 개발 과제를 평가했다. 각 열의 출발 조건이 다르며 공식 완주율은 측정하지 않았다. [평가 원본](kw_rl_termprj_2026/mission/logs/integration-52-ab400-20261213T0357Z/training/)


### 2026-12-13 · A200 공식 출발 64회 및 5-3 파인튜닝

A_decay_200.pt, seed 2026121353, 기본 CourseCfg, 공식 Referee, 출발 위치 축별 ±0.05m, yaw ±0.10rad, 정체 40초, 랩 600초. 64회 중 공식 완주 24회, 낙상 5회, 정체 35회였다. 게이트 진입 27회, 세 번째 착지 감지 26회, CP4 25회다. 무접촉 완주는 0건이다. 공식 CSV와 궤적 합계 대조를 마쳤다. 첫 평가 실패 폴더 a200-lap-20261213T0613Z는 집계에서 제외했다.

mission에서 실행한 GPU 스크립트와 로컬 재분석 절차를 아래에 남겼다. lap.sh 및 run53.sh는 새 출력 경로에서만 실행한다. 원본은 덮어쓰지 않는다.

```bash
d=logs/a200-lap-20261213T0620Z
bash "$d/lap.sh"
bash "$d/run53.sh"
python "$d/analyze_integrated_lap.py" "$d/lap"
python "$d/plot_ball.py" "$d"
python "$d/report.py" "$d"
PYTHONPATH=src:scripts python -m pytest tests/{test_stage53,test_integration_ppo,test_soccer_rewards,test_hurdle_gate,test_hurdle_switch,test_section_rewards}.py -q
```

로컬 테스트 33개 통과. GPU에서 준비한 밀기 시작 100건, 득점 직후 상태 90건, 목표 주변 충돌 검사 80건과 16,000전이 GAE 계산을 검증했다. 연결 과제 종료 보상과 CP3 가점의 중복 1점을 제거해 합계 8점으로 맞췄다. 5-3 seed 53041, 첫 PPO 업데이트 손실 합계 0.758, 29.07초였다. 서버에 CCD 반복 수 경고가 관측됐다. 고정 물리 설정은 변경하지 않았다. 아직 학습 완료 및 성능 향상은 확인하지 않았다.

[평가 보고서 및 원시 자료](kw_rl_termprj_2026/mission/logs/a200-lap-20261213T0620Z/REPORT.md)


### 2026-12-14 · 정렬 교체 진단과 단일 상위 정책 200회 학습

공식 출발 600초 제한에서 +300은 29/64, +400은 33/64 완주했다. 90초 기준 +400은 30/64, 정렬 교체는 39/64였다. 집계 시 정렬 전 탈락 자료의 빈 값을 처리하도록 수정했다. 새 실험은 mission의 logs/a200-lap-20261213T0620Z/phase-refine-200-20261214T0639/run.sh를 bash로 실행했다. 네 체크포인트의 90초 평가 결과는 대기 중이다.

[결과 및 실험 근거](kw_rl_termprj_2026/mission/logs/a200-lap-20261213T0620Z/compare53-20261214T0542/REPORT.md)


### 2026-12-14 · 200회 학습 완료 및 평가 재실행

recover_eval.sh에서 학습 체크포인트를 그대로 사용해 90초 공식 출발 평가를 모델당 64회씩 병렬 재실행했다. seed 2026121353 및 기존 초기 물리 상태 일치 검증을 포함했다. sync_eval.sh에서 점수와 결과 해시를 받도록 예약했다.

[학습 완료 기록](kw_rl_termprj_2026/mission/logs/a200-lap-20261213T0620Z/phase-refine-200-20261214T0639/TRAINED)


### 2026-12-14 · 교사 보조 PPO의 90초 개발 평가 완료

학습 종료 시각은 UTC 12월 13일 23시 30분 15초, 한국시간 12월 14일 08시 30분 15초로 확인했다. 13시 47분 25초 256회 평가 완료. SHA-256 검증과 초기 상태 및 공식 채점 대조를 통과했다. +450부터 +600까지 64회 중 완주 34·40·42·41회였다. +550에서 계단 낙상 6회, 미득점 10회, 득점 뒤 실패 6회가 남았다. 독립 시드 재검증은 다음 과제다.

[결과표](kw_rl_termprj_2026/mission/logs/a200-lap-20261213T0620Z/phase-refine-200-20261214T0639/REPORT.md)

### +550 계단 낙상 원인 점검

동결한 +550의 기존 6건 모두 계단 기준 골반 높이가 45cm 미만이었다. 3개 시드로 추가 평가한 192건 중 상단 통과 174건과 오르막·상단 낙상 14건 모두 앞면 접촉이 있었다. 같은 초기 상태에서도 원래 궤적은 재현되지 않았다. 다음 실험은 6단 진입 전 골반과 발의 상대 위치 및 균형을 확인한다. 학습 변경 없음. [명령과 비교표](kw_rl_termprj_2026/mission/logs/a200-lap-20261213T0620Z/phase-refine-200-20261214T0639/stair-check-ZkUihY/REPORT.md)


### +550 계단·허들 2×2 실험

같은 128개 통로 자세에서 재검사한 고정 명령 115회와 회전만 ±0.015rad/s 허용 122회가 결승에 도달했다. 이 결과로 회전 범위를 선정하고 +550에서 A 기존, B 계단 보상, C 허들 회전, D 두 가지를 병렬 실행했다. 하위 ONNX와 gate_16을 고정하고 추가 400회씩 실행해 100회 단위로 기록한다. 로컬 회전축 손실 마스크와 명령 매핑 검사를 통과했다. tmux k1_factor550과 로컬 k1-factor550-fetch 서비스에서 학습과 평가 결과를 확인한다. [실험 설정 및 검증 기록](kw_rl_termprj_2026/mission/logs/a200-lap-20261213T0620Z/phase-refine-200-20261214T0639/factorial-550-s1/REPORT.md)
