# Drone Obstacle Avoidance with PPO Reinforcement Learning

![Python](https://img.shields.io/badge/Python-3.11-blue)
![SB3](https://img.shields.io/badge/StableBaselines3-2.9.0-green)
![PyBullet](https://img.shields.io/badge/gym--pybullet--drones-2.1.0-orange)

강화학습(PPO)을 이용한 드론 장애물 회피 자율 비행 시스템.
gym-pybullet-drones 기반 PyBullet 시뮬레이션 환경에서 학습.

## 드론 비행 궤적 (3D Trajectory)
![Trajectory](images/trajectories.png)

> 파란 점: 시작점, 초록 별: 목표점, 빨간 원기둥: 장애물 3개

---

## 결과 (재학습 — 샌드박스 CPU)

> 원본 저장소의 결과 이미지를 그대로 쓰지 않고, 이 환경에서 PPO를 **직접 재학습**한 결과입니다.
> CPU 전용 + 호출당 시간제약으로 학습을 단축(약 63만 스텝, 50k 청크 이어붙이기)했기 때문에
> 원본(60만 스텝·약 52분·임계값 자동종료)과 수치는 다릅니다.

| 지표 | 값 |
|------|-----|
| 총 학습 스텝 | 630,784 |
| 평가 평균 보상 | 약 -27 (8 에피소드, 결정론적) |
| 성공률(목표 0.5m 이내) | 0% |
| 수렴 양상 | 충돌·이탈을 피해 출발점 부근에서 정지(hover)하는 지역 최적해로 수렴 |

학습 곡선과 궤적은 아래 이미지가 모두 이번 재학습에서 생성된 것입니다.

## 학습 보상 곡선 (eval mean reward)
![Reward](images/reward_curve.png)

---

## 환경 구성

- 시뮬레이터: gym-pybullet-drones v2.1.0 (PyBullet)
- 드론 모델: Crazyflie 2X (CF2X)
- 시작점 → 목표점: [0, 0, 0.5m] → [3, 0, 1.0m]
- 장애물: 원기둥 3개 (x=1.0m, 2.0m, 2.5m)
- 관측 공간: 18차원 (운동학 12 + 목표 방향 3 + 장애물 거리 3)
- 행동 공간: 4차원 속도 제어 (vx, vy, vz, yaw_rate)

## 보상 함수

| 항목 | 값 |
|------|-----|
| 진행 보상 | (이전 거리 - 현재 거리) × 10 |
| 도착 보너스 | +200 (목표 반경 0.5m 이내) |
| 충돌 패널티 | -50 |
| 경계 이탈 | -20 |
| 시간 패널티 | -0.05 / 스텝 |

---

## 설치

```bash
pip install stable-baselines3 gymnasium
pip install gym-pybullet-drones
```

## 실행

### 학습
```bash
python train.py
```

### 평가
```bash
python evaluate.py
```

---

## 파일 구조

```
UAV_CODE/
├── obstacle_avoidance_env.py   # 커스텀 강화학습 환경
├── train.py                    # PPO 학습 스크립트
├── evaluate.py                 # 평가 및 시각화
├── setup_and_run.sh            # 환경 설정 스크립트
└── logs/ObstacleAvoidance_0620_2117/
    ├── best_model.zip          # 학습된 모델
    └── vec_normalize.pkl       # 정규화 파라미터
```
