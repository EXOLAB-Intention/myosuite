# OpenSim 데이터를 활용한 MyoSuite 강화학습 가이드

## 📋 개요

본 문서는 OpenSim에서 생성된 보행 데이터(.mot, .h5, .npz)를 MyoSuite 프레임워크에서 활용하여 
**근육 활성화(muscle activation) 정책을 강화학습으로 학습**하는 방법을 설명합니다.

### 목표
- OpenSim 데이터 → MyoSuite Reference Motion으로 변환
- Lower limb 근육 모델로 보행 궤적 추적
- PPO 강화학습으로 muscle activation 정책 학습

---

## 🗂️ 보유 데이터 현황

### 1. 데이터 위치
```
C:\workspace_home\myosuite-1\opensim data\LD_gdp\
├── S004/
│   ├── level_08mps/
│   │   ├── trial_01.npz    ← 궤적 데이터
│   │   ├── trial_02.npz
│   │   └── ...
│   └── level_10mps/
│       └── ...
└── [다른 피험자들]/
```

### 2. 데이터 형식

#### A. .mot 파일 (OpenSim Motion File) ✅
- **형식**: Tab-separated text file
- **내용**: 시간별 관절 각도 (degree)
- **MyoSuite 호환**: 직접 변환 가능

```python
# .mot 파일 예시 구조
time    pelvis_tx  pelvis_ty  pelvis_tz  pelvis_tilt  hip_flexion_r  knee_angle_r  ...
0.0     0.0        0.95       0.0        -5.2         15.3           -8.5          ...
0.01    0.008      0.951      0.002      -5.3         15.5           -9.1          ...
```

#### B. .h5 파일 (HDF5 with Mocap & IK data) ✅
- **형식**: HDF5 hierarchical format
- **내용**: 
  - `Mocap/`: 원본 모캡 마커 데이터
  - `ik_data/`: Inverse Kinematics로 계산된 관절 각도
- **MyoSuite 호환**: ik_data 추출하여 변환 가능

```python
# .h5 파일 구조 예시
your_data.h5
├── Mocap/
│   ├── markers/          # (N_frames, N_markers, 3)
│   ├── time/             # (N_frames,)
│   └── ...
└── ik_data/
    ├── joint_angles/     # (N_frames, N_joints)  ← 이것 사용!
    ├── joint_names/      # ['hip_flexion_r', 'knee_angle_r', ...]
    └── time/             # (N_frames,)
```

#### C. .npz 파일 (NumPy compressed) ✅ **최적**
- **형식**: NumPy npz format
- **내용**: 이미 처리된 궤적 데이터
- **MyoSuite 호환**: 거의 직접 사용 가능 (포맷 확인 필요)

```python
# .npz 파일 구조 예시 (확인 필요!)
trial_01.npz
├── time          # (N_timesteps,)
├── joint_angles  # (N_timesteps, N_joints) 또는
├── robot         # (N_timesteps, N_dof)
└── ...
```

#### D. .b3d 파일 ⚠️
- **형식**: Biovision Hierarchy (BVH) 또는 binary motion
- **MyoSuite 호환**: 변환 필요 (.mot이나 .npz로 먼저 변환)

#### E. .osim 파일 (OpenSim Model) 📚 **참조용**
- **형식**: OpenSim XML model
- **용도**: 근육/관절 구조 참조 (직접 시뮬레이션 불가)
- **Note**: MyoSuite는 MuJoCo 모델 사용, .osim은 구조 확인용

---

## 🔍 1단계: 데이터 검사

### 기존 데이터 확인
```bash
# NPZ 파일 구조 검사
python exolab/inspect_data.py --file "../opensim data/LD_gdp/S004/level_08mps/trial_01.npz"
```

**출력 예시:**
```
📂 NPZ 파일 분석: trial_01.npz
✅ 파일 로드 성공!

📋 포함된 키(Keys): ['time', 'joint_angles', 'joint_names']

  🔹 time
     - Shape: (1000,)
     - Dtype: float64
     
  🔹 joint_angles
     - Shape: (1000, 16)
     - Dtype: float64
     
🔍 MyoSuite 호환성 분석
필수 키:
  ❌ robot
  ✅ time
  
⚠️  변환 필요!
```

### MOT 파일 검사
```bash
python exolab/inspect_data.py --file "walking_data.mot"
```

### H5 파일 검사
```bash
python exolab/inspect_data.py --file "mocap_with_ik.h5"
```

---

## 🔄 2단계: MyoSuite 포맷으로 변환

### MyoSuite ReferenceMotion 포맷 요구사항

MyoSuite는 다음 구조의 `.npz` 파일을 요구합니다:

```python
reference_data = {
    'time': np.array([...]),          # shape: (N,) - 시간 (초)
    'robot': np.array([[...]]),       # shape: (N, n_joints) - 관절 각도 (radian)
    'robot_vel': np.array([[...]]),   # shape: (N, n_joints) - 관절 속도 (rad/s) [선택]
    'robot_init': np.array([...]),    # shape: (n_joints,) - 초기 자세
    'object': None,                    # Lower limb만 쓸 경우 None
    'object_init': None
}
```

### 변환 스크립트 사용

#### NPZ → MyoSuite NPZ
```bash
python exolab/convert_trajectory.py \
    --input "../opensim data/LD_gdp/S004/level_08mps/trial_01.npz" \
    --output "exolab/results/trial_01_ref.npz" \
    --format npz
```

#### MOT → MyoSuite NPZ
```bash
python exolab/convert_trajectory.py \
    --input "walking_data.mot" \
    --output "exolab/results/walking_ref.npz" \
    --format mot
```

#### H5 (IK data) → MyoSuite NPZ
```bash
python exolab/convert_trajectory.py \
    --input "mocap_with_ik.h5" \
    --output "exolab/results/mocap_ref.npz" \
    --format h5 \
    --h5-path "ik_data/joint_angles"
```

### 변환 시 자동 처리 항목

1. **Degree → Radian 변환**
   - OpenSim은 degree, MyoSuite는 radian 사용
   
2. **Knee 각도 부호 반전**
   - OpenSim: 양수 = 굴곡
   - MyoSuite: 음수 = 굴곡
   
3. **관절 순서 매핑**
   - OpenSim 관절명 → MyoSuite 인덱스
   
4. **속도 계산**
   - 수치 미분으로 `robot_vel` 자동 생성

---

## 🏋️ 3단계: 강화학습 환경 설정

### 환경 구조

`exolab/leg_walking_env.py`에 정의된 커스텀 Gym 환경:

```python
from exolab.leg_walking_env import LegWalkingTrackingEnv
import myosuite

# 환경 생성
env = LegWalkingTrackingEnv(
    model_path="myosuite/simhive/myo_sim/leg/myolegs.xml",  # MyoSuite leg model
    reference_motion_path="exolab/results/trial_01_ref.npz"
)
```

### 환경 특징

#### Observation Space
```python
obs = {
    'qpos': [...],              # 현재 관절 각도 (16D)
    'qvel': [...],              # 현재 관절 속도 (16D)
    'act': [...],               # 근육 활성화 (80D, myolegs 모델)
    'reference_qpos': [...],    # 목표 관절 각도 (16D)
    'reference_qvel': [...],    # 목표 관절 속도 (16D)
    'tracking_error': [...],    # 추적 오차 (16D)
    'phase': 0.35,              # 보행 주기 위치 [0, 1]
    'com_vel': [...],           # 질량중심 속도 (3D)
    'feet_heights': [...]       # 발 높이 (2D)
}
```

#### Action Space
- **Type**: Continuous (Box)
- **Dim**: 80 (MyoLegs 모델의 근육 수)
- **Range**: [0, 1] - 근육 활성화 비율

#### Reward Function
```python
reward = w_tracking * tracking_reward      # 궤적 추적 정확도
       + w_velocity * velocity_reward      # 속도 매칭
       - w_effort * effort_penalty         # 근육 활성화 최소화
       - w_smoothness * smoothness_penalty # 부드러운 움직임
       + w_stability * stability_reward    # 균형 유지
```

---

## 🚂 4단계: PPO 학습 실행

### 기본 학습
```bash
python exolab/train_walking_policy.py \
    --reference exolab/results/trial_01_ref.npz \
    --timesteps 1000000 \
    --eval-freq 10000 \
    --n-eval-episodes 5
```

### 빠른 테스트 (100k steps)
```bash
python exolab/train_walking_policy.py \
    --reference exolab/results/trial_01_ref.npz \
    --timesteps 100000 \
    --eval-freq 5000
```

### 하이퍼파라미터 조정
```bash
python exolab/train_walking_policy.py \
    --reference exolab/results/trial_01_ref.npz \
    --timesteps 2000000 \
    --learning-rate 0.0003 \
    --batch-size 128 \
    --n-steps 2048 \
    --tracking-weight 15.0 \
    --effort-weight 0.05
```

### 학습 파라미터

| 파라미터 | 기본값 | 설명 |
|---------|--------|------|
| `--timesteps` | 1000000 | 총 학습 스텝 수 |
| `--learning-rate` | 0.0003 | PPO learning rate |
| `--batch-size` | 64 | Minibatch size |
| `--n-steps` | 2048 | Rollout 길이 |
| `--tracking-weight` | 10.0 | 궤적 추적 보상 가중치 |
| `--velocity-weight` | 5.0 | 속도 매칭 보상 가중치 |
| `--effort-weight` | 0.1 | 근육 활성화 페널티 가중치 |

---

## 📊 5단계: 학습 모니터링

### TensorBoard
```bash
tensorboard --logdir exolab/results/logs
```

브라우저에서 http://localhost:6006 열기

### 모니터링 지표

- **rollout/ep_rew_mean**: 평균 에피소드 보상
- **rollout/ep_len_mean**: 평균 에피소드 길이
- **train/loss**: 정책 손실
- **eval/mean_reward**: 평가 보상
- **custom/tracking_error**: 궤적 추적 오차
- **custom/muscle_effort**: 근육 활성화 총합

---

## 🎬 6단계: 정책 시각화

### 실시간 렌더링
```bash
python exolab/visualize_policy.py \
    --model exolab/results/final_model.zip \
    --reference exolab/results/trial_01_ref.npz \
    --render
```

### 비디오 저장
```bash
python exolab/visualize_policy.py \
    --model exolab/results/final_model.zip \
    --reference exolab/results/trial_01_ref.npz \
    --save-video \
    --episodes 5 \
    --video-folder exolab/results/videos
```

### 디버깅 모드
```bash
python exolab/visualize_policy.py \
    --model exolab/results/final_model.zip \
    --reference exolab/results/trial_01_ref.npz \
    --render \
    --verbose
```

**출력 예시:**
```
Episode 1/5
  Step 100/500: Tracking error = 0.05 rad, Muscle effort = 0.32
  Step 200/500: Tracking error = 0.03 rad, Muscle effort = 0.28
  ...
Episode reward: 4523.5
```

---

## 🧪 전체 워크플로우 예시

### 단계별 실행

```bash
# 1. Conda 환경 활성화
conda activate myosuite

# 2. 데이터 검사
python exolab/inspect_data.py \
    --file "../opensim data/LD_gdp/S004/level_08mps/trial_01.npz"

# 3. MyoSuite 포맷으로 변환
python exolab/convert_trajectory.py \
    --input "../opensim data/LD_gdp/S004/level_08mps/trial_01.npz" \
    --output "exolab/results/trial_01_ref.npz" \
    --format npz

# 4. 변환 결과 확인
python exolab/inspect_data.py \
    --file "exolab/results/trial_01_ref.npz"

# 5. 강화학습 시작 (백그라운드)
python exolab/train_walking_policy.py \
    --reference exolab/results/trial_01_ref.npz \
    --timesteps 1000000 \
    --eval-freq 10000 &

# 6. TensorBoard 모니터링
tensorboard --logdir exolab/results/logs

# 7. 학습 완료 후 시각화
python exolab/visualize_policy.py \
    --model exolab/results/final_model.zip \
    --reference exolab/results/trial_01_ref.npz \
    --save-video \
    --episodes 10
```

---

## 🔧 문제 해결

### 1. Import 오류
```bash
conda activate myosuite
pip install stable-baselines3 scikit-video opencv-python h5py pandas
```

### 2. 데이터 키 불일치
```python
# inspect_data.py 출력 확인
# convert_trajectory.py의 매핑 수정 필요할 수 있음
```

### 3. Knee 각도 부호 문제
```python
# convert_trajectory.py에서 자동 처리
# 필요시 수동 조정:
robot[:, knee_indices] *= -1
```

### 4. 렌더링 오류 (Windows)
```bash
# PowerShell
$env:MUJOCO_GL="osmesa"
python visualize_policy.py ...
```

### 5. 메모리 부족
```bash
# 배치 크기 줄이기
python train_walking_policy.py \
    --reference ... \
    --batch-size 32 \
    --n-steps 1024
```

---

## 📈 성능 최적화 팁

### 1. 보상 가중치 튜닝
```python
# 궤적 추적이 우선이면
--tracking-weight 20.0

# 에너지 효율이 중요하면
--effort-weight 0.5

# 안정성이 중요하면
--stability-weight 10.0
```

### 2. 학습률 스케줄
```python
# 초기에는 큰 학습률, 나중에 감소
--learning-rate 0.0005  # 초반
# 체크포인트 로드 후
--learning-rate 0.0001  # 후반
```

### 3. 다중 궤적 학습
```bash
# 여러 시행 데이터 사용
python exolab/train_walking_policy.py \
    --reference exolab/results/trial_01_ref.npz \
    --reference exolab/results/trial_02_ref.npz \
    --reference exolab/results/trial_03_ref.npz
```

---

## 📚 추가 리소스

### MyoSuite 문서
- 공식 문서: https://myosuite.readthedocs.io/
- Tutorial 10: PlaybackMotFile.ipynb
- MyoDM 환경 예시

### 관련 파일
- `exolab/leg_walking_env.py` - 환경 정의
- `exolab/convert_trajectory.py` - 변환 스크립트
- `myosuite/logger/reference_motion.py` - ReferenceMotion 클래스
- `DATA_COMPATIBILITY_ANALYSIS.md` - 상세 데이터 분석

### 참고 논문
- MyoSuite: https://sites.google.com/view/myosuite
- PPO: https://arxiv.org/abs/1707.06347

---

## ✅ 체크리스트

데이터 준비:
- [ ] OpenSim 데이터 준비 (.mot, .h5, .npz)
- [ ] inspect_data.py로 구조 확인
- [ ] convert_trajectory.py로 변환
- [ ] 변환 결과 재검사

학습 준비:
- [ ] Conda 환경 설정 (`myosuite`)
- [ ] 필요한 패키지 설치
- [ ] leg_walking_env.py 확인
- [ ] 보상 가중치 설정

실행:
- [ ] train_walking_policy.py 실행
- [ ] TensorBoard 모니터링
- [ ] 주기적으로 체크포인트 저장
- [ ] 평가 결과 확인

분석:
- [ ] visualize_policy.py로 정책 확인
- [ ] 비디오 저장
- [ ] 추적 오차 분석
- [ ] 근육 활성화 패턴 분석

---

## 💡 다음 단계

1. **커리큘럼 학습**: 쉬운 궤적 → 어려운 궤적
2. **도메인 랜덤화**: 모델 파라미터 변동성 추가
3. **멀티태스크 학습**: 여러 속도/패턴 동시 학습
4. **실제 EMG 데이터 활용**: 근전도 신호로 검증

---

**작성자**: EXOLAB  
**최종 수정**: 2025-11-09  
**MyoSuite 버전**: v2.x
