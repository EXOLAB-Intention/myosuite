# OpenSim 데이터 → MyoSuite 강화학습 실전 예제

이 문서는 실제 OpenSim 데이터를 사용하여 MyoSuite에서 근육 활성화 정책을 학습하는 **완전한 워크플로우**를 단계별로 설명합니다.

---

## 🎯 목표

**보행 궤적 데이터(.npz, .mot, .h5)를 받아서 → 강화학습으로 근육 활성화 정책 학습**

---

## 📦 준비물

### 1. 데이터 위치
```
C:\workspace_home\myosuite-1\opensim data\LD_gdp\S004\level_08mps\trial_01.npz
```

### 2. 예상 데이터 구조

#### 옵션 A: .npz 파일 (NumPy compressed)
```python
trial_01.npz
├── time                # (N_timesteps,) - 시간 배열
├── joint_angles        # (N_timesteps, 16) - 관절 각도
├── joint_names         # (16,) - 관절 이름 목록
└── [기타 데이터]
```

#### 옵션 B: .mot 파일 (OpenSim text)
```
time    pelvis_tx   pelvis_ty   hip_flexion_r   knee_angle_r   ...
0.00    0.0         0.95        15.3            -8.5           ...
0.01    0.008       0.951       15.5            -9.1           ...
```

#### 옵션 C: .h5 파일 (HDF5)
```python
mocap_data.h5
├── Mocap/
│   ├── markers/
│   └── time/
└── ik_data/              # ← 우리가 사용할 부분
    ├── joint_angles/     # (N_timesteps, 16)
    ├── joint_names/
    └── time/
```

---

## 🚀 단계별 실행

### Step 0: 환경 설정

```powershell
# Conda 환경 활성화
conda activate myosuite

# 필요한 패키지 설치 (처음 한 번만)
pip install stable-baselines3 tensorboard scikit-video opencv-python h5py pandas

# 작업 디렉토리로 이동
cd C:\workspace_home\myosuite
```

---

### Step 1: 데이터 검사

먼저 데이터 파일이 어떤 구조인지 확인합니다.

```powershell
python exolab/inspect_data.py --file "..\myosuite-1\opensim data\LD_gdp\S004\level_08mps\trial_01.npz"
```

**예상 출력:**
```
📂 NPZ 파일 분석: trial_01.npz
✅ 파일 로드 성공!

📋 포함된 키(Keys): ['time', 'joint_angles', 'joint_names']

  🔹 time
     - Shape: (1000,)
     - Dtype: float64
     - Data range: 0.000 ~ 10.000s
     
  🔹 joint_angles
     - Shape: (1000, 16)
     - Dtype: float64
     - Sample (first 3 rows):
       [[ 0.     0.95   0.    -0.091  0.267 ...]]
       
  🔹 joint_names
     - Shape: (16,)
     - Data: ['pelvis_tx', 'pelvis_ty', 'pelvis_tz', 'pelvis_tilt', 
              'hip_flexion_r', 'knee_angle_r', ...]

🔍 MyoSuite 호환성 분석
필수 키:
  ✅ time
  ❌ robot          ← 변환 필요!
  
선택 키:
  ⚠️  robot_vel
  ⚠️  robot_init
```

**결론**: `joint_angles`를 `robot`으로 변환 필요!

---

### Step 2: MyoSuite 포맷으로 변환

```powershell
python exolab/convert_trajectory.py `
    --input "..\myosuite-1\opensim data\LD_gdp\S004\level_08mps\trial_01.npz" `
    --output "exolab\results\trial_01_ref.npz" `
    --format npz
```

**예상 출력:**
```
============================================================
📂 NPZ → MyoSuite NPZ 변환
============================================================

입력: ..\myosuite-1\opensim data\LD_gdp\S004\level_08mps\trial_01.npz
출력: exolab\results\trial_01_ref.npz

✅ NPZ 파일 로드: 키 = ['time', 'joint_angles', 'joint_names']

🔄 관절 매핑 중...
  ✅ pelvis_tx → Joint[0]
  ✅ pelvis_ty → Joint[1]
  ✅ pelvis_tz → Joint[2]
  ✅ pelvis_tilt → Joint[3] (rad)
  ✅ hip_flexion_r → Joint[6] (rad)
  ✅ knee_angle_r → Joint[9] (부호 반전, rad)
  ...

📊 매핑 완료: 16/16 관절
📈 속도 계산 완료 (dt=0.0100s)

✅ 저장 완료: exolab\results\trial_01_ref.npz
   - Shape: (1000, 16)
   - 타임스텝: 1000
   - 관절(DOF): 16
```

---

### Step 3: 변환 결과 확인

```powershell
python exolab/inspect_data.py --file "exolab\results\trial_01_ref.npz"
```

**예상 출력:**
```
📂 NPZ 파일 분석: trial_01_ref.npz
✅ 파일 로드 성공!

📋 포함된 키(Keys): ['time', 'robot', 'robot_vel', 'robot_init', 'object', 'object_init']

🔍 MyoSuite 호환성 분석
필수 키:
  ✅ time
  ✅ robot         ← 성공!
  
선택 키:
  ✅ robot_vel
  ✅ robot_init
  ✅ object
  ✅ object_init

📊 데이터 요약:
  - 타임스텝 수: 1000
  - 시간 범위: 0.000s ~ 10.000s
  - 지속 시간: 10.000s
  - 평균 timestep: 0.0100s
  - 관절(DOF) 수: 16
  
✅ MyoSuite ReferenceMotion 포맷 호환!
```

---

### Step 4: 강화학습 시작 (빠른 테스트)

먼저 100,000 steps만 학습해서 동작 확인:

```powershell
python exolab/train_walking_policy.py `
    --reference exolab/results/trial_01_ref.npz `
    --timesteps 100000 `
    --eval-freq 5000 `
    --n-eval-episodes 3
```

**예상 출력:**
```
============================================================
🏋️  MyoSuite Lower Limb Walking Policy Training
============================================================

📂 Reference motion: exolab/results/trial_01_ref.npz
🤖 Model: myosuite/simhive/myo_sim/leg/myolegs.xml
📊 Algorithm: PPO (Stable-Baselines3)

⚙️  하이퍼파라미터:
  - Total timesteps: 100,000
  - Learning rate: 0.0003
  - Batch size: 64
  - N steps: 2048
  - Eval frequency: 5,000 steps

🏗️  환경 생성 중...
✅ Environment created!
   - Observation space: Dict(qpos: Box(16), qvel: Box(16), act: Box(80), ...)
   - Action space: Box(80) [0.0, 1.0] - Muscle activations

🎓 PPO 모델 초기화...
✅ Model initialized!

🏃 학습 시작...

Eval num_timesteps=5000, episode_reward=1234.56 +/- 456.78
  Tracking error: 0.123 rad
  Muscle effort: 0.345
  
Eval num_timesteps=10000, episode_reward=2345.67 +/- 345.67
  Tracking error: 0.098 rad
  Muscle effort: 0.298
  
...

✅ 학습 완료!
💾 최종 모델 저장: exolab/results/final_model.zip
📊 TensorBoard 로그: exolab/results/logs/PPO_1
```

---

### Step 5: TensorBoard로 학습 모니터링

새 터미널 열기:

```powershell
cd C:\workspace_home\myosuite
tensorboard --logdir exolab/results/logs
```

브라우저에서 http://localhost:6006 접속

**확인할 지표:**
- `rollout/ep_rew_mean` - 평균 보상 (증가해야 함)
- `rollout/ep_len_mean` - 에피소드 길이
- `custom/tracking_error` - 궤적 추적 오차 (감소해야 함)
- `custom/muscle_effort` - 근육 활성화 총합

---

### Step 6: 학습된 정책 시각화

```powershell
python exolab/visualize_policy.py `
    --model exolab/results/final_model.zip `
    --reference exolab/results/trial_01_ref.npz `
    --render `
    --episodes 5
```

**MuJoCo 뷰어가 열리면서 학습된 보행 동작을 볼 수 있습니다!**

---

### Step 7: 비디오 저장

```powershell
python exolab/visualize_policy.py `
    --model exolab/results/final_model.zip `
    --reference exolab/results/trial_01_ref.npz `
    --save-video `
    --episodes 10 `
    --video-folder exolab/results/videos
```

**출력:**
```
📹 비디오 저장 모드
📂 저장 위치: exolab/results/videos

Episode 1/10: reward=3456.78, tracking_error=0.087
  ✅ 저장: exolab/results/videos/episode_001.mp4
  
Episode 2/10: reward=3678.90, tracking_error=0.076
  ✅ 저장: exolab/results/videos/episode_002.mp4
  
...

✅ 완료! 10개 비디오 저장됨
```

---

## 🎯 본격 학습 (1M steps)

테스트가 성공했으면 본격적으로 학습:

```powershell
python exolab/train_walking_policy.py `
    --reference exolab/results/trial_01_ref.npz `
    --timesteps 1000000 `
    --eval-freq 10000 `
    --n-eval-episodes 5 `
    --tracking-weight 15.0 `
    --effort-weight 0.05
```

**예상 소요 시간**: 
- CPU: ~6-8시간
- GPU: ~2-3시간 (MuJoCo는 GPU를 많이 쓰지 않음)

---

## 📊 다중 시행 데이터로 학습

여러 trial 데이터를 변환:

```powershell
# Trial 1
python exolab/convert_trajectory.py `
    --input "..\myosuite-1\opensim data\LD_gdp\S004\level_08mps\trial_01.npz" `
    --output "exolab/results/trial_01_ref.npz" --format npz

# Trial 2
python exolab/convert_trajectory.py `
    --input "..\myosuite-1\opensim data\LD_gdp\S004\level_08mps\trial_02.npz" `
    --output "exolab/results/trial_02_ref.npz" --format npz

# Trial 3
python exolab/convert_trajectory.py `
    --input "..\myosuite-1\opensim data\LD_gdp\S004\level_08mps\trial_03.npz" `
    --output "exolab/results/trial_03_ref.npz" --format npz
```

그런 다음 랜덤하게 선택하도록 학습 스크립트 수정 (TODO).

---

## 🔧 문제 해결

### 문제 1: 데이터 키 이름이 다른 경우

```python
# inspect_data.py 출력이 다르다면
# convert_trajectory.py의 150-200줄 부근 수정:

# 예: 'joint_angles' 대신 'q'를 사용하는 경우
if 'q' in npz.keys():
    robot = npz['q']
```

### 문제 2: 관절 개수 불일치

```python
# MyoLegs는 16 DOF 필요
# 데이터가 다르면 매핑 조정:

# convert_trajectory.py의 DEFAULT_JOINT_MAPPING 수정
DEFAULT_JOINT_MAPPING = {
    'your_joint_name_1': 0,
    'your_joint_name_2': 1,
    # ...
}
```

### 문제 3: 학습이 수렴하지 않음

```powershell
# 1. 보상 가중치 조정
python exolab/train_walking_policy.py `
    --reference ... `
    --tracking-weight 20.0  # 더 크게
    --effort-weight 0.01    # 더 작게

# 2. 학습률 감소
    --learning-rate 0.0001

# 3. 더 긴 학습
    --timesteps 2000000
```

### 문제 4: 렌더링 오류

```powershell
# Windows에서 OpenGL 문제 시
$env:MUJOCO_GL = "osmesa"
python exolab/visualize_policy.py ...
```

---

## 📈 결과 분석

### 학습 성공 지표

✅ **좋은 학습**:
- Episode reward가 꾸준히 증가
- Tracking error가 0.1 rad 이하로 감소
- Muscle effort가 과도하지 않음 (< 0.5)
- 에피소드가 끝까지 진행 (타임아웃 없이)

❌ **문제가 있는 학습**:
- Reward가 진동하거나 감소
- Tracking error가 0.3 rad 이상 유지
- 에피소드가 조기 종료 (넘어짐)

---

## 🎓 다음 단계

### 1. 커리큘럼 학습
```python
# 쉬운 데이터 → 어려운 데이터 순서로
# 느린 속도 (0.8 m/s) → 빠른 속도 (1.2 m/s)
```

### 2. 도메인 랜덤화
```python
# 모델 파라미터에 노이즈 추가
# 질량, 관성, 마찰 등
```

### 3. 실제 EMG 검증
```python
# 학습된 muscle activation과
# 실제 EMG 신호 비교
```

---

## 📁 최종 결과물

```
exolab/results/
├── trial_01_ref.npz              # 변환된 reference motion
├── final_model.zip               # 학습된 PPO 정책
├── checkpoints/
│   ├── rl_model_50000_steps.zip
│   ├── rl_model_100000_steps.zip
│   └── ...
├── videos/
│   ├── episode_001.mp4
│   ├── episode_002.mp4
│   └── ...
└── logs/
    └── PPO_1/
        └── [TensorBoard 로그 파일들]
```

---

## ✅ 완료 체크리스트

- [ ] Conda 환경 활성화 (`myosuite`)
- [ ] 데이터 파일 준비 (trial_01.npz)
- [ ] `inspect_data.py`로 구조 확인
- [ ] `convert_trajectory.py`로 변환
- [ ] 변환 결과 재확인
- [ ] 빠른 테스트 학습 (100k steps)
- [ ] TensorBoard로 모니터링
- [ ] 정책 시각화 (`visualize_policy.py`)
- [ ] 본격 학습 (1M steps)
- [ ] 비디오 저장
- [ ] 결과 분석

---

**작성자**: EXOLAB  
**날짜**: 2025-11-09  
**데이터**: LD_gdp walking trials
