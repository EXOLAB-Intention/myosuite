# MyoSuite 데이터 호환성 분석 및 강화학습 보행 궤적 추적 가이드

## 📊 보유 데이터 분석

### 1. OpenSim .mot 파일 ✅ **직접 지원**
- **형식**: Tab-separated values, OpenSim motion file
- **MyoSuite 지원**: `Tutorial 10: PlaybackMotFile.ipynb`
- **변환 필요**: 최소한 (관절 이름 매핑만 필요)

#### .mot 파일 읽기 (MyoSuite 기본 제공)
```python
import pandas as pd

def read_mot(filename):
    skiprows = 0
    with open(filename, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip() == "endheader":
                break
            skiprows += 1
    df = pd.read_csv(filename, sep="\t", skiprows=skiprows + 1)
    return df

# 사용 예시
df = read_mot("your_walking_data.mot")
# df 컬럼: ['time', 'pelvis_tilt', 'pelvis_list', 'knee_angle_r', ...]
```

#### 관절 이름 매핑
```python
# OpenSim → MyoSuite 관절 매핑
joint_mapping = {
    # OpenSim 이름 : MyoSuite 이름
    'hip_flexion_r': 'hip_flexion_r',
    'hip_adduction_r': 'hip_adduction_r', 
    'hip_rotation_r': 'hip_rotation_r',
    'knee_angle_r': 'knee_angle_r',  # 주의: MyoSuite에서 부호 반전 필요
    'ankle_angle_r': 'ankle_angle_r',
    # ... 왼쪽 다리도 동일
}

# knee 각도는 부호 반전
if "knee_angle" in joint_name:
    angle *= -1
```

---

### 2. .h5 파일 (HDF5) ✅ **직접 지원**
- **형식**: HDF5 (Hierarchical Data Format)
- **MyoSuite 지원**: 내부적으로 광범위하게 사용
- **변환 필요**: 데이터 구조 확인 후 ReferenceMotion 포맷으로 변환

#### h5 파일 구조 확인
```python
import h5py

with h5py.File('your_data.h5', 'r') as f:
    print("Keys:", list(f.keys()))
    
    # ik_data 확인
    if 'ik_data' in f:
        ik_data = f['ik_data'][:]
        print("IK data shape:", ik_data.shape)
        print("IK data:", ik_data)
```

#### MyoSuite ReferenceMotion 포맷으로 변환
```python
import numpy as np

# h5에서 데이터 로드
with h5py.File('your_data.h5', 'r') as f:
    time = f['time'][:]  # 또는 Mocap/time
    joint_angles = f['ik_data/joint_angles'][:]  # shape: (N_timesteps, N_joints)

# MyoSuite ReferenceMotion 포맷
reference_data = {
    'time': time,  # shape: (N,)
    'robot': joint_angles,  # shape: (N, n_joints)
    'robot_vel': None,  # 선택사항, 계산 가능
    'object': None,  # Lower limb만 쓸 경우 None
    'robot_init': joint_angles[0],  # 초기 자세
    'object_init': None
}

# .npz로 저장 (MyoSuite가 선호하는 포맷)
np.savez('walking_reference.npz', **reference_data)
```

---

### 3. .b3d 파일 ⚠️ **변환 필요**
- **형식**: Biovision Hierarchy (BVH) 또는 유사 포맷
- **MyoSuite 지원**: 직접 지원 없음
- **변환 필요**: .mot 또는 .npz로 변환

#### 변환 방법
```python
# Option 1: b3d → .mot (OpenSim 도구 사용)
# Option 2: b3d 파싱 후 직접 .npz 생성
import numpy as np

# b3d 파일을 파싱하여 time, joint_angles 추출
# (파서는 b3d 포맷에 따라 다름)
time = [...]  # 시간 배열
joint_angles = [...]  # (N_timesteps, N_joints)

# .npz로 저장
np.savez('reference.npz', 
         time=time, 
         robot=joint_angles,
         robot_init=joint_angles[0])
```

---

### 4. .osim 모델 파일 ⚠️ **직접 사용 불가, 참조용**
- **형식**: OpenSim XML model
- **MyoSuite 지원**: MuJoCo XML만 지원
- **용도**: 
  - ✅ 관절 이름/구조 참조
  - ✅ 근육 구조 확인
  - ❌ 직접 시뮬레이션 불가 (MuJoCo 모델 필요)

#### MyoSuite는 기본 제공 모델 사용
```python
# MyoSuite에 내장된 Lower Limb 모델들
models = [
    "myosuite/simhive/myo_sim/leg/myolegs.xml",  # 양다리 모델
    "myosuite/simhive/myo_model/myoskeleton/myoskeleton.xml",  # 전신 모델
]

# .osim은 참조용으로만 사용
# - 근육 이름 확인
# - 관절 DOF 확인
# - 좌표계 확인
```

---

## 🚀 강화학습 보행 궤적 추적 구현 방법

### 방법 1: MyoDM 스타일 Reference Tracking 환경 생성 ⭐ **추천**

```python
from myosuite.envs.myo.base_v0 import BaseV0
from myosuite.logger.reference_motion import ReferenceMotion
import numpy as np
import collections

class LegWalkingTrackingEnv(BaseV0):
    """
    보행 궤적을 추적하는 강화학습 환경
    """
    
    DEFAULT_OBS_KEYS = [
        'qpos', 'qvel', 'act',
        'reference_qpos', 'reference_qvel',
        'tracking_error', 'phase'
    ]
    
    DEFAULT_RWD_KEYS_AND_WEIGHTS = {
        'tracking': 10.0,      # 궤적 추적 보상
        'velocity': 5.0,       # 속도 매칭
        'effort': -0.1,        # 근육 활성화 최소화
        'smoothness': -1.0,    # 부드러운 움직임
    }
    
    def __init__(self, model_path, reference_motion_path, **kwargs):
        super().__init__(model_path=model_path, **kwargs)
        
        # Reference motion 로드
        self.ref = ReferenceMotion(
            reference_data=reference_motion_path,
            motion_extrapolation=True  # 모션 끝나면 마지막 프레임 유지
        )
        
        self._setup(**kwargs)
    
    def _setup(self, 
               obs_keys=DEFAULT_OBS_KEYS,
               weighted_reward_keys=DEFAULT_RWD_KEYS_AND_WEIGHTS,
               **kwargs):
        super()._setup(obs_keys=obs_keys, 
                      weighted_reward_keys=weighted_reward_keys,
                      **kwargs)
        self.init_qpos[:] = self.ref.reference['robot_init']
        self.init_qvel[:] = 0.0
    
    def get_obs_dict(self, sim):
        obs_dict = {}
        obs_dict['time'] = np.array([sim.data.time])
        obs_dict['qpos'] = sim.data.qpos[:].copy()
        obs_dict['qvel'] = sim.data.qvel[:].copy()
        obs_dict['act'] = sim.data.act[:].copy() if sim.model.na > 0 else np.array([])
        
        # Reference motion 가져오기
        curr_ref = self.ref.get_reference(sim.data.time)
        obs_dict['reference_qpos'] = curr_ref['robot']
        obs_dict['reference_qvel'] = curr_ref['robot_vel'] if curr_ref['robot_vel'] is not None else np.zeros_like(curr_ref['robot'])
        
        # Tracking error
        obs_dict['tracking_error'] = obs_dict['reference_qpos'] - obs_dict['qpos']
        
        # Phase (0~1, 궤적 내 위치)
        obs_dict['phase'] = np.array([min(sim.data.time / self.ref.reference['time'][-1], 1.0)])
        
        return obs_dict
    
    def get_reward_dict(self, obs_dict):
        # 1. Tracking reward (위치 오차)
        pos_error = np.linalg.norm(obs_dict['tracking_error'])
        tracking_reward = np.exp(-2.0 * pos_error)  # 오차 작을수록 높은 보상
        
        # 2. Velocity matching
        vel_error = np.linalg.norm(obs_dict['qvel'] - obs_dict['reference_qvel'])
        velocity_reward = np.exp(-0.5 * vel_error)
        
        # 3. Effort (근육 활성화 최소화)
        effort = np.sum(obs_dict['act']**2) if len(obs_dict['act']) > 0 else 0.0
        
        # 4. Smoothness (가속도 최소화)
        smoothness = np.linalg.norm(obs_dict['qvel'])
        
        rwd_dict = collections.OrderedDict((
            ('tracking', tracking_reward),
            ('velocity', velocity_reward),
            ('effort', effort),
            ('smoothness', smoothness),
            ('sparse', tracking_reward),
            ('solved', pos_error < 0.05),  # 5cm 이내 오차
            ('done', pos_error > 0.5 or obs_dict['time'][0] > self.ref.reference['time'][-1])
        ))
        
        rwd_dict['dense'] = np.sum([wt * rwd_dict[key] 
                                     for key, wt in self.rwd_keys_wt.items()], axis=0)
        return rwd_dict
    
    def reset(self, **kwargs):
        # Reference motion 초기 자세로 리셋
        qpos = self.ref.reference['robot_init']
        qvel = np.zeros_like(self.init_qvel)
        return super().reset(reset_qpos=qpos, reset_qvel=qvel, **kwargs)


# 환경 등록
from myosuite.utils import gym

gym.register(
    id='LegWalkingTracking-v0',
    entry_point=LegWalkingTrackingEnv,
    max_episode_steps=1000,
    kwargs={
        'model_path': 'myosuite/simhive/myo_sim/leg/myolegs.xml',
        'reference_motion_path': 'walking_reference.npz',
    }
)
```

---

### 방법 2: 기존 WalkEnv 수정 (간단)

```python
# myosuite/envs/myo/myobase/walk_v0.py 기반
# reference motion 추가

from myosuite.envs.myo.myobase.walk_v0 import WalkEnvV0
from myosuite.logger.reference_motion import ReferenceMotion

class WalkEnvWithReference(WalkEnvV0):
    def __init__(self, model_path, reference_path, **kwargs):
        self.reference_path = reference_path
        super().__init__(model_path, **kwargs)
        
    def _setup(self, **kwargs):
        super()._setup(**kwargs)
        # Reference motion 추가
        if self.reference_path:
            self.ref = ReferenceMotion(self.reference_path)
    
    def get_obs_dict(self, sim):
        obs_dict = super().get_obs_dict(sim)
        
        # Reference 추가
        if hasattr(self, 'ref'):
            curr_ref = self.ref.get_reference(sim.data.time)
            obs_dict['reference_qpos'] = curr_ref['robot']
            obs_dict['tracking_error'] = curr_ref['robot'] - sim.data.qpos
        
        return obs_dict
    
    def get_reward_dict(self, obs_dict):
        rwd_dict = super().get_reward_dict(obs_dict)
        
        # Tracking reward 추가
        if 'tracking_error' in obs_dict:
            tracking_reward = -np.linalg.norm(obs_dict['tracking_error'])
            rwd_dict['tracking'] = tracking_reward
            rwd_dict['dense'] += 5.0 * tracking_reward
        
        return rwd_dict
```

---

## 💻 완전한 워크플로우

### Step 1: 데이터 준비 스크립트

```python
# prepare_walking_data.py
import numpy as np
import pandas as pd
import h5py

def convert_mot_to_npz(mot_file, output_npz):
    """
    OpenSim .mot 파일을 MyoSuite .npz로 변환
    """
    # .mot 읽기
    skiprows = 0
    with open(mot_file, "r") as f:
        for line in f:
            if line.strip() == "endheader":
                break
            skiprows += 1
    
    df = pd.read_csv(mot_file, sep="\t", skiprows=skiprows + 1)
    
    # 시간 및 관절 각도 추출
    time = df['time'].values
    
    # Lower limb 관절만 선택
    leg_joints = [
        'hip_flexion_r', 'hip_adduction_r', 'hip_rotation_r',
        'knee_angle_r', 'ankle_angle_r',
        'hip_flexion_l', 'hip_adduction_l', 'hip_rotation_l',
        'knee_angle_l', 'ankle_angle_l'
    ]
    
    # 관절 각도 배열 생성
    joint_angles = []
    for joint in leg_joints:
        if joint in df.columns:
            angle = df[joint].values
            # knee는 부호 반전
            if 'knee' in joint:
                angle *= -1
            joint_angles.append(np.deg2rad(angle))  # degree → radian
        else:
            print(f"Warning: {joint} not found, using zeros")
            joint_angles.append(np.zeros(len(time)))
    
    robot = np.array(joint_angles).T  # shape: (N_timesteps, N_joints)
    
    # Velocity 계산 (차분)
    dt = np.diff(time).mean()
    robot_vel = np.gradient(robot, dt, axis=0)
    
    # MyoSuite 포맷으로 저장
    np.savez(output_npz,
             time=time,
             robot=robot,
             robot_vel=robot_vel,
             robot_init=robot[0],
             object=None,
             object_init=None)
    
    print(f"✅ Converted {mot_file} → {output_npz}")
    print(f"   Shape: {robot.shape}, Duration: {time[-1]:.2f}s")


def convert_h5_to_npz(h5_file, output_npz, ik_data_key='ik_data'):
    """
    H5 파일을 MyoSuite .npz로 변환
    """
    with h5py.File(h5_file, 'r') as f:
        # 데이터 구조 확인
        print("H5 Keys:", list(f.keys()))
        
        # 시간 찾기
        if 'time' in f:
            time = f['time'][:]
        elif 'Mocap/time' in f:
            time = f['Mocap/time'][:]
        else:
            print("Warning: time not found, generating...")
            time = np.linspace(0, 10, len(f[ik_data_key][:]))
        
        # IK 데이터
        if ik_data_key in f:
            robot = f[ik_data_key][:]
        else:
            raise ValueError(f"{ik_data_key} not found in {h5_file}")
        
        # Velocity 계산
        dt = np.diff(time).mean() if len(time) > 1 else 0.01
        robot_vel = np.gradient(robot, dt, axis=0)
        
        # 저장
        np.savez(output_npz,
                 time=time,
                 robot=robot,
                 robot_vel=robot_vel,
                 robot_init=robot[0])
        
        print(f"✅ Converted {h5_file} → {output_npz}")
        print(f"   Shape: {robot.shape}, Duration: {time[-1]:.2f}s")


if __name__ == "__main__":
    # 사용 예시
    convert_mot_to_npz("walking_data.mot", "walking_reference.npz")
    # convert_h5_to_npz("walking_data.h5", "walking_reference.npz")
```

### Step 2: 환경 테스트

```python
# test_env.py
from myosuite.utils import gym
import numpy as np

# 환경 생성
env = gym.make('LegWalkingTracking-v0')

obs, info = env.reset()
print("Observation keys:", obs.keys() if isinstance(obs, dict) else obs.shape)

# 몇 스텝 실행
for i in range(100):
    action = env.action_space.sample()  # 랜덤 액션
    obs, reward, terminated, truncated, info = env.step(action)
    
    if i % 10 == 0:
        print(f"Step {i}: reward={reward:.3f}, done={terminated}")
    
    if terminated or truncated:
        obs, info = env.reset()

env.close()
```

### Step 3: 강화학습 학습

```python
# train_rl.py
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from myosuite.utils import gym

# 환경 생성
def make_env():
    return gym.make('LegWalkingTracking-v0')

env = DummyVecEnv([make_env])

# PPO 모델 생성
model = PPO(
    'MlpPolicy',
    env,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    verbose=1,
    tensorboard_log="./tensorboard_logs/"
)

# 학습
model.learn(total_timesteps=1_000_000, progress_bar=True)

# 저장
model.save("leg_walking_tracking_policy")

print("✅ Training completed!")
```

---

## 🎯 체크리스트

### 데이터 준비
- [ ] .mot 파일 확인 (관절 이름 확인)
- [ ] .h5 파일 구조 확인 (ik_data 키 확인)
- [ ] .b3d 파일 변환 (필요시)
- [ ] .osim 모델 분석 (관절/근육 구조 참조)
- [ ] MyoSuite .npz 포맷으로 변환

### 환경 구성
- [ ] Reference motion 로드 테스트
- [ ] MyoLegs 모델과 관절 개수 일치 확인
- [ ] Observation space 설계
- [ ] Reward function 설계

### 강화학습
- [ ] 환경 동작 확인
- [ ] Baseline (랜덤 정책) 성능 측정
- [ ] RL 알고리즘 선택 (PPO 추천)
- [ ] Hyperparameter 튜닝
- [ ] 학습 모니터링

---

## ⚠️ 주의사항

1. **관절 개수 일치**: MyoSuite 모델의 관절 개수와 데이터의 관절 개수가 일치해야 함
2. **단위 변환**: OpenSim은 degree, MyoSuite/MuJoCo는 radian
3. **Knee 부호**: MyoSuite에서 knee 각도는 OpenSim과 반대 부호
4. **좌표계**: OpenSim과 MuJoCo의 좌표계가 다를 수 있음
5. **시간 스케일**: 데이터의 시간 해상도와 시뮬레이션 timestep 고려

---

## 📦 필요한 패키지

```bash
conda activate myosuite
pip install stable-baselines3 tensorboard h5py pandas
```

---

## 다음 단계

데이터를 작업공간에 추가하시면:
1. 데이터 구조 분석
2. 변환 스크립트 작성
3. 환경 생성 및 테스트
4. RL 학습 시작

을 단계별로 진행하겠습니다!
