# MyoSuite 강화학습 중 시각화 가이드

## 🎬 학습 중 시뮬레이터 시각화 방법 (5가지)

---

## ✅ 방법 1: Evaluation Callback으로 주기적 시각화 (가장 실용적)

### 특징:
- ✅ **학습 중단 없이** 백그라운드에서 평가
- ✅ 주기적으로 정책 성능 확인
- ✅ TensorBoard 로깅 자동화
- ✅ 비디오 저장 가능

### 구현 코드:

```python
# train_with_visualization.py
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback
from myosuite.utils import gym

# 학습 환경
def make_train_env():
    return gym.make('LegWalkingTracking-v0')

# 평가 환경 (렌더링 활성화)
def make_eval_env():
    env = gym.make('LegWalkingTracking-v0')
    return env

# 환경 생성
train_env = DummyVecEnv([make_train_env])
eval_env = DummyVecEnv([make_eval_env])

# EvalCallback 설정
eval_callback = EvalCallback(
    eval_env,
    best_model_save_path='./logs/best_model',
    log_path='./logs/results',
    eval_freq=10000,           # 10,000 스텝마다 평가
    n_eval_episodes=5,         # 5 에피소드 평가
    deterministic=True,
    render=False,              # True로 하면 화면에 표시
    verbose=1
)

# PPO 모델
model = PPO('MlpPolicy', train_env, verbose=1, tensorboard_log="./tensorboard/")

# 학습 (callback 포함)
model.learn(
    total_timesteps=1_000_000,
    callback=eval_callback,
    progress_bar=True
)
```

### 실시간 onscreen 렌더링 추가:

```python
from myosuite.agents.in_callbacks import EvalCallback

# MyoSuite 커스텀 EvalCallback (렌더링 지원)
eval_callback = EvalCallback(
    eval_freq=10000,
    eval_env=eval_env,
    n_eval_episodes=3
)

model.learn(total_timesteps=1_000_000, callback=eval_callback)
```

---

## ✅ 방법 2: 환경에 실시간 렌더링 활성화 (학습 속도 느려짐)

### 특징:
- ✅ **모든 스텝**을 실시간으로 볼 수 있음
- ⚠️ 학습 속도가 **매우 느려짐** (10-100배)
- ✅ 디버깅에 유용

### 구현 코드:

```python
from myosuite.utils import gym

# 환경 생성 시 렌더링 활성화
env = gym.make(
    'LegWalkingTracking-v0',
    mujoco_render_frames=True  # 실시간 렌더링 ON
)

# 또는 환경 생성 후 활성화
env = gym.make('LegWalkingTracking-v0')
env.mujoco_render_frames = True

# PPO 학습 (매우 느림!)
model = PPO('MlpPolicy', env, verbose=1)
model.learn(total_timesteps=100000)  # 적은 timestep으로 시작
```

### 커스텀 환경에서 설정:

```python
class LegWalkingTrackingEnv(BaseV0):
    def __init__(self, model_path, reference_motion_path, 
                 render_mode='onscreen', **kwargs):  # render_mode 추가
        super().__init__(
            model_path=model_path,
            mujoco_render_frames=(render_mode == 'onscreen'),  # 자동 활성화
            **kwargs
        )
        self.ref = ReferenceMotion(reference_motion_path)
        self._setup(**kwargs)
```

---

## ✅ 방법 3: 학습된 정책을 주기적으로 저장 & 테스트

### 특징:
- ✅ 학습 속도 영향 없음
- ✅ 원하는 시점에 시각화
- ✅ 여러 체크포인트 비교 가능

### 구현 코드:

```python
from stable_baselines3.common.callbacks import CheckpointCallback

# 모델 저장 콜백
checkpoint_callback = CheckpointCallback(
    save_freq=50000,           # 50,000 스텝마다 저장
    save_path='./models/',
    name_prefix='leg_walking'
)

# 학습
model.learn(
    total_timesteps=1_000_000,
    callback=checkpoint_callback
)
```

### 저장된 모델 시각화:

```python
# test_saved_model.py
from stable_baselines3 import PPO
from myosuite.utils import gym
import time

# 저장된 모델 로드
model = PPO.load("./models/leg_walking_50000_steps")

# 환경 생성 (렌더링 ON)
env = gym.make('LegWalkingTracking-v0')
env.mujoco_render_frames = True

# 테스트
for episode in range(5):
    obs, info = env.reset()
    done = False
    episode_reward = 0
    
    while not done:
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        episode_reward += reward
        env.mj_render()  # 렌더링
        time.sleep(0.01)  # 속도 조절
    
    print(f"Episode {episode + 1}: Reward = {episode_reward:.2f}")

env.close()
```

---

## ✅ 방법 4: 비디오 저장 (오프스크린 렌더링)

### 특징:
- ✅ **가장 빠른 방법** (GPU 렌더링)
- ✅ 나중에 분석 가능
- ✅ 논문/발표용 비디오 생성

### 구현 코드:

```python
# save_video_callback.py
from stable_baselines3.common.callbacks import BaseCallback
import numpy as np
import skvideo.io

class VideoRecorderCallback(BaseCallback):
    def __init__(self, eval_env, video_folder='./videos/', 
                 record_freq=50000, video_length=500):
        super().__init__()
        self.eval_env = eval_env
        self.video_folder = video_folder
        self.record_freq = record_freq
        self.video_length = video_length
        os.makedirs(video_folder, exist_ok=True)
    
    def _on_step(self) -> bool:
        if self.n_calls % self.record_freq == 0:
            self.record_video()
        return True
    
    def record_video(self):
        """오프스크린 렌더링으로 비디오 저장"""
        obs = self.eval_env.reset()
        frames = []
        
        for _ in range(self.video_length):
            # 프레임 렌더링
            frame = self.eval_env.envs[0].sim.renderer.render_offscreen(
                width=640,
                height=480,
                camera_name=None  # 기본 카메라
            )
            frames.append(frame)
            
            # 액션 실행
            action, _ = self.model.predict(obs, deterministic=True)
            obs, reward, done, info = self.eval_env.step(action)
            
            if done:
                obs = self.eval_env.reset()
        
        # 비디오 저장
        video_path = f"{self.video_folder}/step_{self.n_calls}.mp4"
        skvideo.io.vwrite(video_path, np.array(frames))
        print(f"✅ Video saved: {video_path}")


# 사용
video_callback = VideoRecorderCallback(
    eval_env=eval_env,
    video_folder='./training_videos/',
    record_freq=50000  # 50k 스텝마다
)

model.learn(total_timesteps=1_000_000, callback=video_callback)
```

---

## ✅ 방법 5: WandB/TensorBoard 통합 시각화

### 특징:
- ✅ 원격 모니터링 가능
- ✅ 여러 실험 비교
- ✅ 메트릭 + 비디오 함께 저장

### WandB 사용:

```python
import wandb
from wandb.integration.sb3 import WandbCallback

# WandB 초기화
wandb.init(
    project="myosuite-walking",
    config={
        "algorithm": "PPO",
        "env": "LegWalkingTracking-v0",
        "learning_rate": 3e-4,
    },
    sync_tensorboard=True,
)

# WandB 콜백
wandb_callback = WandbCallback(
    model_save_path=f"./models/{wandb.run.id}",
    verbose=2,
)

# 학습
model.learn(
    total_timesteps=1_000_000,
    callback=wandb_callback
)

# 비디오 로깅
wandb.log({"video": wandb.Video("./videos/episode_1.mp4", fps=30)})
```

### TensorBoard 사용:

```python
from torch.utils.tensorboard import SummaryWriter

# TensorBoard writer
writer = SummaryWriter('./tensorboard_logs/')

# PPO에 TensorBoard 로그 경로 지정
model = PPO(
    'MlpPolicy',
    train_env,
    verbose=1,
    tensorboard_log='./tensorboard_logs/'
)

model.learn(total_timesteps=1_000_000)

# TensorBoard 실행
# 터미널에서: tensorboard --logdir=./tensorboard_logs/
```

---

## 🎯 추천 워크플로우

### **초기 개발 단계** (디버깅)
```python
# 실시간 렌더링으로 환경 동작 확인
env.mujoco_render_frames = True
model.learn(total_timesteps=10000)  # 짧게
```

### **본격 학습 단계**
```python
# EvalCallback + CheckpointCallback + VideoRecorder
callbacks = [eval_callback, checkpoint_callback, video_callback]
model.learn(total_timesteps=1_000_000, callback=callbacks)
```

### **최종 평가 단계**
```python
# 저장된 모델 시각화
model = PPO.load("best_model")
env.mujoco_render_frames = True
# 테스트 실행
```

---

## 💻 완전한 예제 (모든 방법 통합)

```python
# complete_training_with_viz.py
import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import (
    EvalCallback, CheckpointCallback, CallbackList
)
from myosuite.utils import gym
import wandb
from wandb.integration.sb3 import WandbCallback

# 환경 생성
def make_env():
    return gym.make('myoLegWalk-v0')

train_env = DummyVecEnv([make_env])
eval_env = DummyVecEnv([make_env])

# WandB 초기화 (선택)
use_wandb = True
if use_wandb:
    wandb.init(project="myosuite-leg-walking", sync_tensorboard=True)

# 콜백 설정
callbacks = []

# 1. Evaluation callback (주기적 평가)
eval_callback = EvalCallback(
    eval_env,
    best_model_save_path='./logs/',
    log_path='./logs/',
    eval_freq=10000,
    n_eval_episodes=5,
    deterministic=True,
    render=False,
    verbose=1
)
callbacks.append(eval_callback)

# 2. Checkpoint callback (모델 저장)
checkpoint_callback = CheckpointCallback(
    save_freq=50000,
    save_path='./checkpoints/',
    name_prefix='leg_walk'
)
callbacks.append(checkpoint_callback)

# 3. WandB callback (원격 모니터링)
if use_wandb:
    wandb_callback = WandbCallback(
        model_save_path=f"./models/{wandb.run.id}",
        verbose=2,
    )
    callbacks.append(wandb_callback)

# 4. 커스텀 비디오 콜백
# (위의 VideoRecorderCallback 클래스 사용)

# PPO 모델 생성
model = PPO(
    'MlpPolicy',
    train_env,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    verbose=1,
    tensorboard_log='./tensorboard/'
)

# 학습 시작
print("🚀 Training started...")
print("📊 Monitor: tensorboard --logdir=./tensorboard/")
if use_wandb:
    print(f"🌐 WandB: {wandb.run.get_url()}")

model.learn(
    total_timesteps=1_000_000,
    callback=CallbackList(callbacks),
    progress_bar=True
)

print("✅ Training completed!")

# 최종 테스트 (시각화)
print("\n🎬 Testing best model with visualization...")
model = PPO.load("./logs/best_model")
test_env = gym.make('myoLegWalk-v0')
test_env.mujoco_render_frames = True

for episode in range(3):
    obs, info = test_env.reset()
    episode_reward = 0
    done = False
    
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = test_env.step(action)
        done = terminated or truncated
        episode_reward += reward
        test_env.mj_render()
    
    print(f"Test Episode {episode + 1}: Reward = {episode_reward:.2f}")

test_env.close()
```

---

## 🖥️ 터미널 명령어

### TensorBoard 실행
```bash
conda activate myosuite
tensorboard --logdir=./tensorboard/
# 브라우저에서 http://localhost:6006 접속
```

### 저장된 비디오 재생
```bash
# Windows
start ./videos/step_50000.mp4

# 또는 Python으로
python -c "import os; os.system('start videos/step_50000.mp4')"
```

---

## ⚙️ 성능 최적화 팁

### 1. 렌더링 빈도 조절
```python
# 매 N 스텝마다만 렌더링
if self.n_calls % 100 == 0:
    env.mj_render()
```

### 2. 해상도 낮추기
```python
# 비디오 저장 시
frame = env.sim.renderer.render_offscreen(
    width=320,   # 640 → 320
    height=240   # 480 → 240
)
```

### 3. 병렬 학습 + 순차 시각화
```python
# 학습은 병렬로 (빠름)
from stable_baselines3.common.vec_env import SubprocVecEnv
train_env = SubprocVecEnv([make_env for _ in range(4)])

# 시각화는 단일 환경 (느림)
eval_env = DummyVecEnv([make_env])
```

---

## 📝 요약

| 방법 | 장점 | 단점 | 추천 시나리오 |
|------|------|------|--------------|
| **EvalCallback** | 학습 영향 없음 | 주기적으로만 확인 | ✅ 실용적, 추천! |
| **실시간 렌더링** | 모든 스텝 확인 | 매우 느림 | 디버깅 |
| **체크포인트 저장** | 유연함 | 수동 작업 필요 | 실험 비교 |
| **비디오 저장** | 빠름, 기록 남음 | 즉시 확인 불가 | 논문/발표 |
| **WandB/TensorBoard** | 원격 모니터링 | 설정 필요 | 여러 실험 관리 |

**최고의 조합**: EvalCallback + CheckpointCallback + TensorBoard 🎯

준비 완료! 어떤 방법으로 시작하시겠습니까?
