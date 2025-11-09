# 🎬 MyoSuite 시각화 빠른 시작 가이드

## 1️⃣ 패키지 설치

```bash
conda activate myosuite
pip install stable-baselines3 tensorboard
```

## 2️⃣ 간단한 시각화 테스트

### 방법 A: 기존 환경 바로 시각화

```bash
conda activate myosuite
python -c "
from myosuite.utils import gym
import time

env = gym.make('myoLegWalk-v0')
env.mujoco_render_frames = True

for episode in range(3):
    obs, info = env.reset()
    done = False
    while not done:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        env.mj_render()
        time.sleep(0.01)

env.close()
"
```

### 방법 B: 데모 스크립트 실행

```bash
conda activate myosuite
python train_with_visualization.py
```

이 스크립트는:
- ✅ PPO 학습 시작
- ✅ 50,000 스텝마다 화면에 시뮬레이션 표시
- ✅ 자동으로 모델 저장
- ✅ TensorBoard 로그 생성

## 3️⃣ TensorBoard로 학습 모니터링

```bash
# 새 터미널 열기
conda activate myosuite
tensorboard --logdir=./tensorboard/
```

그리고 브라우저에서: http://localhost:6006

## 4️⃣ 저장된 모델 시각화

```bash
conda activate myosuite
python -c "
from stable_baselines3 import PPO
from myosuite.utils import gym
import time

# 모델 로드
model = PPO.load('./logs/best_model/best_model')

# 환경 생성
env = gym.make('myoLegWalk-v0')
env.mujoco_render_frames = True

# 테스트
for ep in range(3):
    obs, info = env.reset()
    done = False
    reward_sum = 0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        reward_sum += reward
        env.mj_render()
        time.sleep(0.01)
    print(f'Episode {ep+1}: Reward = {reward_sum:.2f}')

env.close()
"
```

## 5️⃣ 커스텀 환경에 시각화 추가

```python
# your_training.py
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from myosuite.utils import gym

# 환경 생성
train_env = gym.make('YourCustomEnv-v0')
eval_env = gym.make('YourCustomEnv-v0')

# 시각화 콜백
eval_callback = EvalCallback(
    eval_env,
    eval_freq=10000,  # 10k 스텝마다
    n_eval_episodes=3,
    render=False,  # True하면 평가 중 렌더링
    verbose=1
)

# 모델 학습
model = PPO('MlpPolicy', train_env, verbose=1)
model.learn(total_timesteps=100000, callback=eval_callback)

# 최종 시각화
eval_env.mujoco_render_frames = True
obs = eval_env.reset()
for _ in range(1000):
    action, _ = model.predict(obs)
    obs, reward, done, info = eval_env.step(action)
    eval_env.mj_render()
    if done:
        obs = eval_env.reset()
```

## 🔧 문제 해결

### 렌더링이 안 보여요
```python
# 확인 1: mujoco_render_frames 활성화
env.mujoco_render_frames = True

# 확인 2: mj_render() 명시적 호출
env.mj_render()

# 확인 3: 윈도우 환경 확인 (Windows는 잘 작동함)
```

### 학습이 너무 느려요
```python
# 학습 중엔 렌더링 끄기
env.mujoco_render_frames = False

# 주기적으로만 시각화 (EvalCallback 사용)
eval_callback = EvalCallback(eval_env, eval_freq=50000)
model.learn(callback=eval_callback)
```

### 비디오로 저장하고 싶어요
```python
import skvideo.io
import numpy as np

frames = []
for _ in range(500):
    frame = env.sim.renderer.render_offscreen(width=640, height=480)
    frames.append(frame)
    env.step(action)

skvideo.io.vwrite('video.mp4', np.array(frames))
```

## 📊 주요 설정

| 설정 | 설명 | 기본값 |
|------|------|--------|
| `mujoco_render_frames` | 실시간 렌더링 ON/OFF | False |
| `eval_freq` | 평가 주기 (스텝) | 10000 |
| `n_eval_episodes` | 평가 에피소드 수 | 5 |
| `render` | 평가 시 렌더링 | False |

## ✨ 팁

1. **개발 단계**: 렌더링 ON, 적은 timesteps
2. **학습 단계**: 렌더링 OFF, EvalCallback 사용
3. **테스트 단계**: 저장된 모델 + 렌더링 ON

---

**더 자세한 내용은 `VISUALIZATION_GUIDE.md` 참고!**
