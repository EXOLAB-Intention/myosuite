"""
MyoSuite 시각화 데모 스크립트
학습 중 주기적으로 시뮬레이션을 시각화합니다.
"""

import os
import time
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import (
    EvalCallback, CheckpointCallback, BaseCallback, CallbackList
)
from myosuite.utils import gym


class VisualizeCallback(BaseCallback):
    """
    학습 중 주기적으로 시뮬레이션을 화면에 표시하는 콜백
    """
    def __init__(self, eval_env, visualize_freq=50000, n_episodes=3, verbose=1):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.visualize_freq = visualize_freq
        self.n_episodes = n_episodes
    
    def _on_step(self) -> bool:
        # 일정 주기마다 시각화
        if self.n_calls % self.visualize_freq == 0 and self.n_calls > 0:
            self.visualize_policy()
        return True
    
    def visualize_policy(self):
        """현재 정책을 시각화"""
        print(f"\n{'='*60}")
        print(f"🎬 Visualizing policy at step {self.n_calls}")
        print(f"{'='*60}\n")
        
        # 렌더링 활성화
        self.eval_env.envs[0].mujoco_render_frames = True
        
        for episode in range(self.n_episodes):
            obs = self.eval_env.reset()
            episode_reward = 0
            done = False
            steps = 0
            
            while not done and steps < 500:  # 최대 500 스텝
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, done, info = self.eval_env.step(action)
                episode_reward += reward[0]
                steps += 1
                
                # 렌더링
                self.eval_env.envs[0].mj_render()
                time.sleep(0.01)  # 속도 조절 (필요시)
            
            print(f"  Episode {episode + 1}/{self.n_episodes}: "
                  f"Reward = {episode_reward:.2f}, Steps = {steps}")
        
        # 렌더링 비활성화 (학습 속도 유지)
        self.eval_env.envs[0].mujoco_render_frames = False
        
        print(f"\n{'='*60}\n")


def main():
    """메인 학습 루프"""
    
    # ========================================
    # 1. 환경 설정
    # ========================================
    print("🏗️  Creating environments...")
    
    ENV_NAME = 'myoLegWalk-v0'  # 또는 사용할 환경 이름
    
    def make_train_env():
        env = gym.make(ENV_NAME)
        return env
    
    def make_eval_env():
        env = gym.make(ENV_NAME)
        return env
    
    # 학습 환경 (벡터화)
    train_env = DummyVecEnv([make_train_env])
    
    # 평가 환경 (시각화용)
    eval_env = DummyVecEnv([make_eval_env])
    
    # ========================================
    # 2. 출력 디렉토리 생성
    # ========================================
    os.makedirs('./logs', exist_ok=True)
    os.makedirs('./checkpoints', exist_ok=True)
    os.makedirs('./tensorboard', exist_ok=True)
    
    # ========================================
    # 3. 콜백 설정
    # ========================================
    print("⚙️  Setting up callbacks...")
    
    callbacks = []
    
    # 3-1. Checkpoint 콜백 (모델 주기적 저장)
    checkpoint_callback = CheckpointCallback(
        save_freq=50000,
        save_path='./checkpoints/',
        name_prefix='myosuite_model',
        verbose=1
    )
    callbacks.append(checkpoint_callback)
    
    # 3-2. Evaluation 콜백 (성능 평가)
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path='./logs/best_model',
        log_path='./logs/results',
        eval_freq=10000,
        n_eval_episodes=5,
        deterministic=True,
        render=False,  # 여기선 렌더링 안 함
        verbose=1
    )
    callbacks.append(eval_callback)
    
    # 3-3. Visualization 콜백 (시각화) ⭐
    visualize_callback = VisualizeCallback(
        eval_env=eval_env,
        visualize_freq=50000,  # 50,000 스텝마다 시각화
        n_episodes=2,          # 2 에피소드 시각화
        verbose=1
    )
    callbacks.append(visualize_callback)
    
    # ========================================
    # 4. PPO 모델 생성
    # ========================================
    print("🤖 Creating PPO model...")
    
    model = PPO(
        'MlpPolicy',
        train_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        verbose=1,
        tensorboard_log='./tensorboard/'
    )
    
    # ========================================
    # 5. 학습 시작
    # ========================================
    print("\n" + "="*60)
    print("🚀 Starting training with periodic visualization!")
    print("="*60)
    print(f"📊 Monitor training: tensorboard --logdir=./tensorboard/")
    print(f"💾 Models saved to: ./checkpoints/")
    print(f"🎬 Visualization: Every 50,000 steps")
    print("="*60 + "\n")
    
    try:
        model.learn(
            total_timesteps=500000,  # 50만 스텝 (테스트용)
            callback=CallbackList(callbacks),
            progress_bar=True
        )
    except KeyboardInterrupt:
        print("\n⚠️  Training interrupted by user")
    
    # ========================================
    # 6. 최종 테스트 (시각화)
    # ========================================
    print("\n" + "="*60)
    print("🎬 Final Test with Visualization")
    print("="*60 + "\n")
    
    # 최고 성능 모델 로드
    try:
        model = PPO.load("./logs/best_model/best_model")
        print("✅ Loaded best model")
    except:
        print("⚠️  Best model not found, using current model")
    
    # 테스트 환경 생성 (렌더링 활성화)
    test_env = gym.make(ENV_NAME)
    test_env.mujoco_render_frames = True
    
    for episode in range(5):
        obs, info = test_env.reset()
        episode_reward = 0
        done = False
        steps = 0
        
        print(f"\n📹 Test Episode {episode + 1}/5:")
        
        while not done and steps < 1000:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = test_env.step(action)
            done = terminated or truncated
            episode_reward += reward
            steps += 1
            
            test_env.mj_render()
            time.sleep(0.01)
        
        print(f"   Reward: {episode_reward:.2f}, Steps: {steps}")
        
        if info.get('solved', False):
            print("   ✅ Task solved!")
        
        time.sleep(1)  # 에피소드 간 대기
    
    test_env.close()
    
    print("\n" + "="*60)
    print("✅ Training and visualization completed!")
    print("="*60)


if __name__ == "__main__":
    main()
