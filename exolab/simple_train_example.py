#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
간단한 보행 정책 학습 예제
==========================
변환된 LD_gdp 데이터로 MyoLegs 환경에서 PPO 학습

사용법:
    python simple_train_example.py
"""

import os
import sys
import numpy as np

# Windows console UTF-8 설정
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

# Add myosuite to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

# MyoSuite를 먼저 import (환경 등록)
import myosuite

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback

def main():
    print("\n" + "="*60)
    print("🚀 간단한 MyoLegs 보행 정책 학습 예제")
    print("="*60 + "\n")
    
    # 1. Reference motion 경로
    reference_path = os.path.join(
        os.path.dirname(__file__),
        "results/trial_01_ref.npz"
    )
    
    if not os.path.exists(reference_path):
        print(f"❌ Reference motion 파일을 찾을 수 없습니다: {reference_path}")
        print("\n먼저 데이터를 변환하세요:")
        print('  python exolab/convert_ld_gdp.py \\')
        print('    --input "opensim data/LD_gdp/S004/level_12mps/trial_01.npz" \\')
        print('    --output "exolab/results/trial_01_ref.npz"')
        sys.exit(1)
    
    print(f"✅ Reference motion 로드: {reference_path}")
    
    # Reference 데이터 간단히 확인
    ref_data = np.load(reference_path)
    print(f"   - 시간: {ref_data['time'][0]:.2f}s ~ {ref_data['time'][-1]:.2f}s")
    print(f"   - DOF: {ref_data['robot'].shape[1]}")
    print(f"   - 타임스텝: {len(ref_data['time'])}")
    
    # 2. MyoLegs 환경 사용 (기본 MyoSuite 환경)
    env_name = "myoLegWalk-v0"  # 정확한 환경 이름
    
    print(f"\n🏗️  환경 생성: {env_name}")
    
    try:
        # 단일 환경으로 테스트
        env = gym.make(env_name)
        print(f"✅ 환경 생성 성공!")
        print(f"   - Observation space: {env.observation_space}")
        print(f"   - Action space: {env.action_space}")
        
        # 간단한 테스트
        print(f"\n🧪 환경 테스트 중...")
        obs, info = env.reset()
        for i in range(5):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            print(f"  Step {i+1}: reward={reward:.3f}, done={terminated or truncated}")
            if terminated or truncated:
                break
        
        env.close()
        print("✅ 환경 테스트 완료!\n")
        
    except Exception as e:
        print(f"❌ 환경 생성 실패: {e}")
        print("\n사용 가능한 MyoSuite 환경 목록:")
        from myosuite.utils import gym as myogym
        envs = myogym.envs.registry.keys()
        leg_envs = [e for e in envs if 'leg' in e.lower() or 'walk' in e.lower()]
        for e in leg_envs:
            print(f"  - {e}")
        sys.exit(1)
    
    # 3. 학습 설정
    print("="*60)
    print("🎓 PPO 학습 시작")
    print("="*60)
    
    results_dir = os.path.join(os.path.dirname(__file__), 'results')
    checkpoint_dir = os.path.join(results_dir, 'checkpoints')
    log_dir = os.path.join(results_dir, 'logs')
    
    for d in [checkpoint_dir, log_dir]:
        os.makedirs(d, exist_ok=True)
    
    # 병렬 환경 생성
    n_envs = 4
    print(f"\n📦 병렬 환경 생성 (n={n_envs})...")
    vec_env = make_vec_env(env_name, n_envs=n_envs, seed=0)
    
    # 평가 환경
    eval_env = gym.make(env_name)
    
    # GPU 확인
    import torch
    if torch.cuda.is_available():
        device = 'cuda'
        print(f"✅ GPU 사용 가능: {torch.cuda.get_device_name(0)}")
        print(f"   - GPU 메모리: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        device = 'cpu'
        print("⚠️  GPU를 사용할 수 없습니다. CPU로 학습합니다.")
    
    # PPO 모델
    print(f"\n🧠 PPO 모델 생성 (device={device})...")
    model = PPO(
        'MlpPolicy',
        vec_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        verbose=1,
        tensorboard_log=log_dir,
        device=device
    )
    
    print("✅ 모델 생성 완료\n")
    
    # Callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=10000,
        save_path=checkpoint_dir,
        name_prefix='myolegs_model',
    )
    
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=checkpoint_dir,
        log_path=log_dir,
        eval_freq=5000,
        n_eval_episodes=3,
        deterministic=True,
    )
    
    # 학습
    total_timesteps = 100000  # 빠른 테스트용
    
    print(f"{'='*60}")
    print(f"🏃 학습 중... (timesteps={total_timesteps:,})")
    print(f"{'='*60}\n")
    print("💡 TensorBoard 모니터링:")
    print(f"   tensorboard --logdir {log_dir}")
    print(f"   http://localhost:6006\n")
    print("="*60 + "\n")
    
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=[checkpoint_callback, eval_callback],
            progress_bar=True
        )
        
        # 최종 모델 저장
        final_path = os.path.join(results_dir, 'final_model.zip')
        model.save(final_path)
        
        print(f"\n{'='*60}")
        print("✅ 학습 완료!")
        print(f"{'='*60}\n")
        print(f"💾 모델 저장: {final_path}")
        print(f"📊 로그: {log_dir}")
        print(f"📂 체크포인트: {checkpoint_dir}")
        
        print("\n다음 단계:")
        print("  1. TensorBoard로 학습 확인:")
        print(f"     tensorboard --logdir {log_dir}")
        print("\n  2. 정책 시각화:")
        print(f"     python exolab/visualize_policy.py --model {final_path}")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  학습 중단 (Ctrl+C)")
        interrupted_path = os.path.join(results_dir, 'interrupted_model.zip')
        model.save(interrupted_path)
        print(f"💾 중단된 모델 저장: {interrupted_path}")
    
    finally:
        vec_env.close()
        eval_env.close()
    
    print(f"\n🎉 완료!\n")


if __name__ == '__main__':
    main()
