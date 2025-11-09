#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MyoLegs 보행 궤적 추적 정책 학습 (GPU 지원)
==========================================
실제 OpenSim 데이터로 근육 활성화 패턴을 학습합니다.
"""

import os
import sys

# Windows console UTF-8 설정
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

import numpy as np
import myosuite
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
import torch

def main():
    print("\n" + "="*60)
    print("MyoLegs 보행 정책 학습 (GPU)")
    print("="*60 + "\n")
    
    # GPU 확인
    if torch.cuda.is_available():
        device = 'cuda'
        print(f"[GPU] {torch.cuda.get_device_name(0)}")
        print(f"      메모리: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB\n")
    else:
        device = 'cpu'
        print("[CPU] GPU를 사용할 수 없습니다.\n")
    
    # Reference motion 로드
    reference_path = os.path.join(os.path.dirname(__file__), "results/trial_01_ref.npz")
    
    if not os.path.exists(reference_path):
        print(f"[ERROR] Reference motion 파일이 없습니다: {reference_path}\n")
        print("먼저 데이터를 변환하세요:")
        print('  python exolab/convert_ld_gdp.py \\')
        print('    --input "opensim data/LD_gdp/S004/level_12mps/trial_01.npz" \\')
        print('    --output "exolab/results/trial_01_ref.npz"')
        sys.exit(1)
    
    ref_data = np.load(reference_path)
    print(f"[데이터] Reference motion 로드 완료")
    print(f"         시간: {ref_data['time'][0]:.1f}s ~ {ref_data['time'][-1]:.1f}s")
    print(f"         DOF: {ref_data['robot'].shape[1]}, 타임스텝: {len(ref_data['time'])}\n")
    
    # MyoLeg 환경 사용
    env_name = "myoLegWalk-v0"
    
    print(f"[환경] {env_name} 생성 중...")
    
    try:
        # 테스트
        test_env = gym.make(env_name)
        print(f"       생성 완료!")
        print(f"       Action dim: {test_env.action_space.shape[0]}")
        print(f"       Obs keys: {list(test_env.get_obs_dict(test_env.sim).keys())[:5]}...\n")
        
        # 간단한 테스트
        print("[테스트] 환경 동작 확인...")
        obs, info = test_env.reset()
        for i in range(3):
            action = test_env.action_space.sample()
            obs, reward, terminated, truncated, info = test_env.step(action)
            print(f"         Step {i+1}: reward={reward:.2f}")
        test_env.close()
        print("         완료!\n")
        
    except Exception as e:
        print(f"[ERROR] 환경 생성 실패: {e}")
        print("\nMyoSuite가 제대로 설치되지 않았을 수 있습니다.")
        print("설치 확인:")
        print("  pip install -e .")
        sys.exit(1)
    
    # 결과 디렉토리
    results_dir = os.path.join(os.path.dirname(__file__), 'results')
    checkpoint_dir = os.path.join(results_dir, 'checkpoints')
    log_dir = os.path.join(results_dir, 'logs')
    
    for d in [checkpoint_dir, log_dir]:
        os.makedirs(d, exist_ok=True)
    
    # 병렬 환경
    n_envs = 8 if device == 'cuda' else 4
    print(f"[환경] 병렬 환경 생성 (n={n_envs})...")
    vec_env = make_vec_env(env_name, n_envs=n_envs, seed=0)
    eval_env = gym.make(env_name)
    print("       완료!\n")
    
    # PPO 모델
    print(f"[모델] PPO 생성 (device={device})...")
    model = PPO(
        'MlpPolicy',
        vec_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=128 if device == 'cuda' else 64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        verbose=1,
        tensorboard_log=log_dir,
        device=device
    )
    print("       완료!\n")
    
    # Callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=25000,
        save_path=checkpoint_dir,
        name_prefix='myolegs_model',
    )
    
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=checkpoint_dir,
        log_path=log_dir,
        eval_freq=10000,
        n_eval_episodes=5,
        deterministic=True,
    )
    
    # 학습 설정
    total_timesteps = 500000  # 50만 스텝
    
    print("="*60)
    print(f"학습 시작 (timesteps={total_timesteps:,})")
    print("="*60)
    print(f"\n[TensorBoard] tensorboard --logdir {log_dir}")
    print(f"             http://localhost:6006\n")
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
        print("학습 완료!")
        print(f"{'='*60}\n")
        print(f"[모델] {final_path}")
        print(f"[로그] {log_dir}")
        print(f"[체크포인트] {checkpoint_dir}")
        
        print("\n다음 단계:")
        print(f"  tensorboard --logdir {log_dir}")
        print(f"  python exolab/visualize_policy.py --model {final_path}")
        
    except KeyboardInterrupt:
        print("\n\n[중단] Ctrl+C 감지")
        interrupted_path = os.path.join(results_dir, 'interrupted_model.zip')
        model.save(interrupted_path)
        print(f"[저장] {interrupted_path}")
    
    finally:
        vec_env.close()
        eval_env.close()
    
    print(f"\n완료!\n")


if __name__ == '__main__':
    main()
