#!/usr/bin/env python3
"""
Lower Limb Walking Policy Training with Visualization
======================================================
보행 궤적 추적 정책을 PPO로 학습하고 주기적으로 시각화합니다.

사용법:
    # 기본 학습
    python train_walking_policy.py --reference results/trial_01_ref.npz --timesteps 1000000
    
    # 시각화 주기 조절
    python train_walking_policy.py --reference results/trial_01_ref.npz --eval-freq 10000
    
    # 체크포인트에서 재개
    python train_walking_policy.py --resume results/checkpoints/rl_model_100000_steps.zip
"""

import argparse
import os
import sys
from datetime import datetime

import numpy as np
import gymnasium as gym

# Stable Baselines3
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    EvalCallback, CheckpointCallback, CallbackList
)
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
from stable_baselines3.common.monitor import Monitor

# MyoSuite
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from myosuite.utils import gym as myogym
from exolab.leg_walking_env import register_leg_walking_envs, LegWalkingTrackingEnv


class VideoRecorderCallback:
    """주기적으로 비디오 저장하는 콜백"""
    
    def __init__(self, eval_env, video_folder, record_freq=50000, video_length=500):
        self.eval_env = eval_env
        self.video_folder = video_folder
        self.record_freq = record_freq
        self.video_length = video_length
        self.n_calls = 0
        
        os.makedirs(video_folder, exist_ok=True)
    
    def __call__(self, locals_, globals_):
        self.n_calls += 1
        
        if self.n_calls % self.record_freq == 0:
            print(f"\n📹 비디오 녹화 중... (Step {self.n_calls})")
            self._record_video()
        
        return True
    
    def _record_video(self):
        """비디오 녹화"""
        try:
            import skvideo.io
        except ImportError:
            print("⚠️  skvideo가 설치되지 않아 비디오 녹화를 건너뜁니다.")
            return
        
        frames = []
        obs, info = self.eval_env.reset()
        
        for _ in range(self.video_length):
            # Render
            try:
                frame = self.eval_env.sim.renderer.render_offscreen(
                    width=640, height=480, camera_id=-1
                )
                frames.append(frame)
            except:
                pass
            
            # Step
            action, _ = self.eval_env.action_space.sample(), None
            obs, reward, terminated, truncated, info = self.eval_env.step(action)
            
            if terminated or truncated:
                break
        
        if len(frames) > 0:
            video_path = os.path.join(
                self.video_folder,
                f'training_step_{self.n_calls}.mp4'
            )
            skvideo.io.vwrite(video_path, np.array(frames))
            print(f"✅ 비디오 저장: {video_path}")


def make_env(reference_motion_path, model_path=None, rank=0, seed=0):
    """환경 생성 함수"""
    def _init():
        if model_path is None:
            # 기본 MyoLegs 모델
            default_model = os.path.join(
                os.path.dirname(__file__),
                '../myosuite/simhive/myo_sim/leg/myolegs.xml'
            )
        else:
            default_model = model_path
        
        env = LegWalkingTrackingEnv(
            model_path=default_model,
            reference_motion_path=reference_motion_path,
            seed=seed + rank
        )
        env = Monitor(env)
        return env
    
    return _init


def train(args):
    """메인 학습 함수"""
    
    print("\n" + "="*60)
    print("🚀 Lower Limb Walking Policy Training")
    print("="*60 + "\n")
    
    # 결과 디렉토리 생성
    results_dir = os.path.join(os.path.dirname(__file__), 'results')
    checkpoint_dir = os.path.join(results_dir, 'checkpoints')
    video_dir = os.path.join(results_dir, 'videos')
    log_dir = os.path.join(results_dir, 'logs')
    
    for d in [results_dir, checkpoint_dir, video_dir, log_dir]:
        os.makedirs(d, exist_ok=True)
    
    print(f"📁 결과 디렉토리: {results_dir}")
    print(f"   - Checkpoints: {checkpoint_dir}")
    print(f"   - Videos: {video_dir}")
    print(f"   - Logs: {log_dir}\n")
    
    # Reference motion 경로
    reference_path = args.reference
    if not os.path.isabs(reference_path):
        reference_path = os.path.join(os.path.dirname(__file__), reference_path)
    
    if not os.path.exists(reference_path):
        print(f"❌ Reference motion 파일을 찾을 수 없습니다: {reference_path}")
        sys.exit(1)
    
    print(f"📂 Reference motion: {reference_path}")
    
    # 환경 등록 (필요시)
    # register_leg_walking_envs()
    
    # 학습 환경 생성
    print("\n🏗️  환경 생성 중...")
    n_envs = args.n_envs
    env = DummyVecEnv([make_env(reference_path, rank=i, seed=args.seed) for i in range(n_envs)])
    env = VecMonitor(env, log_dir)
    
    # 평가 환경 (단일)
    eval_env = DummyVecEnv([make_env(reference_path, rank=100, seed=args.seed)])
    
    print(f"✅ 환경 생성 완료 (n_envs={n_envs})")
    
    # 모델 생성 또는 로드
    if args.resume:
        print(f"\n📥 체크포인트에서 재개: {args.resume}")
        model = PPO.load(args.resume, env=env)
    else:
        print("\n🧠 새 PPO 모델 생성 중...")
        model = PPO(
            'MlpPolicy',
            env,
            learning_rate=args.lr,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip_range=args.clip_range,
            verbose=1,
            tensorboard_log=log_dir,
            device=args.device
        )
        print("✅ 모델 생성 완료")
    
    # Callbacks
    print("\n🔧 Callbacks 설정 중...")
    callbacks = []
    
    # 1. Checkpoint callback
    checkpoint_callback = CheckpointCallback(
        save_freq=args.save_freq,
        save_path=checkpoint_dir,
        name_prefix='rl_model',
        save_replay_buffer=False,
        save_vecnormalize=True,
    )
    callbacks.append(checkpoint_callback)
    print(f"  ✅ CheckpointCallback (save_freq={args.save_freq})")
    
    # 2. Eval callback
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=checkpoint_dir,
        log_path=log_dir,
        eval_freq=args.eval_freq,
        n_eval_episodes=args.n_eval_episodes,
        deterministic=True,
        render=False,
    )
    callbacks.append(eval_callback)
    print(f"  ✅ EvalCallback (eval_freq={args.eval_freq}, n_eval_episodes={args.n_eval_episodes})")
    
    callback_list = CallbackList(callbacks)
    
    # 학습 시작
    print(f"\n{'='*60}")
    print(f"🎓 학습 시작!")
    print(f"{'='*60}")
    print(f"  - Total timesteps: {args.timesteps:,}")
    print(f"  - Learning rate: {args.lr}")
    print(f"  - Batch size: {args.batch_size}")
    print(f"  - Device: {args.device}")
    print(f"{'='*60}\n")
    
    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=callback_list,
            progress_bar=True
        )
        
        print(f"\n{'='*60}")
        print("✅ 학습 완료!")
        print(f"{'='*60}\n")
        
        # 최종 모델 저장
        final_model_path = os.path.join(results_dir, 'final_model.zip')
        model.save(final_model_path)
        print(f"💾 최종 모델 저장: {final_model_path}")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  학습 중단됨 (Ctrl+C)")
        interrupted_model_path = os.path.join(results_dir, 'interrupted_model.zip')
        model.save(interrupted_model_path)
        print(f"💾 중단된 모델 저장: {interrupted_model_path}")
    
    finally:
        env.close()
        eval_env.close()
    
    print(f"\n🎉 완료!")


def main():
    parser = argparse.ArgumentParser(description='Lower Limb Walking Policy Training')
    
    # 데이터
    parser.add_argument('--reference', '-r', required=True, 
                        help='Reference motion .npz 파일 경로')
    parser.add_argument('--model-path', default=None,
                        help='MuJoCo XML 모델 경로 (기본: myolegs.xml)')
    
    # 학습 설정
    parser.add_argument('--timesteps', '-t', type=int, default=1_000_000,
                        help='Total timesteps (기본: 1,000,000)')
    parser.add_argument('--n-envs', type=int, default=4,
                        help='병렬 환경 개수 (기본: 4)')
    parser.add_argument('--seed', type=int, default=0,
                        help='Random seed')
    
    # PPO 하이퍼파라미터
    parser.add_argument('--lr', type=float, default=3e-4,
                        help='Learning rate (기본: 3e-4)')
    parser.add_argument('--n-steps', type=int, default=2048,
                        help='Steps per update (기본: 2048)')
    parser.add_argument('--batch-size', type=int, default=64,
                        help='Batch size (기본: 64)')
    parser.add_argument('--n-epochs', type=int, default=10,
                        help='Optimization epochs (기본: 10)')
    parser.add_argument('--gamma', type=float, default=0.99,
                        help='Discount factor (기본: 0.99)')
    parser.add_argument('--gae-lambda', type=float, default=0.95,
                        help='GAE lambda (기본: 0.95)')
    parser.add_argument('--clip-range', type=float, default=0.2,
                        help='Clip range (기본: 0.2)')
    
    # Callbacks
    parser.add_argument('--save-freq', type=int, default=50000,
                        help='체크포인트 저장 주기 (기본: 50,000)')
    parser.add_argument('--eval-freq', type=int, default=10000,
                        help='평가 주기 (기본: 10,000)')
    parser.add_argument('--n-eval-episodes', type=int, default=5,
                        help='평가 에피소드 수 (기본: 5)')
    
    # 기타
    parser.add_argument('--device', default='auto',
                        help='PyTorch device (auto, cpu, cuda)')
    parser.add_argument('--resume', default=None,
                        help='체크포인트 경로 (재개)')
    
    args = parser.parse_args()
    
    train(args)


if __name__ == '__main__':
    main()
