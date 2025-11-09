#!/usr/bin/env python3
"""
Trained Policy Visualization
=============================
학습된 정책을 시뮬레이터에서 시각화하고 비디오로 저장합니다.

사용법:
    # 실시간 시각화
    python visualize_policy.py --model results/final_model.zip --reference results/trial_01_ref.npz
    
    # 비디오 저장
    python visualize_policy.py --model results/final_model.zip --reference results/trial_01_ref.npz --save-video
    
    # 여러 에피소드
    python visualize_policy.py --model results/final_model.zip --reference results/trial_01_ref.npz --episodes 5
"""

import argparse
import os
import sys

import numpy as np

# Stable Baselines3
from stable_baselines3 import PPO

# MyoSuite
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from exolab.leg_walking_env import LegWalkingTrackingEnv


def visualize(args):
    """메인 시각화 함수"""
    
    print("\n" + "="*60)
    print("🎬 Trained Policy Visualization")
    print("="*60 + "\n")
    
    # 모델 로드
    if not os.path.exists(args.model):
        print(f"❌ 모델 파일을 찾을 수 없습니다: {args.model}")
        sys.exit(1)
    
    print(f"📥 모델 로드 중: {args.model}")
    model = PPO.load(args.model)
    print("✅ 모델 로드 완료\n")
    
    # Reference motion 경로
    reference_path = args.reference
    if not os.path.isabs(reference_path):
        reference_path = os.path.join(os.path.dirname(__file__), reference_path)
    
    if not os.path.exists(reference_path):
        print(f"❌ Reference motion 파일을 찾을 수 없습니다: {reference_path}")
        sys.exit(1)
    
    print(f"📂 Reference motion: {reference_path}\n")
    
    # 환경 생성
    if args.model_path is None:
        default_model = os.path.join(
            os.path.dirname(__file__),
            '../myosuite/simhive/myo_sim/leg/myolegs.xml'
        )
    else:
        default_model = args.model_path
    
    env = LegWalkingTrackingEnv(
        model_path=default_model,
        reference_motion_path=reference_path
    )
    
    print(f"🏗️  환경 생성 완료")
    print(f"  - Model: {default_model}")
    print(f"  - Action dim: {env.action_space.shape[0]}")
    print(f"  - Obs dim: {env.observation_space.shape[0]}\n")
    
    # 비디오 설정
    if args.save_video:
        try:
            import skvideo.io
            video_dir = os.path.join(os.path.dirname(__file__), 'results', 'videos')
            os.makedirs(video_dir, exist_ok=True)
            print(f"📹 비디오 저장 활성화")
            print(f"  - 저장 경로: {video_dir}\n")
        except ImportError:
            print("⚠️  skvideo가 설치되지 않아 비디오 저장을 건너뜁니다.")
            args.save_video = False
    
    # 에피소드 실행
    print(f"{'='*60}")
    print(f"🎮 {args.episodes} 에피소드 실행")
    print(f"{'='*60}\n")
    
    all_rewards = []
    all_lengths = []
    
    for ep in range(args.episodes):
        print(f"\n📍 Episode {ep+1}/{args.episodes}")
        print("-" * 40)
        
        frames = []
        obs, info = env.reset()
        episode_reward = 0
        episode_length = 0
        done = False
        
        while not done:
            # 정책 실행
            action, _states = model.predict(obs, deterministic=args.deterministic)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            episode_reward += reward
            episode_length += 1
            
            # 렌더링
            if args.render or args.save_video:
                try:
                    frame = env.sim.renderer.render_offscreen(
                        width=args.width,
                        height=args.height,
                        camera_id=args.camera_id
                    )
                    frames.append(frame)
                    
                    if args.render and episode_length % 2 == 0:  # 프레임 스킵
                        import cv2
                        cv2.imshow('Policy Visualization', frame[..., ::-1])
                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            done = True
                except Exception as e:
                    print(f"⚠️  렌더링 오류: {e}")
                    break
        
        all_rewards.append(episode_reward)
        all_lengths.append(episode_length)
        
        print(f"  ✅ Reward: {episode_reward:.2f}")
        print(f"  ✅ Length: {episode_length} steps")
        
        # 비디오 저장
        if args.save_video and len(frames) > 0:
            import skvideo.io
            video_path = os.path.join(
                video_dir,
                f'episode_{ep+1:03d}_reward_{episode_reward:.1f}.mp4'
            )
            skvideo.io.vwrite(video_path, np.array(frames))
            print(f"  💾 비디오 저장: {video_path}")
    
    # 통계 출력
    print(f"\n{'='*60}")
    print("📊 통계")
    print(f"{'='*60}")
    print(f"  평균 Reward: {np.mean(all_rewards):.2f} ± {np.std(all_rewards):.2f}")
    print(f"  평균 Length: {np.mean(all_lengths):.1f} ± {np.std(all_lengths):.1f}")
    print(f"  최대 Reward: {np.max(all_rewards):.2f}")
    print(f"  최소 Reward: {np.min(all_rewards):.2f}")
    print(f"{'='*60}\n")
    
    env.close()
    
    if args.render:
        try:
            import cv2
            cv2.destroyAllWindows()
        except:
            pass
    
    print("🎉 완료!")


def main():
    parser = argparse.ArgumentParser(description='Trained Policy Visualization')
    
    # 필수 인자
    parser.add_argument('--model', '-m', required=True,
                        help='학습된 모델 경로 (.zip)')
    parser.add_argument('--reference', '-r', required=True,
                        help='Reference motion .npz 파일 경로')
    parser.add_argument('--model-path', default=None,
                        help='MuJoCo XML 모델 경로 (기본: myolegs.xml)')
    
    # 실행 설정
    parser.add_argument('--episodes', '-e', type=int, default=1,
                        help='실행할 에피소드 수 (기본: 1)')
    parser.add_argument('--deterministic', action='store_true',
                        help='결정적 정책 사용 (기본: False)')
    
    # 렌더링 설정
    parser.add_argument('--render', action='store_true',
                        help='실시간 렌더링 활성화')
    parser.add_argument('--save-video', action='store_true',
                        help='비디오 저장 활성화')
    parser.add_argument('--width', type=int, default=640,
                        help='렌더링 너비 (기본: 640)')
    parser.add_argument('--height', type=int, default=480,
                        help='렌더링 높이 (기본: 480)')
    parser.add_argument('--camera-id', type=int, default=-1,
                        help='카메라 ID (기본: -1, 추적 카메라)')
    
    args = parser.parse_args()
    
    visualize(args)


if __name__ == '__main__':
    main()
