#!/usr/bin/env python3
"""
Quick Start Guide: OpenSim Data → MyoSuite RL
==============================================

이 스크립트는 전체 파이프라인을 단계별로 안내합니다.
"""

import os
import sys

def print_section(title):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}\n")


def main():
    print("\n" + "🚀 "*10)
    print("  OpenSim Walking Data → MyoSuite RL Pipeline")
    print("🚀 "*10 + "\n")
    
    # Step 1
    print_section("STEP 1: 데이터 검사")
    print("먼저 OpenSim 데이터 파일을 검사합니다.\n")
    print("📝 명령어:")
    print('    conda activate myosuite')
    print('    python inspect_data.py --file "../opensim data/LD_gdp/S004/level_08mps/trial_01.npz"\n')
    print("✅ 확인 사항:")
    print("   - 파일 형식 (NPZ/MOT/H5)")
    print("   - 관절 이름")
    print("   - 시간 범위")
    print("   - 데이터 shape\n")
    
    # Step 2
    print_section("STEP 2: 데이터 변환")
    print("OpenSim 데이터를 MyoSuite 형식으로 변환합니다.\n")
    print("📝 명령어:")
    print('    python convert_trajectory.py \\')
    print('        --input "../opensim data/LD_gdp/S004/level_08mps/trial_01.npz" \\')
    print('        --output "results/trial_01_ref.npz" \\')
    print('        --format npz\n')
    print("✅ 생성 파일:")
    print("   - results/trial_01_ref.npz  (MyoSuite reference motion)")
    print("   - results/conversion_info.json  (변환 정보)\n")
    
    # Step 3
    print_section("STEP 3: 강화학습 훈련")
    print("변환된 궤적을 추적하는 정책을 학습합니다.\n")
    print("📝 명령어 (기본):")
    print('    python train_walking_policy.py \\')
    print('        --reference results/trial_01_ref.npz \\')
    print('        --timesteps 1000000\n')
    print("📝 명령어 (빠른 테스트):")
    print('    python train_walking_policy.py \\')
    print('        --reference results/trial_01_ref.npz \\')
    print('        --timesteps 100000 \\')
    print('        --eval-freq 5000 \\')
    print('        --save-freq 10000\n')
    print("✅ 생성 파일:")
    print("   - results/checkpoints/rl_model_XXXXX_steps.zip")
    print("   - results/final_model.zip")
    print("   - results/logs/  (TensorBoard 로그)\n")
    print("💡 TensorBoard로 학습 모니터링:")
    print('    tensorboard --logdir results/logs\n')
    
    # Step 4
    print_section("STEP 4: 정책 시각화")
    print("학습된 정책을 시뮬레이터에서 확인합니다.\n")
    print("📝 명령어 (실시간):")
    print('    python visualize_policy.py \\')
    print('        --model results/final_model.zip \\')
    print('        --reference results/trial_01_ref.npz \\')
    print('        --render \\')
    print('        --episodes 3\n')
    print("📝 명령어 (비디오 저장):")
    print('    python visualize_policy.py \\')
    print('        --model results/final_model.zip \\')
    print('        --reference results/trial_01_ref.npz \\')
    print('        --save-video \\')
    print('        --episodes 5\n')
    print("✅ 생성 파일:")
    print("   - results/videos/episode_001_reward_XXX.mp4\n")
    
    # 추가 정보
    print_section("📚 추가 정보")
    print("1. 하이퍼파라미터 튜닝:")
    print("   python train_walking_policy.py --help\n")
    print("2. 체크포인트에서 재개:")
    print("   python train_walking_policy.py --resume results/checkpoints/rl_model_500000_steps.zip\n")
    print("3. 병렬 환경 개수 조절:")
    print("   python train_walking_policy.py --n-envs 8  # CPU 코어 수에 맞춰 조절\n")
    print("4. GPU 사용:")
    print("   python train_walking_policy.py --device cuda\n")
    
    print_section("⚠️  문제 해결")
    print("- Import 에러 발생 시:")
    print("    conda activate myosuite")
    print("    pip install stable-baselines3 scikit-video opencv-python\n")
    print("- 렌더링 오류 시:")
    print("    환경 변수 설정: MUJOCO_GL=osmesa 또는 egl\n")
    print("- 메모리 부족 시:")
    print("    --n-envs 값을 줄이거나 --batch-size를 줄이세요\n")
    
    print_section("🎉 완료!")
    print("더 자세한 정보는 각 스크립트의 --help 옵션을 확인하세요.\n")
    print("📖 참고 문서:")
    print("   - DATA_COMPATIBILITY_ANALYSIS.md")
    print("   - exolab/README.md\n")


if __name__ == '__main__':
    main()
