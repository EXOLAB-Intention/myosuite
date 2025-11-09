#!/usr/bin/env python3
"""
OpenSim → MyoSuite 궤적 변환 스크립트
=====================================
OpenSim 데이터(.mot, .npz, .h5)를 MyoSuite ReferenceMotion 포맷으로 변환합니다.

사용법:
    python convert_trajectory.py --input ../opensim\ data/LD_gdp/S004/level_08mps/trial_01.npz --output results/trial_01_ref.npz
    python convert_trajectory.py --input walking.mot --output results/walking_ref.npz --mapping opensim_to_myosuite.json
"""

import argparse
import os
import sys
import json
import numpy as np
import pandas as pd


# 기본 관절 매핑 (OpenSim → MyoSuite)
DEFAULT_JOINT_MAPPING = {
    # Pelvis (6 DOF)
    'pelvis_tx': 0,
    'pelvis_ty': 1,
    'pelvis_tz': 2,
    'pelvis_tilt': 3,
    'pelvis_list': 4,
    'pelvis_rotation': 5,
    
    # Right leg
    'hip_flexion_r': 6,
    'hip_adduction_r': 7,
    'hip_rotation_r': 8,
    'knee_angle_r': 9,      # 부호 반전 필요!
    'ankle_angle_r': 10,
    
    # Left leg
    'hip_flexion_l': 11,
    'hip_adduction_l': 12,
    'hip_rotation_l': 13,
    'knee_angle_r': 14,     # 부호 반전 필요!
    'ankle_angle_l': 15,
}


def convert_mot_to_myosuite(mot_file, output_npz, joint_mapping=None):
    """
    MOT 파일을 MyoSuite reference .npz로 변환
    """
    print(f"\n{'='*60}")
    print(f"📂 MOT → MyoSuite NPZ 변환")
    print(f"{'='*60}\n")
    print(f"입력: {mot_file}")
    print(f"출력: {output_npz}")
    
    if joint_mapping is None:
        joint_mapping = DEFAULT_JOINT_MAPPING
    
    # MOT 파일 읽기
    skiprows = 0
    with open(mot_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip() == 'endheader':
                break
            skiprows += 1
    
    df = pd.read_csv(mot_file, sep='\t', skiprows=skiprows + 1)
    print(f"✅ MOT 파일 로드: {len(df)} 타임스텝, {len(df.columns)-1} 컬럼")
    
    # 시간 추출
    if 'time' not in df.columns:
        print("❌ 'time' 컬럼을 찾을 수 없습니다.")
        return False
    
    time = df['time'].values
    print(f"⏱️  시간 범위: {time[0]:.3f}s ~ {time[-1]:.3f}s (총 {time[-1]-time[0]:.2f}s)")
    
    # 관절 각도 매핑
    n_joints = max(joint_mapping.values()) + 1
    n_timesteps = len(time)
    robot = np.zeros((n_timesteps, n_joints))
    
    print(f"\n🔄 관절 매핑 중...")
    mapped_count = 0
    for opensim_name, myosuite_idx in joint_mapping.items():
        if opensim_name in df.columns:
            angle = df[opensim_name].values
            
            # Degree → Radian 변환
            angle_rad = np.deg2rad(angle)
            
            # Knee는 부호 반전
            if 'knee' in opensim_name.lower():
                angle_rad *= -1
                print(f"  ✅ {opensim_name} → Joint[{myosuite_idx}] (부호 반전, rad)")
            else:
                print(f"  ✅ {opensim_name} → Joint[{myosuite_idx}] (rad)")
            
            robot[:, myosuite_idx] = angle_rad
            mapped_count += 1
        else:
            print(f"  ⚠️  {opensim_name} 컬럼을 찾을 수 없습니다 (0으로 채움)")
    
    print(f"\n📊 매핑 완료: {mapped_count}/{len(joint_mapping)} 관절")
    
    # Velocity 계산 (수치 미분)
    dt = np.mean(np.diff(time))
    robot_vel = np.gradient(robot, dt, axis=0)
    print(f"📈 속도 계산 완료 (dt={dt:.4f}s)")
    
    # MyoSuite 포맷으로 저장
    reference_data = {
        'time': time,
        'robot': robot,
        'robot_vel': robot_vel,
        'robot_init': robot[0],
        'object': None,
        'object_init': None
    }
    
    # 출력 디렉토리 생성
    os.makedirs(os.path.dirname(output_npz) or '.', exist_ok=True)
    
    np.savez(output_npz, **reference_data)
    print(f"\n✅ 저장 완료: {output_npz}")
    print(f"   - Shape: {robot.shape}")
    print(f"   - 타임스텝: {n_timesteps}")
    print(f"   - 관절(DOF): {n_joints}")
    
    return True


def convert_npz_to_myosuite(npz_file, output_npz, joint_mapping=None):
    """
    OpenSim NPZ 파일을 MyoSuite reference .npz로 변환
    """
    print(f"\n{'='*60}")
    print(f"📂 NPZ → MyoSuite NPZ 변환")
    print(f"{'='*60}\n")
    print(f"입력: {npz_file}")
    print(f"출력: {output_npz}")
    
    # NPZ 파일 로드
    npz = np.load(npz_file, allow_pickle=True)
    print(f"✅ NPZ 파일 로드: 키 = {list(npz.keys())}")
    
    # 이미 MyoSuite 포맷인지 체크
    if 'time' in npz.keys() and 'robot' in npz.keys():
        print("✅ 이미 MyoSuite 포맷입니다. 그대로 복사합니다.")
        
        reference_data = {
            'time': npz['time'],
            'robot': npz['robot'],
            'robot_vel': npz.get('robot_vel', None),
            'robot_init': npz.get('robot_init', npz['robot'][0]),
            'object': npz.get('object', None),
            'object_init': npz.get('object_init', None)
        }
        
        # robot_vel이 없으면 계산
        if reference_data['robot_vel'] is None:
            time = reference_data['time']
            robot = reference_data['robot']
            dt = np.mean(np.diff(time))
            reference_data['robot_vel'] = np.gradient(robot, dt, axis=0)
            print(f"📈 속도 계산 완료 (dt={dt:.4f}s)")
        
        os.makedirs(os.path.dirname(output_npz) or '.', exist_ok=True)
        np.savez(output_npz, **reference_data)
        print(f"\n✅ 저장 완료: {output_npz}")
        return True
    
    # 커스텀 NPZ 포맷 처리 (예: ik_data 키)
    # 이 부분은 실제 데이터 구조에 따라 수정 필요
    print("⚠️  커스텀 NPZ 포맷 변환은 구현 필요합니다.")
    print("   inspect_data.py로 파일 구조를 먼저 확인하세요.")
    return False


def convert_h5_to_myosuite(h5_file, output_npz, ik_data_key='ik_data'):
    """
    H5 파일을 MyoSuite reference .npz로 변환
    """
    print(f"\n{'='*60}")
    print(f"📂 H5 → MyoSuite NPZ 변환")
    print(f"{'='*60}\n")
    print(f"입력: {h5_file}")
    print(f"출력: {output_npz}")
    
    try:
        import h5py
    except ImportError:
        print("❌ h5py 패키지가 필요합니다: pip install h5py")
        return False
    
    with h5py.File(h5_file, 'r') as f:
        print(f"✅ H5 파일 로드: 키 = {list(f.keys())}")
        
        # 시간 찾기
        if 'time' in f:
            time = f['time'][:]
        elif 'Mocap/time' in f:
            time = f['Mocap/time'][:]
        else:
            print("⚠️  'time' 키를 찾을 수 없습니다. 생성 중...")
            # IK 데이터에서 타임스텝 수 추정
            if ik_data_key in f:
                n_steps = len(f[ik_data_key][:])
                time = np.linspace(0, n_steps * 0.01, n_steps)  # 100Hz 가정
            else:
                print(f"❌ '{ik_data_key}' 키를 찾을 수 없습니다.")
                return False
        
        # IK 데이터
        if ik_data_key not in f:
            print(f"❌ '{ik_data_key}' 키를 찾을 수 없습니다.")
            return False
        
        robot = f[ik_data_key][:]
        print(f"📊 IK 데이터: shape={robot.shape}")
        
        # Velocity 계산
        dt = np.mean(np.diff(time)) if len(time) > 1 else 0.01
        robot_vel = np.gradient(robot, dt, axis=0)
        
        # 저장
        reference_data = {
            'time': time,
            'robot': robot,
            'robot_vel': robot_vel,
            'robot_init': robot[0],
            'object': None,
            'object_init': None
        }
        
        os.makedirs(os.path.dirname(output_npz) or '.', exist_ok=True)
        np.savez(output_npz, **reference_data)
        print(f"\n✅ 저장 완료: {output_npz}")
        print(f"   - Shape: {robot.shape}")
        print(f"   - 타임스텝: {len(time)}")
        return True


def main():
    parser = argparse.ArgumentParser(description='OpenSim 데이터를 MyoSuite 포맷으로 변환')
    parser.add_argument('--input', '-i', required=True, help='입력 파일 (.mot, .npz, .h5)')
    parser.add_argument('--output', '-o', required=True, help='출력 .npz 파일')
    parser.add_argument('--mapping', '-m', help='관절 매핑 JSON 파일 (선택)')
    parser.add_argument('--ik-key', default='ik_data', help='H5 파일의 IK 데이터 키 (기본: ik_data)')
    
    args = parser.parse_args()
    
    input_file = args.input
    output_file = args.output
    
    # 상대 경로를 절대 경로로 변환
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if not os.path.isabs(input_file):
        input_file = os.path.join(script_dir, input_file)
    if not os.path.isabs(output_file):
        output_file = os.path.join(script_dir, output_file)
    
    # 입력 파일 존재 확인
    if not os.path.exists(input_file):
        print(f"❌ 입력 파일을 찾을 수 없습니다: {input_file}")
        sys.exit(1)
    
    # 관절 매핑 로드 (선택)
    joint_mapping = None
    if args.mapping:
        with open(args.mapping, 'r') as f:
            joint_mapping = json.load(f)
        print(f"✅ 관절 매핑 로드: {args.mapping}")
    
    # 파일 형식에 따라 변환
    ext = os.path.splitext(input_file)[1].lower()
    
    if ext == '.mot':
        success = convert_mot_to_myosuite(input_file, output_file, joint_mapping)
    elif ext == '.npz':
        success = convert_npz_to_myosuite(input_file, output_file, joint_mapping)
    elif ext in ['.h5', '.hdf5']:
        success = convert_h5_to_myosuite(input_file, output_file, args.ik_key)
    else:
        print(f"❌ 지원하지 않는 파일 형식: {ext}")
        print(f"   지원 형식: .mot, .npz, .h5")
        sys.exit(1)
    
    if success:
        print(f"\n{'='*60}")
        print("✅ 변환 완료!")
        print(f"{'='*60}\n")
    else:
        print(f"\n{'='*60}")
        print("❌ 변환 실패")
        print(f"{'='*60}\n")
        sys.exit(1)


if __name__ == '__main__':
    main()
