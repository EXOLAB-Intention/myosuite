#!/usr/bin/env python3
"""
OpenSim LD_gdp 데이터 → MyoSuite ReferenceMotion 변환
======================================================
LD_gdp NPZ 데이터를 MyoSuite가 사용할 수 있는 포맷으로 변환합니다.
"""

import numpy as np
import argparse
import os


def convert_ld_gdp_to_myosuite(input_npz, output_npz):
    """
    LD_gdp NPZ 데이터를 MyoSuite ReferenceMotion 포맷으로 변환
    
    Args:
        input_npz: LD_gdp 포맷 npz 파일 경로
        output_npz: MyoSuite 포맷 npz 파일 경로
    """
    print(f"\n{'='*60}")
    print(f"📂 LD_gdp → MyoSuite 변환")
    print(f"{'='*60}\n")
    print(f"입력: {input_npz}")
    print(f"출력: {output_npz}")
    
    # NPZ 로드
    data = np.load(input_npz, allow_pickle=True)
    
    print(f"\n✅ 파일 로드 성공")
    print(f"   - 키: {list(data.keys())}")
    print(f"   - model_states shape: {data['model_states'].shape}")
    print(f"   - 컬럼 수: {len(data['model_states_columns'])}")
    print(f"   - 샘플링 레이트: {data['sampling_rate']} Hz")
    print(f"   - 신장: {data['height_m']:.2f} m")
    print(f"   - 체중: {data['weight_kg']:.2f} kg")
    
    # 데이터 추출
    model_states = data['model_states']
    columns = data['model_states_columns']
    sampling_rate = int(data['sampling_rate'])
    
    n_timesteps = model_states.shape[0]
    
    # 시간 배열 생성
    time = np.arange(n_timesteps, dtype=np.float64) / sampling_rate
    print(f"\n⏱️  시간 범위: {time[0]:.3f}s ~ {time[-1]:.3f}s (총 {time[-1]:.2f}s)")
    
    # 컬럼 이름 → 인덱스 매핑
    col_dict = {name: idx for idx, name in enumerate(columns)}
    
    print(f"\n🔍 관절 데이터 확인:")
    joint_names = ['pelvis_tx', 'pelvis_ty', 'pelvis_tz', 
                   'knee_angle_r', 'ankle_angle_r', 'subtalar_angle_r',
                   'knee_angle_l', 'ankle_angle_l', 'subtalar_angle_l']
    
    for jname in joint_names:
        if jname in col_dict:
            idx = col_dict[jname]
            data_col = model_states[:, idx]
            print(f"  ✅ {jname:20s} → idx={idx:2d}, range=[{data_col.min():7.3f}, {data_col.max():7.3f}]")
        else:
            print(f"  ❌ {jname:20s} → NOT FOUND")
    
    # MyoSuite는 일반적으로 다음과 같은 DOF를 기대:
    # 0-2: pelvis translation (tx, ty, tz)
    # 3-5: pelvis orientation (tilt, list, rotation) - quaternion or euler
    # 6-8: hip_r (flexion, adduction, rotation)
    # 9: knee_r
    # 10: ankle_r
    # 11-13: hip_l
    # 14: knee_l
    # 15: ankle_l
    
    # LD_gdp 데이터는 일부 DOF만 포함 (pelvis_tx/ty/tz, knee, ankle, subtalar)
    # 나머지는 orientation 데이터에서 추출 가능 (pelvis_0~5, hip_r_0~5, hip_l_0~5)
    
    # 간단한 버전: 주요 관절만 사용 (9 DOF)
    robot_dof = 9
    robot = np.zeros((n_timesteps, robot_dof), dtype=np.float32)
    
    # DOF 매핑
    dof_mapping = [
        ('pelvis_tx', 0),
        ('pelvis_ty', 1),
        ('pelvis_tz', 2),
        ('knee_angle_r', 3),   # 이미 radian
        ('ankle_angle_r', 4),
        ('subtalar_angle_r', 5),
        ('knee_angle_l', 6),
        ('ankle_angle_l', 7),
        ('subtalar_angle_l', 8),
    ]
    
    print(f"\n🔄 관절 데이터 매핑 중...")
    for col_name, dof_idx in dof_mapping:
        if col_name in col_dict:
            col_idx = col_dict[col_name]
            robot[:, dof_idx] = model_states[:, col_idx]
            print(f"  ✅ {col_name:20s} → DOF[{dof_idx}]")
        else:
            print(f"  ⚠️  {col_name:20s} → NOT FOUND (filled with 0)")
    
    print(f"\n📊 변환 완료:")
    print(f"   - 타임스텝: {n_timesteps}")
    print(f"   - DOF: {robot_dof}")
    print(f"   - robot shape: {robot.shape}")
    
    # Velocity 계산 (수치 미분)
    dt = 1.0 / sampling_rate
    robot_vel = np.gradient(robot, dt, axis=0)
    print(f"📈 속도 계산 완료 (dt={dt:.4f}s)")
    
    # MyoSuite ReferenceMotion 포맷
    reference_data = {
        'time': time,
        'robot': robot,
        'robot_vel': robot_vel,
        'robot_init': robot[0],
        'object': None,
        'object_init': None,
        # 메타데이터도 저장
        'height_m': float(data['height_m']),
        'weight_kg': float(data['weight_kg']),
        'sampling_rate': sampling_rate,
        'source': 'LD_gdp'
    }
    
    # 출력 디렉토리 생성
    os.makedirs(os.path.dirname(output_npz) or '.', exist_ok=True)
    
    # 저장
    np.savez(output_npz, **reference_data)
    
    print(f"\n✅ 저장 완료: {output_npz}")
    print(f"   - time: {reference_data['time'].shape}")
    print(f"   - robot: {reference_data['robot'].shape}")
    print(f"   - robot_vel: {reference_data['robot_vel'].shape}")
    print(f"   - robot_init: {reference_data['robot_init'].shape}")
    
    # 검증
    print(f"\n🔍 MyoSuite 호환성 체크:")
    required_keys = ['time', 'robot', 'robot_vel', 'robot_init']
    for key in required_keys:
        status = "✅" if key in reference_data else "❌"
        print(f"  {status} {key}")
    
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Convert LD_gdp NPZ to MyoSuite ReferenceMotion format"
    )
    parser.add_argument('--input', type=str, required=True,
                        help='Input LD_gdp NPZ file')
    parser.add_argument('--output', type=str, required=True,
                        help='Output MyoSuite NPZ file')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"❌ 입력 파일을 찾을 수 없습니다: {args.input}")
        return False
    
    success = convert_ld_gdp_to_myosuite(args.input, args.output)
    
    if success:
        print(f"\n{'='*60}")
        print("✅ 변환 성공!")
        print(f"{'='*60}\n")
        print("다음 단계:")
        print(f"  1. 변환 결과 확인:")
        print(f"     python exolab/inspect_data.py --file {args.output}")
        print(f"\n  2. 강화학습 시작:")
        print(f"     python exolab/train_walking_policy.py --reference {args.output}")
    
    return success


if __name__ == '__main__':
    main()
