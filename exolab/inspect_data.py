#!/usr/bin/env python3
"""
NPZ/MOT 데이터 검사 스크립트
============================
OpenSim 데이터(NPZ, MOT, H5)의 구조를 분석하고 MyoSuite와 호환 여부를 체크합니다.

사용법:
    python inspect_data.py --file "../opensim data/LD_gdp/S004/level_08mps/trial_01.npz"
    python inspect_data.py --file "walking_data.mot"
    python inspect_data.py --file "mocap_data.h5"
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd

def inspect_npz(filepath):
    """NPZ 파일 구조 분석"""
    print(f"\n{'='*60}")
    print(f"📂 NPZ 파일 분석: {os.path.basename(filepath)}")
    print(f"{'='*60}\n")
    
    if not os.path.exists(filepath):
        print(f"❌ 파일을 찾을 수 없습니다: {filepath}")
        return None
    
    try:
        npz = np.load(filepath, allow_pickle=True)
        
        print(f"✅ 파일 로드 성공!")
        print(f"\n📋 포함된 키(Keys): {list(npz.keys())}\n")
        
        data_info = {}
        for key in npz.files:
            arr = npz[key]
            data_info[key] = arr
            
            try:
                shape = arr.shape
                dtype = arr.dtype
                print(f"  🔹 {key}")
                print(f"     - Shape: {shape}")
                print(f"     - Dtype: {dtype}")
                
                # 샘플 데이터 출력
                if arr.ndim == 1 and len(arr) <= 20:
                    print(f"     - Data: {arr}")
                elif arr.ndim == 2:
                    print(f"     - Sample (first 3 rows):")
                    print(f"       {arr[:3]}")
                else:
                    print(f"     - Sample: {arr.flat[:5]}...")
                    
            except Exception as e:
                print(f"  🔹 {key}: {type(arr)} (cannot inspect: {e})")
            
            print()
        
        # MyoSuite 호환성 체크
        print(f"\n{'='*60}")
        print("🔍 MyoSuite 호환성 분석")
        print(f"{'='*60}\n")
        
        required_keys = ['time', 'robot']
        optional_keys = ['robot_vel', 'robot_init', 'object', 'object_init']
        
        print("필수 키:")
        for key in required_keys:
            status = "✅" if key in npz.keys() else "❌"
            print(f"  {status} {key}")
        
        print("\n선택 키:")
        for key in optional_keys:
            status = "✅" if key in npz.keys() else "⚠️ "
            print(f"  {status} {key}")
        
        # 데이터 차원 체크
        if 'time' in npz.keys() and 'robot' in npz.keys():
            time_data = npz['time']
            robot_data = npz['robot']
            
            print(f"\n📊 데이터 요약:")
            print(f"  - 타임스텝 수: {len(time_data)}")
            print(f"  - 시간 범위: {time_data[0]:.3f}s ~ {time_data[-1]:.3f}s")
            print(f"  - 지속 시간: {time_data[-1] - time_data[0]:.3f}s")
            print(f"  - 평균 timestep: {np.mean(np.diff(time_data)):.4f}s")
            
            if robot_data.ndim == 2:
                print(f"  - 관절(DOF) 수: {robot_data.shape[1]}")
                print(f"  - 관절 범위(rad):")
                for i in range(min(robot_data.shape[1], 10)):  # 처음 10개만
                    print(f"    Joint {i}: [{robot_data[:, i].min():.3f}, {robot_data[:, i].max():.3f}]")
                if robot_data.shape[1] > 10:
                    print(f"    ... (총 {robot_data.shape[1]}개)")
        
        npz.close()
        return data_info
        
    except Exception as e:
        print(f"❌ 파일 로드 실패: {e}")
        import traceback
        traceback.print_exc()
        return None


def inspect_mot(filepath):
    """MOT 파일 구조 분석"""
    print(f"\n{'='*60}")
    print(f"📂 MOT 파일 분석: {os.path.basename(filepath)}")
    print(f"{'='*60}\n")
    
    if not os.path.exists(filepath):
        print(f"❌ 파일을 찾을 수 없습니다: {filepath}")
        return None
    
    try:
        # MOT 파일 헤더 스킵
        skiprows = 0
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip() == 'endheader':
                    break
                skiprows += 1
        
        df = pd.read_csv(filepath, sep='\t', skiprows=skiprows + 1)
        
        print(f"✅ 파일 로드 성공!")
        print(f"\n📋 컬럼(Columns): {list(df.columns)}\n")
        print(f"📊 데이터 요약:")
        print(f"  - 타임스텝 수: {len(df)}")
        print(f"  - 관절 수: {len(df.columns) - 1}")  # time 제외
        
        if 'time' in df.columns:
            print(f"  - 시간 범위: {df['time'].iloc[0]:.3f}s ~ {df['time'].iloc[-1]:.3f}s")
            print(f"  - 지속 시간: {df['time'].iloc[-1] - df['time'].iloc[0]:.3f}s")
        
        print(f"\n📈 처음 5개 행:")
        print(df.head())
        
        print(f"\n📉 통계:")
        print(df.describe())
        
        return df
        
    except Exception as e:
        print(f"❌ 파일 로드 실패: {e}")
        import traceback
        traceback.print_exc()
        return None


def inspect_h5(filepath):
    """H5 파일 구조 분석"""
    print(f"\n{'='*60}")
    print(f"📂 H5 파일 분석: {os.path.basename(filepath)}")
    print(f"{'='*60}\n")
    
    if not os.path.exists(filepath):
        print(f"❌ 파일을 찾을 수 없습니다: {filepath}")
        return None
    
    try:
        import h5py
        
        with h5py.File(filepath, 'r') as f:
            print(f"✅ 파일 로드 성공!")
            print(f"\n📋 최상위 키(Keys): {list(f.keys())}\n")
            
            def print_h5_structure(name, obj):
                if isinstance(obj, h5py.Dataset):
                    print(f"  📄 {name}")
                    print(f"     - Shape: {obj.shape}")
                    print(f"     - Dtype: {obj.dtype}")
                    if obj.ndim <= 2 and obj.size < 100:
                        print(f"     - Data: {obj[:]}")
                elif isinstance(obj, h5py.Group):
                    print(f"  📁 {name}/")
            
            f.visititems(print_h5_structure)
        
        return True
        
    except ImportError:
        print("❌ h5py 패키지가 설치되어 있지 않습니다.")
        print("   설치: pip install h5py")
        return None
    except Exception as e:
        print(f"❌ 파일 로드 실패: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    parser = argparse.ArgumentParser(description='OpenSim 데이터 파일 검사')
    parser.add_argument('--file', '-f', required=True, help='검사할 파일 경로 (.npz, .mot, .h5)')
    parser.add_argument('--output', '-o', help='분석 결과를 저장할 텍스트 파일 (선택)')
    
    args = parser.parse_args()
    filepath = args.file
    
    # 상대 경로를 절대 경로로 변환
    if not os.path.isabs(filepath):
        # 스크립트 위치 기준 또는 현재 디렉토리 기준
        script_dir = os.path.dirname(os.path.abspath(__file__))
        filepath = os.path.join(script_dir, filepath)
    
    print(f"\n🔍 파일 경로: {filepath}")
    
    # 파일 확장자에 따라 적절한 함수 호출
    ext = os.path.splitext(filepath)[1].lower()
    
    if ext == '.npz':
        result = inspect_npz(filepath)
    elif ext == '.mot':
        result = inspect_mot(filepath)
    elif ext in ['.h5', '.hdf5']:
        result = inspect_h5(filepath)
    else:
        print(f"❌ 지원하지 않는 파일 형식: {ext}")
        print(f"   지원 형식: .npz, .mot, .h5")
        sys.exit(1)
    
    if result is None:
        print("\n❌ 파일 분석 실패")
        sys.exit(1)
    else:
        print(f"\n✅ 파일 분석 완료!")
        
        # 결과 저장 (선택)
        if args.output:
            print(f"\n💾 결과를 {args.output}에 저장 중...")
            # TODO: 결과를 텍스트 파일로 저장
    
    print(f"\n{'='*60}\n")


if __name__ == '__main__':
    main()
