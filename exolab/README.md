# EXOLAB Custom Scripts

MyoSuite 메인 프레임워크와 분리된 커스텀 스크립트 모음입니다.

## 📁 디렉토리 구조

```
exolab/
├── README.md                    # 이 파일
├── QUICKSTART.py                # 빠른 시작 가이드 (실행하여 사용법 확인)
├── inspect_data.py              # OpenSim 데이터 검사
├── convert_trajectory.py        # OpenSim → MyoSuite 변환
├── leg_walking_env.py           # 보행 추적 환경 (Gym)
├── train_walking_policy.py      # PPO 학습 스크립트
├── visualize_policy.py          # 정책 시각화
└── results/                     # 결과 저장 폴더
    ├── checkpoints/             # 모델 체크포인트 (.zip)
    ├── videos/                  # 시각화 비디오 (.mp4)
    └── logs/                    # TensorBoard 로그
```

## 🚀 빠른 시작

### 1단계: 가이드 확인
```bash
conda activate myosuite
python QUICKSTART.py
```

### 2단계: 데이터 준비
```bash
# OpenSim 데이터 검사
python inspect_data.py --file "../opensim data/LD_gdp/S004/level_08mps/trial_01.npz"

# MyoSuite 형식으로 변환
python convert_trajectory.py \
    --input "../opensim data/LD_gdp/S004/level_08mps/trial_01.npz" \
    --output "results/trial_01_ref.npz" \
    --format npz
```

### 3단계: 강화학습 훈련
```bash
# 기본 학습 (1M steps)
python train_walking_policy.py \
    --reference results/trial_01_ref.npz \
    --timesteps 1000000

# 빠른 테스트 (100k steps)
python train_walking_policy.py \
    --reference results/trial_01_ref.npz \
    --timesteps 100000 \
    --eval-freq 5000
```

### 4단계: 정책 시각화
```bash
# 실시간 렌더링
python visualize_policy.py \
    --model results/final_model.zip \
    --reference results/trial_01_ref.npz \
    --render

# 비디오 저장
python visualize_policy.py \
    --model results/final_model.zip \
    --reference results/trial_01_ref.npz \
    --save-video \
    --episodes 5
```

## 📊 학습 모니터링

TensorBoard로 학습 진행 상황 확인:
```bash
tensorboard --logdir results/logs
```

브라우저에서 http://localhost:6006 열기

## 🎯 주요 기능

- **inspect_data.py**: NPZ/MOT/H5 파일 검사, MyoSuite 호환성 확인
- **convert_trajectory.py**: OpenSim → MyoSuite 좌표계 변환 (degree→radian, knee 부호 반전)
- **leg_walking_env.py**: Reference motion tracking 환경 (Gym API)
- **train_walking_policy.py**: PPO 학습 + 체크포인트 + 평가
- **visualize_policy.py**: 학습된 정책 시각화 + 비디오 저장

## 🔧 문제 해결

### Import 에러
```bash
conda activate myosuite
pip install stable-baselines3 scikit-video opencv-python
```

### 렌더링 오류
```bash
# Windows
set MUJOCO_GL=osmesa

# Linux/Mac
export MUJOCO_GL=osmesa
```

### 메모리 부족
```bash
python train_walking_policy.py --n-envs 2 --batch-size 32
```

## 📚 참고 문서

- `../DATA_COMPATIBILITY_ANALYSIS.md`: 데이터 형식 상세 분석
- 각 스크립트: `python SCRIPT.py --help`

