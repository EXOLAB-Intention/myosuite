# OpenSim → MyoSuite 강화학습 빠른 시작 가이드

## 🚀 목표
OpenSim 보행 데이터(.npz)를 사용하여 MyoSuite에서 근육 활성화 정책을 GPU로 학습합니다.

## 📋 준비사항

### 1. 환경 설정
```powershell
# Conda 환경 활성화
conda activate myosuite

# 필요한 패키지 설치
pip install stable-baselines3 gymnasium torch

# MyoSuite editable 설치 (simhive 포함)
cd C:\workspace_home\myosuite
pip install -e .

# Git submodule 초기화 (myo_sim 모델 파일)
git submodule update --init --recursive
```

### 2. GPU 확인
```powershell
# PyTorch CUDA 확인
python -c "import torch; print('GPU Available:', torch.cuda.is_available())"
```

## 🎯 3단계로 시작하기

### Step 1: 데이터 변환
```powershell
python exolab/convert_ld_gdp.py `
    --input "opensim data/LD_gdp/S004/level_12mps/trial_01.npz" `
    --output "exolab/results/trial_01_ref.npz"
```

**출력:**
```
============================================================
📂 LD_gdp → MyoSuite 변환
============================================================

✅ 파일 로드 성공
   - 샘플링 레이트: 100 Hz
   - 신장: 1.74 m
   - 체중: 70.56 kg

⏱️  시간 범위: 0.000s ~ 120.320s (총 120.32s)

✅ 저장 완료: exolab/results/trial_01_ref.npz
   - DOF: 9 (pelvis_tx/ty/tz, knee_r/l, ankle_r/l, subtalar_r/l)
   - 타임스텝: 12033
```

### Step 2: GPU 학습 시작
```powershell
python exolab/train_myolegs_gpu.py
```

**출력:**
```
============================================================
MyoLegs 보행 정책 학습 (GPU)
============================================================

[GPU] NVIDIA GeForce RTX 4090
      메모리: 24.0 GB

[데이터] Reference motion 로드 완료
         시간: 0.0s ~ 120.3s
         DOF: 9, 타임스텝: 12033

[환경] myoLegWalk-v0 생성 중...
       생성 완료!
       Action dim: 80 (muscles)

[환경] 병렬 환경 생성 (n=8)...
       완료!

[모델] PPO 생성 (device=cuda)...
       완료!

============================================================
학습 시작 (timesteps=500,000)
============================================================

[TensorBoard] tensorboard --logdir exolab/results/logs
             http://localhost:6006
```

### Step 3: 학습 모니터링
새 터미널에서:
```powershell
cd C:\workspace_home\myosuite
tensorboard --logdir exolab/results/logs
```

브라우저에서 http://localhost:6006 접속

## 📊 학습 결과

### 체크포인트
```
exolab/results/checkpoints/
├── myolegs_model_25000_steps.zip
├── myolegs_model_50000_steps.zip
├── ...
└── best_model.zip
```

### 최종 모델
```
exolab/results/final_model.zip
```

## 🎬 정책 시각화 (예정)
```powershell
python exolab/visualize_policy.py --model exolab/results/final_model.zip
```

## 📈 주요 설정

### GPU 최적화
- **배치 크기**: 128 (GPU) vs 64 (CPU)
- **병렬 환경**: 8 (GPU) vs 4 (CPU)
- **디바이스**: 자동 감지 (CUDA 가능 시 GPU 사용)

### PPO 하이퍼파라미터
- **Learning rate**: 3e-4
- **N steps**: 2048
- **Epochs**: 10
- **Gamma**: 0.99
- **GAE lambda**: 0.95

## 🔧 문제 해결

### 문제 1: ModuleNotFoundError: No module named 'myosuite'
```powershell
# myosuite conda 환경이 활성화되지 않음
conda activate myosuite
```

### 문제 2: simhive/myo_sim이 비어있음
```powershell
# Git submodule 초기화 필요
git submodule update --init --recursive
```

### 문제 3: GPU가 인식되지 않음
```powershell
# CUDA 버전 확인
python -c "import torch; print(torch.version.cuda)"

# PyTorch CUDA 재설치
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
```

### 문제 4: UTF-8 인코딩 오류 (Windows)
이미 `train_myolegs_gpu.py`에서 자동 처리됨:
```python
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
```

## 📁 파일 구조

```
exolab/
├── convert_ld_gdp.py          # LD_gdp → MyoSuite 변환기
├── train_myolegs_gpu.py       # GPU 학습 스크립트 ⭐
├── simple_train_example.py    # 간단한 예제
└── results/
    ├── trial_01_ref.npz       # 변환된 레퍼런스 모션
    ├── final_model.zip        # 최종 학습 모델
    ├── checkpoints/           # 주기적 체크포인트
    └── logs/                  # TensorBoard 로그
```

## 🎯 다음 단계

### 1. 여러 시행 데이터 사용
```powershell
# trial_02, trial_03 등도 변환
python exolab/convert_ld_gdp.py `
    --input "opensim data/LD_gdp/S004/level_12mps/trial_02.npz" `
    --output "exolab/results/trial_02_ref.npz"
```

### 2. 더 긴 학습
`train_myolegs_gpu.py` 수정:
```python
total_timesteps = 2_000_000  # 200만 스텝
```

### 3. 다른 속도 조건
```powershell
# 다른 속도 (0.8 m/s, 1.0 m/s, 1.2 m/s 등)
python exolab/convert_ld_gdp.py `
    --input "opensim data/LD_gdp/S004/level_08mps/trial_01.npz" `
    --output "exolab/results/trial_08mps_ref.npz"
```

## 📚 참고 문서

- `docs/OPENSIM_DATA_INTEGRATION.md` - 전체 통합 가이드
- `exolab/WORKFLOW_EXAMPLE.md` - 상세 워크플로우
- `DATA_COMPATIBILITY_ANALYSIS.md` - 데이터 호환성 분석

## ✅ 체크리스트

- [ ] Conda 환경 활성화 (`myosuite`)
- [ ] GPU 확인 (torch.cuda.is_available())
- [ ] MyoSuite editable 설치 (`pip install -e .`)
- [ ] Git submodule 초기화
- [ ] 데이터 변환 (`convert_ld_gdp.py`)
- [ ] GPU 학습 시작 (`train_myolegs_gpu.py`)
- [ ] TensorBoard 모니터링
- [ ] 최종 모델 확인

---

**작성자**: EXOLAB  
**날짜**: 2025-11-09  
**브랜치**: ghlee  
**상태**: ✅ 작동 확인 완료
