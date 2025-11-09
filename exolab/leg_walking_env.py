#!/usr/bin/env python3
"""
Lower Limb Walking Reference Tracking Environment
==================================================
보행 궤적을 추적하는 강화학습 환경 (MyoSuite leg model 기반)

특징:
- Reference motion tracking
- 근육 활성화 최소화 보상
- 궤적 오차 기반 reward
- Phase variable 지원
"""

import os
import sys
import collections
import numpy as np

# MyoSuite imports
from myosuite.envs.myo.base_v0 import BaseV0
from myosuite.logger.reference_motion import ReferenceMotion
from myosuite.utils import gym


class LegWalkingTrackingEnv(BaseV0):
    """
    보행 궤적을 추적하는 강화학습 환경
    """
    
    DEFAULT_OBS_KEYS = [
        'qpos', 'qvel', 'act',
        'reference_qpos', 'reference_qvel',
        'tracking_error', 'phase',
        'com_vel', 'feet_heights'
    ]
    
    DEFAULT_RWD_KEYS_AND_WEIGHTS = {
        'tracking': 10.0,       # 궤적 추적 보상
        'velocity': 5.0,        # 속도 매칭
        'effort': -0.1,         # 근육 활성화 최소화
        'smoothness': -1.0,     # 부드러운 움직임
        'stability': 5.0,       # 균형 유지
    }
    
    def __init__(self, model_path, reference_motion_path, **kwargs):
        """
        Args:
            model_path: MuJoCo XML 모델 경로
            reference_motion_path: Reference motion .npz 파일 경로
        """
        # EzPickle
        gym.utils.EzPickle.__init__(self, model_path, reference_motion_path, **kwargs)
        
        # 부모 클래스 초기화
        super().__init__(
            model_path=model_path,
            seed=kwargs.get('seed', None),
            env_credits=self.MYO_CREDIT,
        )
        
        # Reference motion 로드
        self.reference_motion_path = reference_motion_path
        self.ref = ReferenceMotion(
            reference_data=reference_motion_path,
            motion_extrapolation=True  # 모션 끝나면 마지막 프레임 유지
        )
        
        self._setup(**kwargs)
    
    def _setup(self, 
               obs_keys=DEFAULT_OBS_KEYS,
               weighted_reward_keys=DEFAULT_RWD_KEYS_AND_WEIGHTS,
               tracking_weight=10.0,
               velocity_weight=5.0,
               effort_weight=0.1,
               **kwargs):
        
        self.tracking_weight = tracking_weight
        self.velocity_weight = velocity_weight
        self.effort_weight = effort_weight
        
        super()._setup(obs_keys=obs_keys, 
                      weighted_reward_keys=weighted_reward_keys,
                      **kwargs)
        
        # 초기 자세를 reference motion의 첫 프레임으로 설정
        self.init_qpos[:] = self.ref.reference['robot_init']
        self.init_qvel[:] = 0.0
    
    def get_obs_dict(self, sim):
        """Observation dictionary 생성"""
        obs_dict = {}
        obs_dict['time'] = np.array([sim.data.time])
        obs_dict['qpos'] = sim.data.qpos[:].copy()
        obs_dict['qvel'] = sim.data.qvel[:].copy()
        obs_dict['act'] = sim.data.act[:].copy() if sim.model.na > 0 else np.array([])
        
        # Reference motion 가져오기
        curr_ref = self.ref.get_reference(sim.data.time)
        obs_dict['reference_qpos'] = curr_ref['robot']
        obs_dict['reference_qvel'] = curr_ref['robot_vel'] if curr_ref['robot_vel'] is not None else np.zeros_like(curr_ref['robot'])
        
        # Tracking error
        obs_dict['tracking_error'] = obs_dict['reference_qpos'] - obs_dict['qpos']
        
        # Phase (0~1, 궤적 내 위치)
        total_time = self.ref.reference['time'][-1]
        obs_dict['phase'] = np.array([min(sim.data.time / total_time, 1.0)])
        
        # COM velocity
        obs_dict['com_vel'] = self._get_com_velocity()
        
        # Feet heights
        obs_dict['feet_heights'] = self._get_feet_heights()
        
        return obs_dict
    
    def get_reward_dict(self, obs_dict):
        """Reward dictionary 계산"""
        
        # 1. Tracking reward (위치 오차)
        pos_error = np.linalg.norm(obs_dict['tracking_error'])
        tracking_reward = np.exp(-2.0 * pos_error)  # 오차 작을수록 높은 보상
        
        # 2. Velocity matching
        vel_error = np.linalg.norm(obs_dict['qvel'] - obs_dict['reference_qvel'])
        velocity_reward = np.exp(-0.5 * vel_error)
        
        # 3. Effort (근육 활성화 최소화)
        effort = np.sum(obs_dict['act']**2) if len(obs_dict['act']) > 0 else 0.0
        
        # 4. Smoothness (가속도 최소화)
        smoothness = np.linalg.norm(obs_dict['qvel'])
        
        # 5. Stability (높이 유지, 발 접촉)
        height = self._get_height()
        stability_reward = 1.0 if height > 0.8 else 0.0  # 높이 0.8m 이상 유지
        
        # Done 조건
        done = (
            pos_error > 0.5 or  # 50cm 이상 오차
            height < 0.6 or      # 너무 낮음
            obs_dict['time'][0] > self.ref.reference['time'][-1]  # 궤적 끝
        )
        
        rwd_dict = collections.OrderedDict((
            ('tracking', tracking_reward),
            ('velocity', velocity_reward),
            ('effort', effort),
            ('smoothness', smoothness),
            ('stability', stability_reward),
            ('sparse', tracking_reward),
            ('solved', pos_error < 0.05),  # 5cm 이내 오차
            ('done', done)
        ))
        
        rwd_dict['dense'] = np.sum([wt * rwd_dict[key] 
                                     for key, wt in self.rwd_keys_wt.items()], axis=0)
        return rwd_dict
    
    def reset(self, **kwargs):
        """환경 리셋 - Reference motion 초기 자세로"""
        qpos = self.ref.reference['robot_init']
        qvel = np.zeros_like(self.init_qvel)
        return super().reset(reset_qpos=qpos, reset_qvel=qvel, **kwargs)
    
    # Helper methods
    def _get_com_velocity(self):
        """Center of Mass velocity"""
        return self.sim.data.qvel[:3].copy()
    
    def _get_height(self):
        """Pelvis height"""
        return self.sim.data.qpos[2]
    
    def _get_feet_heights(self):
        """발 높이"""
        try:
            foot_r_id = self.sim.model.site_name2id('foot_r')
            foot_l_id = self.sim.model.site_name2id('foot_l')
            return np.array([
                self.sim.data.site_xpos[foot_r_id][2],
                self.sim.data.site_xpos[foot_l_id][2]
            ])
        except:
            # Site가 없으면 더미 값
            return np.array([0.0, 0.0])


def register_leg_walking_envs():
    """환경 등록 함수"""
    
    # 기본 환경 등록
    gym.register(
        id='LegWalkingTracking-v0',
        entry_point='exolab.leg_walking_env:LegWalkingTrackingEnv',
        max_episode_steps=1000,
        kwargs={
            'model_path': os.path.join(
                os.path.dirname(__file__),
                '../myosuite/simhive/myo_sim/leg/myolegs.xml'
            ),
            'reference_motion_path': os.path.join(
                os.path.dirname(__file__),
                'results/reference_motion.npz'  # 변환된 파일
            ),
        }
    )
    
    print("✅ LegWalkingTracking-v0 환경 등록 완료")


if __name__ == '__main__':
    # 간단한 테스트
    print("🧪 LegWalkingTrackingEnv 테스트\n")
    
    # 환경 등록
    register_leg_walking_envs()
    
    # 환경 생성
    try:
        env = gym.make('LegWalkingTracking-v0')
        print("✅ 환경 생성 성공")
        
        # 리셋
        obs, info = env.reset()
        print(f"✅ 리셋 성공, obs keys: {list(obs.keys()) if isinstance(obs, dict) else 'array'}")
        
        # 몇 스텝 실행
        for i in range(10):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            print(f"Step {i}: reward={reward:.3f}")
            
            if terminated or truncated:
                break
        
        env.close()
        print("\n✅ 테스트 완료!")
        
    except Exception as e:
        print(f"❌ 테스트 실패: {e}")
        import traceback
        traceback.print_exc()
