from typing import Dict
import torch
import numpy as np
import copy
from sugar_il.common.pytorch_util import dict_apply
from sugar_il.common.streaming_replay_buffer import StreamingReplayBuffer
from sugar_il.common.sampler import (
    SequenceSampler, get_val_mask, downsample_mask)
from sugar_il.model.common.normalizer import LinearNormalizer
from sugar_il.dataset.base_dataset import BaseLowdimDataset
import torch.nn.functional as F

import numpy as np

def quat_conjugate(q: np.ndarray) -> np.ndarray:
    """ (w, -x, -y, -z)"""
    res = q.copy()
    res[..., 1:] *= -1
    return res

def quat_inv(q: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    # q_inv = q_conjugate / |q|^2
    return quat_conjugate(q) / np.maximum(np.sum(q**2, axis=-1, keepdims=True), eps)

def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    if q1.shape != q2.shape:
        raise ValueError(f"Expected input shape mismatch: {q1.shape} != {q2.shape}")
    
    shape = q1.shape
    q1 = q1.reshape(-1, 4)
    q2 = q2.reshape(-1, 4)
    
    w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
    
    ww = (z1 + x1) * (x2 + y2)
    yy = (w1 - y1) * (w2 + z2)
    zz = (w1 + y1) * (w2 - z2)
    xx = ww + yy + zz
    qq = 0.5 * (xx + (z1 - x1) * (x2 - y2))
    
    w = qq - ww + (z1 - y1) * (y2 - z2)
    x = qq - xx + (x1 + w1) * (x2 + w2)
    y = qq - yy + (w1 - x1) * (y2 + z2)
    z = qq - zz + (z1 + y1) * (w2 - x2)

    return np.stack([w, x, y, z], axis=-1).reshape(shape)

def quat_apply(quat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    orig_shape = vec.shape
    quat = quat.reshape(-1, 4)
    vec = vec.reshape(-1, 3)
    
    xyz = quat[:, 1:]
    t = np.cross(xyz, vec) * 2
    res = vec + quat[:, 0:1] * t + np.cross(xyz, t)
    
    return res.reshape(orig_shape)

def subtract_frame_transforms(
    t01: np.ndarray, q01: np.ndarray, t02: np.ndarray = None, q02: np.ndarray = None
) -> tuple[np.ndarray, np.ndarray]:
    
    q10 = quat_inv(q01)
    if q02 is not None:
        q12 = quat_mul(q10, q02)
    else:
        q12 = q10
        
    if t02 is not None:
        diff_t = t02 - t01
    else:
        diff_t = -t01
        
    t12 = quat_apply(q10, diff_t)
    
    return t12, q12

def _perturb_rot6d_col_so3(rot6d: torch.Tensor, angle_std: float) -> torch.Tensor:
    """Perturb column-major 6D rotation [r00,r01,r10,r11,r20,r21] on SO(3) via axis-angle."""
    if angle_std <= 0.0:
        return rot6d
    orig_shape = rot6d.shape
    dtype = rot6d.dtype
    device = rot6d.device
    flat = rot6d.reshape(-1, 6).float()
    c0 = flat[:, 0::2]
    c1 = flat[:, 1::2]
    b0 = F.normalize(c0, dim=-1, eps=1e-8)
    b1 = F.normalize(c1 - (b0 * c1).sum(dim=-1, keepdim=True) * b0, dim=-1, eps=1e-8)
    b2 = torch.cross(b0, b1, dim=-1)
    R = torch.stack((b0, b1, b2), dim=-1)  # (N, 3, 3)

    omega = torch.randn((flat.shape[0], 3), device=device, dtype=torch.float32) * float(angle_std)
    theta2 = (omega * omega).sum(dim=-1, keepdim=True)
    theta = torch.sqrt(theta2.clamp(min=1e-12))
    small = theta < 1e-4
    A = torch.where(small, 1.0 - theta2 / 6.0, torch.sin(theta) / theta)
    B = torch.where(small, 0.5 - theta2 / 24.0, (1.0 - torch.cos(theta)) / theta2.clamp(min=1e-12))

    zero = torch.zeros_like(omega[:, 0])
    wx, wy, wz = omega[:, 0], omega[:, 1], omega[:, 2]
    K = torch.stack(
        (
            torch.stack((zero, -wz, wy), dim=-1),
            torch.stack((wz, zero, -wx), dim=-1),
            torch.stack((-wy, wx, zero), dim=-1),
        ),
        dim=-2,
    )
    eye = torch.eye(3, device=device, dtype=torch.float32).unsqueeze(0)
    dR = eye + A.unsqueeze(-1) * K + B.unsqueeze(-1) * torch.bmm(K, K)
    R_pert = torch.bmm(dR, R)
    return R_pert[..., :, :2].reshape(orig_shape).to(dtype)


class GeneratorDataset(BaseLowdimDataset):
    def __init__(self,
            zarr_paths,
            horizon=1,
            n_obs_steps=1,
            pad_before=0,
            pad_after=0,
            seed=42,
            val_ratio=0.0,
            max_train_episodes=None,
            image_size=(518, 518),
            use_last_action=None,
            use_target=None,
            use_proprio: bool = True,
            val_zarr_paths=None,
            obs_noise_std=None,
            ):
        
        super().__init__()

        assert use_last_action is not None, "Must specify use_last_action for GeneratorDataset"
        assert use_target is not None, "Must specify use_target for GeneratorDataset"

        self.image_size = image_size
        self.val_zarr_paths = list(val_zarr_paths) if val_zarr_paths else None
        self.obs_noise_std = {str(k): float(v) for k, v in dict(obs_noise_std).items()} if obs_noise_std else None
        
        # Initialize storage lists
        self.replay_buffers = []
        self.train_masks = []
        self.val_masks = []
        self.samplers = []
        self.sampler_lens = []
        
        # Process each zarr file
        for zarr_path in zarr_paths:
            # Create replay buffer
            replay_buffer = StreamingReplayBuffer.copy_from_path(
                zarr_path, keys=[
                    'obj_pos_b',
                    'obj_ori_b',
                    'joint_pos',
                    'project_gravity',
                    'target_obj_pos_b',
                    'target_obj_ori_b',
                    'action',
                    'last_action',
                    ])
            self.replay_buffers.append(replay_buffer)
            
            # Create train/val masks (when explicit val_zarr_paths are given, keep 100% of zarr_paths for train)
            effective_val_ratio = 0.0 if self.val_zarr_paths else val_ratio
            val_mask = get_val_mask(
                n_episodes=replay_buffer.n_episodes,
                val_ratio=effective_val_ratio,
                seed=seed)
            self.val_masks.append(val_mask)
            train_mask = ~val_mask
            train_mask = downsample_mask(
                mask=train_mask,
                max_n=max_train_episodes,
                seed=seed)
            self.train_masks.append(train_mask)
            # Create sampler
            sampler = SequenceSampler(
                replay_buffer=replay_buffer,
                sequence_length=horizon,
                pad_before=pad_before,
                pad_after=pad_after,
                episode_mask=train_mask,
                # key_first_k=dict(right_cam_img=n_obs_steps, rgbm=n_obs_steps)
                )
            self.samplers.append(sampler)
            
            # Record sampler length
            self.sampler_lens.append(len(sampler))

        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after
        self.n_obs_steps = n_obs_steps
        self.use_last_action = use_last_action
        self.use_target = use_target
        self.use_proprio = bool(use_proprio)

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.obs_noise_std = None
        val_set.samplers = []
        val_set.train_masks = []
        val_set.val_masks = []
        val_set.sampler_lens = []

        if self.val_zarr_paths:
            val_set.replay_buffers = []
            for zarr_path in self.val_zarr_paths:
                rb = StreamingReplayBuffer.copy_from_path(
                    zarr_path, keys=[
                        'obj_pos_b',
                        'obj_ori_b',
                        'joint_pos',
                        'project_gravity',
                        'target_obj_pos_b',
                        'target_obj_ori_b',
                        'action',
                        'last_action',
                    ]
                )
                val_mask = np.ones(rb.n_episodes, dtype=bool)
                sampler = SequenceSampler(
                    replay_buffer=rb,
                    sequence_length=self.horizon,
                    pad_before=self.pad_before,
                    pad_after=self.pad_after,
                    episode_mask=val_mask,
                )
                val_set.replay_buffers.append(rb)
                val_set.val_masks.append(val_mask)
                val_set.train_masks.append(val_mask)
                val_set.samplers.append(sampler)
                val_set.sampler_lens.append(len(sampler))
            return val_set

        val_set.val_masks = list(self.val_masks)
        for i, replay_buffer in enumerate(self.replay_buffers):
            val_mask = self.val_masks[i]
            # Create validation set sampler using the true held-out validation mask
            sampler = SequenceSampler(
                replay_buffer=replay_buffer,
                sequence_length=self.horizon,
                pad_before=self.pad_before,
                pad_after=self.pad_after,
                episode_mask=val_mask,
                # key_first_k=dict(right_cam_img=self.n_obs_steps, rgbm=self.n_obs_steps)
                )
            val_set.samplers.append(sampler)
            val_set.train_masks.append(val_mask)
            val_set.sampler_lens.append(len(sampler))
            
        return val_set


    def _sample_to_data(self, sample):
        T_slice = slice(self.n_obs_steps)

        # obs
        obj_pos_b = sample['obj_pos_b'].astype(np.float32)
        obj_ori_b = sample['obj_ori_b'].astype(np.float32)
        last_action = sample['last_action'].astype(np.float32)
        joint_pos = sample['joint_pos'].astype(np.float32)
        project_gravity = sample['project_gravity'].astype(np.float32)

        # command
        target_obj_pos_b = sample['target_obj_pos_b'].astype(np.float32)
        target_obj_ori_b = sample['target_obj_ori_b'].astype(np.float32)


        # action
        action = sample['action'].astype(np.float32)

        data = {
            'obs': {
                'obj_pos_b': obj_pos_b[T_slice],
                'obj_ori_b': obj_ori_b[T_slice],
            },
            'action': action
        }
        if self.use_last_action:
            data['obs']['last_action'] = last_action[T_slice]
        if self.use_proprio or not self.use_last_action:
            data['obs']['joint_pos'] = joint_pos[T_slice]
            data['obs']['project_gravity'] = project_gravity[T_slice]

        if self.use_target:
            data['obs']['target_obj_pos_b'] = target_obj_pos_b[T_slice]
            data['obs']['target_obj_ori_b'] = target_obj_ori_b[T_slice]


        return data

    def get_normalizer(self, mode='limits', **kwargs):
        # Merge all data
        actions = []
        last_action = []
        obj_pos_b_list = []
        obj_ori_b_list = []
        joint_pos_list = []
        project_gravity_list = []
        target_obj_pos_b_list = []
        target_obj_ori_b_list = []

        for rb in self.replay_buffers:
            actions.append(rb['action'])
            last_action.append(rb['last_action'])
            obj_pos_b_list.append(rb['obj_pos_b'])
            obj_ori_b_list.append(rb['obj_ori_b'])
            joint_pos_list.append(rb['joint_pos'])
            project_gravity_list.append(rb['project_gravity'])
            target_obj_pos_b_list.append(rb['target_obj_pos_b'])
            target_obj_ori_b_list.append(rb['target_obj_ori_b'])
        data = {
            'action': np.concatenate(actions, axis=0),
            'obj_pos_b': np.concatenate(obj_pos_b_list, axis=0),
            'obj_ori_b': np.concatenate(obj_ori_b_list, axis=0),
            'joint_pos': np.concatenate(joint_pos_list, axis=0),
            'project_gravity': np.concatenate(project_gravity_list, axis=0),
            'target_obj_pos_b': np.concatenate(target_obj_pos_b_list, axis=0),
            'target_obj_ori_b': np.concatenate(target_obj_ori_b_list, axis=0),
            'last_action': np.concatenate(last_action, axis=0),
        }
        
        normalizer = LinearNormalizer()
        normalizer.fit(data=data, last_n_dims=1, mode=mode, **kwargs)
        return normalizer

    def _apply_obs_noise(self, obs_dict: Dict[str, torch.Tensor]) -> None:
        """Apply light train-only manifold-preserving noise to conditioning observations (never action targets or contact bit)."""
        if not self.obs_noise_std:
            return
        for key in ("obj_pos_b", "target_obj_pos_b", "joint_pos"):
            std = self.obs_noise_std.get(key, 0.0)
            if std > 0.0 and key in obs_dict:
                obs_dict[key] = obs_dict[key] + torch.randn_like(obs_dict[key]) * std
        for key in ("obj_ori_b", "target_obj_ori_b"):
            std = self.obs_noise_std.get(key, 0.0)
            if std > 0.0 and key in obs_dict:
                obs_dict[key] = _perturb_rot6d_col_so3(obs_dict[key], std)
        if "project_gravity" in obs_dict:
            std = self.obs_noise_std.get("project_gravity", 0.0)
            if std > 0.0:
                pg = obs_dict["project_gravity"] + torch.randn_like(obs_dict["project_gravity"]) * std
                obs_dict["project_gravity"] = F.normalize(pg, dim=-1, eps=1e-6)
        if "last_action" in obs_dict:
            std_j = self.obs_noise_std.get("last_action_joint", 0.0)
            std_v = self.obs_noise_std.get("last_action_vel", 0.0)
            std_all = self.obs_noise_std.get("last_action", 0.0)
            if std_j > 0.0 or std_v > 0.0 or std_all > 0.0:
                la = obs_dict["last_action"].clone()
                if std_j > 0.0 or std_v > 0.0:
                    if std_j > 0.0 and la.shape[-1] >= 29:
                        la[..., :29] = la[..., :29] + torch.randn_like(la[..., :29]) * std_j
                    if std_v > 0.0 and la.shape[-1] >= 35:
                        la[..., 29:35] = la[..., 29:35] + torch.randn_like(la[..., 29:35]) * std_v
                else:
                    # Keep contact_label at index 35 clean when scalar last_action noise is provided
                    end_idx = min(35, la.shape[-1])
                    la[..., :end_idx] = la[..., :end_idx] + torch.randn_like(la[..., :end_idx]) * std_all
                obs_dict["last_action"] = la

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        total_len = len(self)
        if idx < 0:
            idx += total_len
        if idx < 0 or idx >= total_len:
            raise IndexError(f"Index {idx} out of range for dataset of length {total_len}")
        # Find corresponding sampler
        curr_idx = idx
        sample = None
        for i, length in enumerate(self.sampler_lens):
            if curr_idx < length:
                sample = self.samplers[i].sample_sequence(curr_idx)
                break
            curr_idx -= length
            
        data = self._sample_to_data(sample)
        torch_data = dict_apply(data, torch.from_numpy)
        if self.obs_noise_std:
            self._apply_obs_noise(torch_data["obs"])
        return torch_data

    def __len__(self):
        return sum(self.sampler_lens)
