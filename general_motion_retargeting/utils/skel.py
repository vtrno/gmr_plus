import json

import numpy as np
import torch
from general_motion_retargeting.utils.shape_fitting import get_skel_tpose_rotation_matrix, load_fitted_shape
from scipy.spatial.transform import Rotation as R
from skel.kin_skel import skel_joints_name
from skel.skel_model import SKEL, SKELOutput

SKEL_BATCH_SIZE = 16
MYOFULLBODY_SKEL_JOINT_NAMES = [
    "pelvis",
    "lumbar_body",
    "head",
    "humerus_l",
    "ulna_l",
    "hand_l",
    "humerus_r",
    "ulna_r",
    "hand_r",
    "femur_l",
    "tibia_l",
    "calcn_l",
    "toes_l",
    "femur_r",
    "tibia_r",
    "calcn_r",
    "toes_r",
]

def load_skel_file(skel_file:str, skel_body_model_path:str, in_out:tuple=(0, -1), fitted_shape_path=None):
    # Optimized for the JSON input but could be adapted
    if skel_file.lower().endswith('.json'):
        with open(skel_file) as f:
            raw_skel_data = json.load(f)
            if in_out[-1] == -1:
                in_out = (0, len(raw_skel_data['skel_params']['skel_params'])) # Avoid some problems if indexing with -1 ? Probably unnecessary
            skel_data = {
                'gender':raw_skel_data['gender'],
                'poses':torch.as_tensor(raw_skel_data['skel_params']['skel_params']).float()[in_out[0]:in_out[1]],
                'betas':torch.as_tensor(raw_skel_data['skel_params']['skel_shapes']).float()[in_out[0]:in_out[1]],
                'transl':torch.as_tensor(raw_skel_data['skel_params']['pred_cam_transl']).float()[in_out[0]:in_out[1]],
            }
            transform = {
                'R':torch.as_tensor(raw_skel_data['ground_transform']['R']).float().reshape(1, 3, 3),
                'T':torch.as_tensor(raw_skel_data['ground_transform']['T']).float().reshape(1, 1, 3)
            }

    else:
        raise NotImplementedError(f"Support for .{skel_file.split('.')[-1]} files is not implemented")

    body_model = SKEL(skel_data["gender"], skel_body_model_path)
    fitted_scale = None
    offset_z = 0.0
    height_scale = 1.0
    if fitted_shape_path is not None:
        fitted_shape, fitted_scale, offset_z, height_scale, _fitted_offsets = load_fitted_shape(fitted_shape_path)
        skel_data["betas"] = torch.from_numpy(fitted_shape).float().repeat(len(skel_data["poses"]), 1)
        print(f"[load_skel_file] Using fitted SKEL shape from {fitted_shape_path}")
        print(f"  Fitted scale: {float(np.asarray(fitted_scale).reshape(-1)[0]):.4f}, Beta[0]: {skel_data['betas'][0, 0]:.4f}")
        print(f"  offset_z: {offset_z:.4f} m, height_scale: {height_scale:.4f}")
        skel_data["transl"][:, 2] += offset_z
        skel_data["transl"][:, :2] *= height_scale
        skel_data["transl"][:, 2] = (
            (skel_data["transl"][:, 2] - skel_data["transl"][0, 2]) * height_scale
            + skel_data["transl"][0, 2]
        )

    seq_len = len(skel_data['poses'])
    print('Loading sequence of length', seq_len)
    batches = seq_len // SKEL_BATCH_SIZE + (1 if seq_len % SKEL_BATCH_SIZE else 0)
    skel_outputs = []
    with torch.inference_mode():
        for b_idx in range(batches):
            skel_outputs.append(body_model(
                skel_data['poses'][b_idx*SKEL_BATCH_SIZE:min((b_idx+1)*SKEL_BATCH_SIZE, seq_len)],
                skel_data['betas'][b_idx*SKEL_BATCH_SIZE:min((b_idx+1)*SKEL_BATCH_SIZE, seq_len)],
                skel_data['transl'][b_idx*SKEL_BATCH_SIZE:min((b_idx+1)*SKEL_BATCH_SIZE, seq_len)],
            ))


    joints = (transform['R'].transpose(1, 2) @ (torch.cat([x.joints for x in skel_outputs], 0) - transform['T']).transpose(1, 2)).transpose(1, 2)
    joints_ori = transform['R'].transpose(1, 2) @ torch.cat([x.joints_ori for x in skel_outputs], 0)

    frame_rot = torch.tensor(
        get_skel_tpose_rotation_matrix("myofullbody"),
        dtype=joints.dtype,
        device=joints.device,
    ).reshape(1, 3, 3)
    joints = (frame_rot @ joints.transpose(1, 2)).transpose(1, 2)
    joints_ori = frame_rot @ joints_ori

    if fitted_scale is not None:
        fitted_scale_val = float(np.asarray(fitted_scale).reshape(-1)[0])
        pelvis_pos = joints[:, 0:1, :]
        joints = (joints - pelvis_pos) * fitted_scale_val + pelvis_pos
        print(f"  Applied fitted scale {fitted_scale_val:.4f} directly to SKEL joints")

    skel_output = SKELOutput(
        joints = joints,
        joints_ori = joints_ori
    )
    return skel_data, body_model, skel_output, None

def get_skel_data(skel_data, body_model, skel_output):
    """
    Must return a dictionary with the following structure:
    {
        "Hips": (position, orientation),
        "Spine": (position, orientation),
        ...
    }
    """
    del skel_data, body_model
    joints = skel_output.joints.detach().cpu().numpy()
    joints_ori = skel_output.joints_ori.detach().cpu().numpy()

    frames = []
    joint_indices = [(joint_name, skel_joints_name.index(joint_name)) for joint_name in MYOFULLBODY_SKEL_JOINT_NAMES]
    for frame_idx in range(joints.shape[0]):
        frame = {}
        for joint_name, joint_idx in joint_indices:
            quat = R.from_matrix(joints_ori[frame_idx, joint_idx]).as_quat(scalar_first=True)
            frame[joint_name] = (joints[frame_idx, joint_idx], quat)
        frames.append(frame)
    return frames


