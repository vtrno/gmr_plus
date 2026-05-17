import json

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R
from skel.kin_skel import skel_joints_name
from skel.skel_model import SKEL, SKELOutput

SKEL_BATCH_SIZE = 16

def load_skel_file(skel_file:str, skel_body_model_path:str, in_out:tuple=(0, -1)):
    # Optimized for the JSON input but could be adapted
    if skel_file.lower().endswith('.json'):
        with open(skel_file) as f:
            skel_data = json.load(f)
            if in_out[-1] == -1:
                in_out = (0, len(skel_data['skel_params']['skel_params'])) # Avoid some problems if indexing with -1 ? Probably unnecessary
            skel_data = {
                'gender':skel_data['gender'],
                'poses':torch.as_tensor(skel_data['skel_params']['skel_params']).float()[in_out[0]:in_out[1]],
                'betas':torch.as_tensor(skel_data['skel_params']['skel_shapes']).float()[in_out[0]:in_out[1]],
                'transl':torch.as_tensor(skel_data['skel_params']['pred_cam_transl']).float()[in_out[0]:in_out[1]],
            }
            transform = {
                'R':torch.as_tensor(skel_data['ground_transform']['R']).float().reshape(1, 3, 3),
                'T':torch.as_tensor(skel_data['ground_transform']['T']).float().reshape(1, 1, 3)
            }

    else:
        raise NotImplementedError(f"Support for .{skel_file.split('.')[-1]} files is not implemented")

    body_model = SKEL(skel_data["gender"], skel_body_model_path)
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


    skel_output = SKELOutput(
        joints = (transform['R'].transpose(1, 2) @ (torch.cat([x.joints for x in skel_outputs], 0) - transform['T']).transpose(1, 2)).transpose(1, 2),
        joints_ori = transform['R'].transpose(1, 2) @ torch.cat([x.joints_ori for x in skel_outputs], 0)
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
    return {k:(skel_output.joints[:, i], R.from_matrix(skel_output.joints_ori[:, i].numpy()).as_quat(scalar_first=True)) for i, k in enumerate(skel_joints_name)}


