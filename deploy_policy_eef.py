# import packages and module here
import os
import cv2
import sys
import json
import torch
import numpy as np

current_file_path = os.path.abspath(__file__)
parent_directory = os.path.dirname(current_file_path)
sys.path.append(parent_directory)

from torchvision.transforms.functional import to_tensor
from models.mantis import Mantis
from utils.transforms import _make_transform, normalize_and_pad, unnormalize_and_unpad


norm_file_path = "/inspire/hdd/project/qproject-fundationmodel/yangyi-253108120173/yangyi/RoboTwin/policy/Mantis_flow_depth_use_metaquery/configs/norm_stats.json"
norm_key = "robotwin_stack_bowls_three-demo_clean-50_eef"
history_obs_step = 8
max_state_dim = 32
original_action_dim = 16
primary_image_size = 256
auxiliary_image_size = 256

with open(norm_file_path, 'r') as f:
    norm_stats = json.load(f)
norm_stats = norm_stats[norm_key]

def encode_obs(observation, history_observation):

    head_camera = observation["observation"]["head_camera"]["rgb"]
    left_camera = observation["observation"]["left_camera"]["rgb"]
    right_camera = observation["observation"]["right_camera"]["rgb"]
    
    head_camera_tensor = to_tensor(head_camera)
    left_camera_tensor = to_tensor(left_camera)
    right_camera_tensor = to_tensor(right_camera)
    
    from PIL import Image
    head_image = Image.fromarray(observation["observation"]["head_camera"]["rgb"])
    head_image.save(f"/inspire/hdd/project/qproject-fundationmodel/yangyi-253108120173/yangyi/RoboTwin/policy/Mantis_flow_depth_use_metaquery/test_images/head_camera_rgb.png")
    # if history_observation:
    #     history_image = Image.fromarray(history_observation["observation"]["head_camera"]["rgb"])
    #     history_image.save(f"/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/RoboTwin/policy/Mantis_flow_depth_use_metaquery/test_images/history_camera_rgb.png")

    history_head_camera_tensor = (
        to_tensor(history_observation["observation"]["head_camera"]["rgb"]) 
        if history_observation is not None else head_camera_tensor
    )

    primary_image_transform = _make_transform(primary_image_size)
    auxiliary_image_transform = _make_transform(auxiliary_image_size)
    
    input_images = [[
        auxiliary_image_transform(history_head_camera_tensor),
        primary_image_transform(head_camera_tensor),
        auxiliary_image_transform(left_camera_tensor),
        auxiliary_image_transform(right_camera_tensor),
    ]]
    
    states = (
        observation['endpose']['left_endpose'] + \
        [observation['endpose']['left_gripper']] + \
        observation['endpose']['right_endpose'] + \
        [observation['endpose']['right_gripper']]
    )
    
    # states = observation["joint_action"]["vector"]
    states = torch.tensor(states)
    states, _ = normalize_and_pad(states, norm_stats['observation.state'], max_state_dim)
    states = states.unsqueeze(0)

    return input_images, states


def get_model(usr_args):
    target_image_size = 512
    vae_downsample_f = 32
    input_size = target_image_size // vae_downsample_f

    print(f"Loading model from: {usr_args['model_id']}")
    mantis_vla = Mantis.from_pretrained(
        usr_args["model_id"],
        input_size=input_size,
    )
    
    if usr_args["checkpoints_dir"]:
        print(f"Loading checkpoints from: {usr_args['checkpoints_dir']}")
        
        state_dict = torch.load(
            f"{usr_args['checkpoints_dir']}/model.pt",
            map_location='cpu'
        )
        mantis_vla.load_state_dict(state_dict)
        
    # mantis_vla = mantis_vla.to(dtype=torch.bfloat16)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mantis_vla = mantis_vla.to(device=device, dtype=torch.bfloat16)

    return mantis_vla

def eval(TASK_ENV, model, observation, history_observation):
    
    input_images, states = encode_obs(observation, history_observation)
    instruction = TASK_ENV.get_instruction()
    
    model_dtype = next(model.model.policy_head.parameters()).dtype
    model_device = next(model.model.policy_head.parameters()).device
    states = states.to(dtype=model_dtype, device=model_device)

    actions = model.sample_actions(
        caption=instruction,
        input_images=input_images,
        num_images_per_prompt=1,
        states=states,
    )
    actions = torch.tensor(actions)
    actions = unnormalize_and_unpad(actions, norm_stats['action'], original_action_dim)
    
    norm1 = torch.linalg.norm(actions[:, 3:7], dim=1, keepdim=True)
    norm2 = torch.linalg.norm(actions[:, 11:15], dim=1, keepdim=True)
    actions = torch.cat([
        actions[:, :3],
        actions[:, 3:7] / norm1,
        actions[:, 7:11],
        actions[:, 11:15] / norm2,
        actions[:, 15:16]
    ], dim=1)

    target_index = len(actions) - history_obs_step - 1
    # for action in actions:
    for i, action in enumerate(actions):        
        TASK_ENV.take_action(action, action_type='ee')
        observation = TASK_ENV.get_obs()
        
        if i == target_index:
            history_observation = observation

    return history_observation



# def eval(TASK_ENV, model, observation, history_observation):
    
#     input_images, states = encode_obs(observation, history_observation)
#     instruction = TASK_ENV.get_instruction()
    
#     model_dtype = next(model.parameters()).dtype
#     model_device = next(model.parameters()).device
#     states = states.to(dtype=model_dtype, device=model_device)

#     actions = model.sample_actions(
#         caption=instruction,
#         input_images=input_images,
#         num_images_per_prompt=1,
#         states=states,
#     )

#     zero_rows_list = [24, 16, 8, 0]
#     action_cond_init=torch.from_numpy(actions)
#     for i, zero_rows in enumerate(zero_rows_list):
#         action_cond = action_cond_init.clone()
#         action_cond[32 - zero_rows:, :] = 0
        
#         print(action_cond.type)
#         print(action_cond.shape)
#         print(action_cond)

#         samples, _ = model.sample_images(
#             caption="DEBUG",
#             input_images=input_images,
#             negative_prompt="",
#             num_inference_steps=30,
#             num_images_per_prompt=1,
#             action_cond=action_cond.to(model_dtype)
#         )

#         samples[0].save(f"/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/RoboTwin/policy/Mantis_flow_depth/world_model_imgs/world_model_imgs_{i}.png")
    
#     actions = torch.tensor(actions)
#     actions = unnormalize_and_unpad(actions, norm_stats['action'], max_action_dim)
    
#     target_index = len(actions) - 9
#     # for action in actions:
#     for i, action in enumerate(actions):
#         TASK_ENV.take_action(action)
#         observation = TASK_ENV.get_obs()
        
#         if i in [7, 15, 23, 31]:
#             from PIL import Image
#             img = Image.fromarray(observation["observation"]["head_camera"]["rgb"])
#             img.save(f"/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/RoboTwin/policy/Mantis_flow_depth/world_model_imgs/world_model_imgs_gt_{i + 1}.png")

#         if i == target_index:
#             history_observation = observation

#     return history_observation



def reset_model(model):  
    # Clean the model cache at the beginning of every evaluation episode, such as the observation window
    pass
