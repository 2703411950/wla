import os
import sys
sys.path.append(os.getcwd())
import json
import torch

print(99999999)

from lerobot.common.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata, MultiLeRobotDataset
from torchvision.transforms.functional import to_pil_image

sys.path.append(os.getcwd())
from models.mantis import Mantis
from transforms import _make_transform, normalize_and_pad, unnormalize_and_unpad


dataset_path = "/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/RoboTwin/policy/pi0/lerobot_data/adjust_bottle_demo_clean-50"
chunk_size = 32
sample_num = 4
history_obs_step = 8
use_history_obs = True
max_state_dim = 14
with open("/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/RoboTwin/policy/Mantis_flow_depth/configs/norm_stats.json", 'r') as f:
    norm_stats = json.load(f)
norm_stats = norm_stats["robotwin_adjust_bottle-demo_clean-50"]

ds_meta = LeRobotDatasetMetadata(dataset_path)
print(ds_meta)

primary_image_key, left_wrist_image_key, right_wrist_image_key, primary_depth_key = \
    ds_meta.camera_keys[0], ds_meta.camera_keys[1], ds_meta.camera_keys[2], ds_meta.camera_keys[3]
    
common_ts = [0] + \
    [chunk_size * i / (sample_num * ds_meta.fps) for i in range(1, sample_num + 1)]


delta_timestamps = {
    primary_image_key: list(common_ts),
    primary_depth_key: common_ts,
    "action": [t / ds_meta.fps for t in range(chunk_size)],
}

if use_history_obs:
    delta_timestamps[primary_image_key].append(-history_obs_step / ds_meta.fps)

dataset = LeRobotDataset(
    dataset_path,
    delta_timestamps=delta_timestamps
)

item = dataset[0]

to_pil_image(item[primary_image_key][1]).save("/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/RoboTwin/policy/Mantis_flow_depth/world_model_imgs/world_model_imgs_gt_0.png")
to_pil_image(item[primary_image_key][2]).save("/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/RoboTwin/policy/Mantis_flow_depth/world_model_imgs/world_model_imgs_gt_1.png")
to_pil_image(item[primary_image_key][3]).save("/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/RoboTwin/policy/Mantis_flow_depth/world_model_imgs/world_model_imgs_gt_2.png")
to_pil_image(item[primary_image_key][4]).save("/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/RoboTwin/policy/Mantis_flow_depth/world_model_imgs/world_model_imgs_gt_3.png")


primary_image_transform = _make_transform(256)
auxiliary_image_transform = _make_transform(256)

input_images = [[
    auxiliary_image_transform(item[primary_image_key][-1]),
    primary_image_transform(item[primary_image_key][0]),
    auxiliary_image_transform(item[left_wrist_image_key]),
    auxiliary_image_transform(item[right_wrist_image_key]),
]]

# actions = item["action"]


model_path = "/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/RoboTwin/policy/Mantis_flow_depth/output_robotwin_all_without_resnet_256/mantis_robotwin_all_without_resnet/checkpoint-22000"
target_image_size = 512
vae_downsample_f = 32
input_size = target_image_size // vae_downsample_f

states = item['observation.state']

print(states)
print(item['observation.state'])
states = normalize_and_pad(states, norm_stats['observation.state'], max_state_dim).unsqueeze(0)
print(states)

mantis = Mantis.from_pretrained(
    model_path,
    input_size=input_size,
    device="cuda",
)
model_dtype = next(mantis.parameters()).dtype
model_device = next(mantis.parameters()).device
actions = mantis.sample_actions(
    caption="DEBUG",
    input_images=input_images,
    num_images_per_prompt=1,
    states=states.to(dtype=model_dtype, device=model_device),
)

actions = torch.tensor(actions)
# actions = unnormalize_and_unpad(actions, norm_stats['action'], 14)

# print(11111111)
# print(actions - item["action"])
# print((actions - item["action"]).mean())


model_dtype = next(mantis.parameters()).dtype
zero_rows_list = [24, 16, 8, 0]
for i, zero_rows in enumerate(zero_rows_list):
    action_cond = actions.clone()
    action_cond[32 - zero_rows:, :] = 0

    print(action_cond)

    samples, _ = mantis.sample_images(
        caption="DEBUG",
        input_images=input_images,
        negative_prompt="",
        num_inference_steps=30,
        num_images_per_prompt=1,
        action_cond=action_cond.to(model_dtype)
    )

    samples[0].save(f"/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/RoboTwin/policy/Mantis_flow_depth/world_model_imgs/world_model_imgs_{i}.png")













# dataset_path = "/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/RoboTwin/policy/pi0/lerobot_data/adjust_bottle_demo_clean-50"
# chunk_size = 4

# ds_meta = LeRobotDatasetMetadata(dataset_path)
# print(ds_meta)

# print(111111)
# print(ds_meta.camera_keys)

# primary_image_key, left_wrist_image_key, right_wrist_image_key, primary_depth_image_key = \
#     ds_meta.camera_keys[0], ds_meta.camera_keys[1], ds_meta.camera_keys[2], ds_meta.camera_keys[3]

# delta_timestamps = {
#     primary_image_key: [-chunk_size / ds_meta.fps, 0, chunk_size / ds_meta.fps],
#     primary_depth_image_key: [-chunk_size / ds_meta.fps, 0, chunk_size / ds_meta.fps],
#     left_wrist_image_key: [0, chunk_size / ds_meta.fps],
#     right_wrist_image_key: [0, chunk_size / ds_meta.fps],
#     "action": [t / ds_meta.fps for t in range(chunk_size)],
#     "observation.state": [t / ds_meta.fps for t in range(chunk_size)],
# }

# dataset = LeRobotDataset(
#     dataset_path,
#     delta_timestamps=delta_timestamps
# )

# print(dataset[0]["task"])
# print(dataset[1]["task"])
# print(dataset[2]["task"])
# print(dataset[1011]["task"])

# # previous_primary_image = to_pil_image(dataset[0][primary_depth_image_key][0])
# # previous_primary_image.save("/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/RoboTwin/policy/Mantis_flow_depth/test_VAE/previous_primary_image_depth_0.png")

# # print(dataset[0]["observation.state"])
# # print(dataset[0]["action"])

# # print(dataset[0][primary_image_key].shape)
# # print(dataset[1][primary_image_key].shape)
# # print(dataset[2][primary_image_key].shape)
# # print(dataset[3][primary_image_key].shape)
# # print(dataset[4][primary_image_key].shape)
# # print(dataset[5][primary_image_key].shape)
# # print(dataset[0][primary_depth_image_key].shape)
# # print(dataset[0][left_wrist_depth_image_key].shape)
# # print(dataset[0][right_wrist_depth_image_key].shape)

# # import torch
# # print(torch.equal(dataset[0][primary_image_key][0], dataset[0][primary_image_key][1]))
# # print(torch.equal(dataset[1][primary_image_key][0], dataset[0][primary_image_key][1]))
# # print(torch.equal(dataset[2][primary_image_key][0], dataset[0][primary_image_key][1]))
# # print(torch.equal(dataset[3][primary_image_key][0], dataset[0][primary_image_key][1]))
# # print(torch.equal(dataset[4][primary_image_key][0], dataset[0][primary_image_key][1]))
# # print(torch.equal(dataset[5][primary_image_key][0], dataset[1][primary_image_key][1]))

# # print(torch.equal(dataset[0][primary_image_key][0], dataset[1][primary_image_key][0]))
# # print(torch.equal(dataset[1][primary_image_key][0], dataset[2][primary_image_key][0]))
# # print(torch.equal(dataset[2][primary_image_key][0], dataset[3][primary_image_key][0]))
# # print(torch.equal(dataset[3][primary_image_key][0], dataset[4][primary_image_key][0]))





# # previous_primary_image = to_pil_image(dataset[0][primary_image_key][0])
# # previous_primary_image.save("/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/RoboTwin/policy/Mantis_flow_depth/test_VAE/previous_primary_image_0.png")
# # current_primary_image = to_pil_image(dataset[0][primary_image_key][1])
# # current_primary_image.save("/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/RoboTwin/policy/Mantis_flow_depth/test_VAE/current_primary_image_1.png")


# # primary_depth_image_key = to_pil_image(dataset[0][primary_depth_image_key])
# # primary_depth_image_key.save("/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/RoboTwin/policy/Mantis_flow/test_VAE/primary_depth_image_key.png")
# # left_wrist_depth_image_key = to_pil_image(dataset[0][left_wrist_depth_image_key])
# # left_wrist_depth_image_key.save("/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/RoboTwin/policy/Mantis_flow/test_VAE/left_wrist_depth_image_key.png")
# # right_wrist_depth_image_key = to_pil_image(dataset[0][right_wrist_depth_image_key])
# # right_wrist_depth_image_key.save("/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/RoboTwin/policy/Mantis_flow/test_VAE/right_wrist_depth_image_key.png")



# # print(dataset[1]["observation.state"])
# # print(dataset[101]["observation.state"])

# # tasks_path = os.path.join(dataset_path, "meta", "tasks.jsonl")
# # with open(tasks_path, 'r', encoding='utf-8') as f:
# #     task_map = {data["task_index"]: data["task"] for data in map(json.loads, f)}
    
# # print(task_map)