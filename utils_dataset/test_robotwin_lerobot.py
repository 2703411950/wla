import os
import sys
sys.path.append(os.getcwd())
from torchvision.transforms.functional import to_pil_image

from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

dataset_path = "/inspire/hdd/project/qproject-fundationmodel/yangyi-253108120173/yangyi/datasets/piper_unscrew_the_bottle_cap"

ds_meta = LeRobotDatasetMetadata(dataset_path)
primary_image_key, left_wrist_image_key, right_wrist_image_key = \
    ds_meta.camera_keys[0], ds_meta.camera_keys[1], ds_meta.camera_keys[2]

dataset = LeRobotDataset(
    dataset_path
)

previous_primary_image = to_pil_image(dataset[200][left_wrist_image_key])
previous_primary_image.save("/inspire/hdd/project/qproject-fundationmodel/yangyi-253108120173/yangyi/paper_images/previous_primary_image_depth_0.png")




# from torchvision.transforms.functional import to_pil_image


# import pandas as pd
# df = pd.read_parquet('/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/datasets_robotwin/RoboTwin-LeRobot-v3.0/open_laptop/aloha-agilex_randomized_500/meta/tasks.parquet')
# print(df.head())


# dataset_path = "/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/datasets_robotwin/RoboTwin-LeRobot-v3.0/open_laptop/aloha-agilex_randomized_500"
# chunk_size = 4

# ds_meta = LeRobotDatasetMetadata(dataset_path)
# print(ds_meta)

# print(111111)
# print(ds_meta.camera_keys)

# primary_image_key, left_wrist_image_key, right_wrist_image_key = \
#     ds_meta.camera_keys[0], ds_meta.camera_keys[1], ds_meta.camera_keys[2]

# delta_timestamps = {
#     primary_image_key: [-chunk_size / ds_meta.fps, 0, chunk_size / ds_meta.fps],
#     left_wrist_image_key: [0, chunk_size / ds_meta.fps],
#     right_wrist_image_key: [0, chunk_size / ds_meta.fps],
#     "action": [t / ds_meta.fps for t in range(chunk_size)],
#     "observation.state": [t / ds_meta.fps for t in range(chunk_size)],
# }

# dataset = LeRobotDataset(
#     dataset_path,
#     delta_timestamps=delta_timestamps
# )

# print(222222)
# print(dataset[0]['task'])
# print(dataset[10]['task'])
# print(dataset[68]['task'])

# # print(dataset[0]["observation.state"])
# # print(dataset[1]["action"])
# # print(dataset[2]["task_index"])
# # print(dataset[1011]["task"])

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