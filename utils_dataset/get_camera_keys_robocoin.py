import os
import json
from data_utils import get_robocoin_list
from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata

target_robots = [
    "AgiBot-g1", 
    "AIRBOT_MMK2", "alpha_bot_2", "Cobot_Magic", 
    "G1edu-u3", "Galbot_g1", "R1_Lite", "RMC-AIDA-L", 
    "Split_aloha", "Tianqin_A2"
]

robocoin_list = get_robocoin_list(
    "/inspire/dataset/robocoin/v1/",
    target_robots
)

camera_mapping = {}

for robot_dataset in robocoin_list:
    try:
        ds_meta = LeRobotDatasetMetadata(robot_dataset)
        dataset_name = os.path.basename(robot_dataset)
        camera_mapping[dataset_name] = ds_meta.camera_keys
    except Exception as e:
        print(f"Error processing {robot_dataset}: {e}")

output_file = "robot_camera_keys.json"
with open(output_file, "w", encoding="utf-8") as f:
    json.dump(camera_mapping, f, indent=4, ensure_ascii=False)

print(f"结果已成功写入 {output_file}")