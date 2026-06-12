import json

import json
import os

def calculate_global_action_stats(folder_paths):
    # 初始化全局最小值和最大值
    global_min = [float('inf')] * 7
    global_max = [float('-inf')] * 7
    
    # 计数器，用于确认是否读取到了数据
    found_files = 0

    for folder in folder_paths:
        # 构造每个文件夹下对应的 jsonl 路径
        jsonl_path = os.path.join(folder, "meta", "episodes_stats.jsonl")
        
        # 检查文件是否存在，防止路径错误导致程序崩溃
        if not os.path.exists(jsonl_path):
            print(f"警告: 文件未找到，跳过: {jsonl_path}")
            continue
            
        print(f"正在处理: {jsonl_path}")
        found_files += 1

        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line.strip())
                    action_min = data['stats']['action']['min']
                    action_max = data['stats']['action']['max']
                    
                    # 合并两个循环以提高效率
                    for i in range(7):
                        if action_min[i] < global_min[i]:
                            global_min[i] = action_min[i]
                        if action_max[i] > global_max[i]:
                            global_max[i] = action_max[i]
                except (KeyError, json.JSONDecodeError) as e:
                    print(f"解析错误在文件 {jsonl_path}: {e}")
                    continue
    
    if found_files > 0:
        print("\n--- 最终统计结果 ---")
        print(f"处理的文件总数: {found_files}")
        print(f"action.min global minimums: {global_min}")
        print(f"action.max global maximums: {global_max}")
    else:
        print("未找到任何有效文件。")

# 示例调用：传入一个文件夹路径列表
folders = [
    "/inspire/hdd/project/qproject-fundationmodel/yangyi-253108120173/yangyi/datasets/mantis_libero_lerobot/libero_10_no_noops_lerobot",
    # "/inspire/hdd/project/qproject-fundationmodel/yangyi-253108120173/yangyi/datasets/mantis_libero_lerobot/libero_goal_no_noops_lerobot",
    # "/inspire/hdd/project/qproject-fundationmodel/yangyi-253108120173/yangyi/datasets/mantis_libero_lerobot/libero_object_no_noops_lerobot",
    # "/inspire/hdd/project/qproject-fundationmodel/yangyi-253108120173/yangyi/datasets/mantis_libero_lerobot/libero_spatial_no_noops_lerobot"
]

calculate_global_action_stats(folders)






# import os
# import json
# from pathlib import Path

# def calculate_global_action_stats(jsonl_paths, mode, dim):
#     global_min = [float('inf')] * dim
#     global_max = [float('-inf')] * dim

#     for file_idx, jsonl_path in enumerate(jsonl_paths):
#         file_path = Path(jsonl_path)
#         if not file_path.exists():
#             print(f"警告: 文件 {jsonl_path} 不存在，跳过该文件")
#             continue
        
#         try:
#             with open(file_path, 'r', encoding='utf-8') as f:
#                 print(f"正在处理文件 ({file_idx+1}/{len(jsonl_paths)}): {jsonl_path}")
#                 line_count = 0
                
#                 for line in f:
#                     line = line.strip()
#                     if not line:
#                         continue
#                     try:
#                         data = json.loads(line)
#                         action_min = data['stats'][mode]['min']
#                         action_max = data['stats'][mode]['max']
#                         if len(action_min) != dim or len(action_max) != dim:
#                             print(f"警告: 行 {line_count+1} 的数据维度不是 {dim}，跳过该行")
#                             continue
#                         for i in range(dim):
#                             if action_min[i] < global_min[i]:
#                                 global_min[i] = action_min[i]
#                         for i in range(dim):
#                             if action_max[i] > global_max[i]:
#                                 global_max[i] = action_max[i]
                        
#                         line_count += 1
                    
#                     except json.JSONDecodeError:
#                         print(f"警告: 行 {line_count+1} 的 JSON 格式错误，跳过该行")
#                     except KeyError as e:
#                         print(f"警告: 行 {line_count+1} 缺少键 {e}，跳过该行")
                
#                 print(f"文件 {jsonl_path} 处理完成，共处理 {line_count} 行有效数据")
        
#         except Exception as e:
#             print(f"错误: 处理文件 {jsonl_path} 时发生异常 - {e}")
#             continue

#     print("\n=== 全局统计结果 ===")
#     print(f"{mode}.min 全局最小值 ({dim} 个维度): {global_min}")
#     print(f"{mode}.max 全局最大值 ({dim} 个维度): {global_max}")

#     return {
#         'global_min': global_min,
#         'global_max': global_max
#     }
    
# def get_agibot_folders(base_path, robot_name):
#     path = Path(base_path).resolve()

#     if not path.exists():
#         print(f"路径不存在: {base_path}")
#         return []

#     file_list = [
#         str(f / "meta" / "episodes_stats.jsonl") 
#         for f in path.iterdir() 
#         if f.is_dir() and robot_name in f.name
#     ]
    
#     return file_list


# if __name__ == "__main__":

#     # root_dir = "/inspire/dataset/robocoin/v1"
#     # folders = get_agibot_folders(root_dir, "Cobot_Magic")
    
#     # print(folders)
    
#     folder_list = [
#         "Cobot_Magic_water_bottle_storage",
#         "Cobot_Magic_pull_zipper",
#         "Cobot_Magic_place_square_pyramid",
#         "Cobot_Magic_move_the_ball_interference",
#         "Cobot_Magic_food_packaging",
#         "Cobot_Magic_pour_water_bottle",
#         "Cobot_Magic_move_plate",
#         "Cobot_Magic_prepare_breakfast",
#         "Cobot_Magic_make_fruit_salad",
#         "Cobot_Magic_mobile_cube",
#         "Cobot_Magic_cube_reset",
#         "Cobot_Magic_pushing_magnet",
#         "Cobot_Magic_move_the_ball",
#         "Cobot_Magic_cut_banana",
#         "Cobot_Magic_twist_bottle_cap",
#         "Cobot_Magic_clean_blackboard",
#         "Cobot_Magic_mobile_cube_blackboard",
#         "Cobot_Magic_place_the_cube_block",
#         "Cobot_Magic_make_hamburger",
#         "Cobot_Magic_move_the_ball_and_the_cube_block",
#         "Cobot_Magic_pour_drink",
#         "Cobot_Magic_move_beverage",
#         "Cobot_Magic_pour_water_a",
#         "Cobot_Magic_desktop_organization"
#     ]
    
#     prefix = "/inspire/dataset/robocoin/v1/"
#     suffix = ""
#     folders = [os.path.join(prefix, folder, suffix) for folder in folder_list]
    
    
    
#     results = calculate_global_action_stats(folders, "observation.state", 26)
#     # results = calculate_global_action_stats(folders, "action", 26)
    
    
    







# import json
# import os
# from pathlib import Path

# def calculate_all_stats(root_dir, output_json):
#     final_results = {}
#     root_path = Path(root_dir)

#     # 遍历 root_dir 下的所有子文件夹
#     for subdir in root_path.iterdir():
#         if not subdir.is_dir():
#             continue
        
#         # 定义 episodes_stats.jsonl 的路径 (根据你提供的代码逻辑，通常在 meta 文件夹下)
#         # 注意：如果你确定文件名是 episodes.jsonl，请修改下面这一行
#         stats_path = subdir / "meta" / "episodes_stats.jsonl"
        
#         if not stats_path.exists():
#             print(f"跳过 {subdir.name}: 未找到统计文件 {stats_path}")
#             continue

#         print(f"正在处理: {subdir.name}")

#         # 初始化当前子文件夹的全局统计量
#         folder_stats = {
#             "action": {"min": None, "max": None},
#             "observation.state": {"min": None, "max": None}
#         }

#         try:
#             with open(stats_path, 'r', encoding='utf-8') as f:
#                 for line in f:
#                     data = json.loads(line.strip())
#                     # 获取 stats 字段
#                     stats_block = data.get('stats', {})
                    
#                     for key in ["action", "observation.state"]:
#                         if key not in stats_block:
#                             continue
                        
#                         curr_min = stats_block[key]['min']
#                         curr_max = stats_block[key]['max']
                        
#                         # 如果是第一次读取，根据数据的长度初始化
#                         if folder_stats[key]["min"] is None:
#                             folder_stats[key]["min"] = list(curr_min)
#                             folder_stats[key]["max"] = list(curr_max)
#                         else:
#                             # 动态更新全局 min/max (支持不同维度，虽然同一文件夹内通常维度一致)
#                             folder_stats[key]["min"] = [
#                                 min(a, b) for a, b in zip(folder_stats[key]["min"], curr_min)
#                             ]
#                             folder_stats[key]["max"] = [
#                                 max(a, b) for a, b in zip(folder_stats[key]["max"], curr_max)
#                             ]
            
#             # 检查是否成功获取到了数据
#             if folder_stats["action"]["min"] is not None and folder_stats["observation.state"]["min"] is not None:
#                 action_dim = len(folder_stats["action"]["min"])
#                 state_dim = len(folder_stats["observation.state"]["min"])
                
#                 # 构建特殊的 Key 格式
#                 # entry_key = f"Split_{subdir.name}_state-{state_dim}_action-{action_dim}"
#                 final_results[subdir.name] = folder_stats
#             else:
#                 print(f"警告: {subdir.name} 的文件中缺少 action 或 observation.state 数据")

#         except Exception as e:
#             print(f"处理 {subdir.name} 时出错: {e}")

#     # 将结果写入 JSON 文件
#     with open(output_json, 'w', encoding='utf-8') as out_f:
#         json.dump(final_results, out_f, indent=4, ensure_ascii=False)
    
#     print(f"\n处理完成！结果已保存至: {output_json}")

# # --- 配置参数 ---
# input_directory = "/inspire/dataset/robocoin/v1"
# output_filename = "global_dataset_stats.json"

# calculate_all_stats(input_directory, output_filename)