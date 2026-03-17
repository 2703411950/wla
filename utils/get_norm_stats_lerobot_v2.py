# import json

# def calculate_global_action_stats(jsonl_path):
#     global_min = [float('inf')] * 14
#     global_max = [float('-inf')] * 14
    
#     with open(jsonl_path, 'r', encoding='utf-8') as f:
#         for line in f:
#             data = json.loads(line.strip())
#             action_min = data['stats']['action']['min']
#             action_max = data['stats']['action']['max']
            
#             for i in range(14):
#                 if action_min[i] < global_min[i]:
#                     global_min[i] = action_min[i]
            
#             for i in range(14):
#                 if action_max[i] > global_max[i]:
#                     global_max[i] = action_max[i]
    
#     print(f"action.min global minimums per position: {global_min}")
#     print(f"action.max global maximums per position: {global_max}")

# calculate_global_action_stats("/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/RoboTwin/policy/pi0/lerobot_data/place_dual_shoes-demo_clean-50/meta/episodes_stats.jsonl")








import json
from pathlib import Path

def calculate_global_action_stats(jsonl_paths):
    global_min = [float('inf')] * 14
    global_max = [float('-inf')] * 14

    for file_idx, jsonl_path in enumerate(jsonl_paths):
        file_path = Path(jsonl_path)
        if not file_path.exists():
            print(f"警告: 文件 {jsonl_path} 不存在，跳过该文件")
            continue
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                print(f"正在处理文件 ({file_idx+1}/{len(jsonl_paths)}): {jsonl_path}")
                line_count = 0
                
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        action_min = data['stats']['observation.state']['min']
                        action_max = data['stats']['observation.state']['max']
                        if len(action_min) != 14 or len(action_max) != 14:
                            print(f"警告: 行 {line_count+1} 的数据维度不是14，跳过该行")
                            continue
                        for i in range(14):
                            if action_min[i] < global_min[i]:
                                global_min[i] = action_min[i]
                        for i in range(14):
                            if action_max[i] > global_max[i]:
                                global_max[i] = action_max[i]
                        
                        line_count += 1
                    
                    except json.JSONDecodeError:
                        print(f"警告: 行 {line_count+1} 的 JSON 格式错误，跳过该行")
                    except KeyError as e:
                        print(f"警告: 行 {line_count+1} 缺少键 {e}，跳过该行")
                
                print(f"文件 {jsonl_path} 处理完成，共处理 {line_count} 行有效数据")
        
        except Exception as e:
            print(f"错误: 处理文件 {jsonl_path} 时发生异常 - {e}")
            continue

    print("\n=== 全局统计结果 ===")
    print(f"action.min 全局最小值 (14个维度): {global_min}")
    print(f"action.max 全局最大值 (14个维度): {global_max}")

    return {
        'global_min': global_min,
        'global_max': global_max
    }

if __name__ == "__main__":
    file_list = [
        "/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/RoboTwin/policy/pi0/lerobot_data/adjust_bottle_demo_clean-50/meta/episodes_stats.jsonl",
        "/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/RoboTwin/policy/pi0/lerobot_data/adjust_bottle_demo_randomized-500/meta/episodes_stats.jsonl",
        "/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/RoboTwin/policy/pi0/lerobot_data/beat_block_hammer_demo_clean-50/meta/episodes_stats.jsonl",
        "/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/RoboTwin/policy/pi0/lerobot_data/beat_block_hammer_demo_randomized-500/meta/episodes_stats.jsonl",
        "/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/RoboTwin/policy/pi0/lerobot_data/click_alarmclock_demo_clean-50/meta/episodes_stats.jsonl",
        "/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/RoboTwin/policy/pi0/lerobot_data/click_alarmclock_demo_randomized-500/meta/episodes_stats.jsonl",
        "/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/RoboTwin/policy/pi0/lerobot_data/click_bell_demo_clean-50/meta/episodes_stats.jsonl",
        "/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/RoboTwin/policy/pi0/lerobot_data/click_bell_demo_randomized-500/meta/episodes_stats.jsonl",
    ]
    results = calculate_global_action_stats(file_list)