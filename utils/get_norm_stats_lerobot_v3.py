import json
import numpy as np
from pathlib import Path

def compute_global_stats(root_dir):
    root_path = Path(root_dir)
    
    # 初始化全局统计字典，每个维度的 min 设为正无穷大，max 设为负无穷大
    global_stats = {
        "action": {
            "min": np.full(16, np.inf),
            "max": np.full(16, -np.inf)
        },
        "observation.state": {
            "min": np.full(16, np.inf),
            "max": np.full(16, -np.inf)
        }
    }
    
    # 使用 glob 自动匹配结构: 任务文件夹 / 类别文件夹 / meta / stats.json
    # 例如: adjust_bottle/aloha-agilex_clean_50/meta/stats.json
    json_files = list(root_path.glob("*/*/meta/stats.json"))
    
    print(json_files)
    
    if not json_files:
        print(f"未在 '{root_dir}' 下找到任何 stats.json 文件，请检查路径。")
        return
    
    print(f"共找到 {len(json_files)} 个 stats.json 文件，正在计算全局极值...")
    
    # 遍历所有找到的 stats.json
    for file_path in json_files:
        with open(file_path, 'r', encoding='utf-8') as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                print(f"警告: 文件 {file_path} 不是有效的 JSON 格式。")
                continue
            
            # 分别处理 action 和 observation.state
            for key in ["action", "observation.state"]:
                if key in data:
                    # 提取当前的 min 和 max，转换为 numpy 数组
                    local_min = np.array(data[key]["min"])
                    local_max = np.array(data[key]["max"])
                    
                    # 确保维度是 16
                    if len(local_min) == 16 and len(local_max) == 16:
                        # 逐元素比较，保留全局最小和最大
                        global_stats[key]["min"] = np.minimum(global_stats[key]["min"], local_min)
                        global_stats[key]["max"] = np.maximum(global_stats[key]["max"], local_max)
                    else:
                        print(f"警告: {file_path} 中的 '{key}' 维度不是16维。")
                else:
                    print(f"警告: 文件 {file_path} 中缺少 '{key}' 键。")

    # 将 numpy 数组转回普通的 Python 列表，方便保存为 JSON
    result = {
        "action": {
            "min": global_stats["action"]["min"].tolist(),
            "max": global_stats["action"]["max"].tolist()
        },
        "observation.state": {
            "min": global_stats["observation.state"]["min"].tolist(),
            "max": global_stats["observation.state"]["max"].tolist()
        }
    }
    
    # 在控制台打印结果
    print("\n=== 16维度的全局统计结果 ===")
    print(json.dumps(result, indent=4))
    
    # 将汇总的结果保存为一个新的 global_stats.json 文件放在根目录下
    out_file = root_path / "global_stats.json"
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=4)
    print(f"\n计算完成！全局结果已保存至: {out_file.absolute()}")

if __name__ == "__main__":
    # 如果你的脚本和 RoboTwin-LeRobot-v3.0 文件夹在同一个目录，保持原样即可
    # 如果不是，请修改这里的路径为绝对路径
    TARGET_DIR = "/inspire/hdd/project/qproject-fundationmodel/yangyi-253108120173/yangyi/datasets/RoboTwin-LeRobot-v3.0-eef"
    compute_global_stats(TARGET_DIR)