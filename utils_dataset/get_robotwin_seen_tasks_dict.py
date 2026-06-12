import os
import json
from tqdm import tqdm

def generate_seen_tasks_json():
    data_dir = "/inspire/hdd/project/qproject-fundationmodel/yangyi-253108120173/yangyi/datasets/RoboTwin2.0/dataset"
    output_file = "/inspire/hdd/project/qproject-fundationmodel/yangyi-253108120173/yangyi/RoboTwin/policy/Mantis_flow_depth/configs/robotwin_seen_tasks.json"
    
    if not os.path.exists(data_dir):
        print(f"错误: 找不到 '{data_dir}' 文件夹！请确保脚本与 '{data_dir}' 文件夹在同一目录下。")
        return

    result_dict = {}
    categories = ["aloha-agilex_clean_50", "aloha-agilex_randomized_500"]
    task_names =[d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
    tasks_to_process =[(task, cat) for task in task_names for cat in categories]
    
    for task_name, category in tqdm(tasks_to_process, desc="提取进度", ncols=100):
        instructions_dir = os.path.join(data_dir, task_name, category, "instructions")
        if category == "aloha-agilex_clean_50":
            dict_key = f"{task_name}-demo_clean"
        elif category == "aloha-agilex_randomized_500":
            dict_key = f"{task_name}-demo_randomized"
        unique_seen_instructions = set()
        
        if os.path.exists(instructions_dir):
            json_files = [f for f in os.listdir(instructions_dir) if f.endswith(".json")]

            for filename in json_files:
                file_path = os.path.join(instructions_dir, filename)
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        json_data = json.load(f)
                        seen_list = json_data.get("seen",[])
                        unique_seen_instructions.update(seen_list)
                except Exception as e:
                    tqdm.write(f"读取或解析 {file_path} 时发生错误: {e}")
        else:
            tqdm.write(f"警告: 找不到路径 {instructions_dir}")

        result_dict[dict_key] = list(unique_seen_instructions)

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, indent=4, ensure_ascii=False)
        
    print(f"\n🎉 处理完成！成功生成文件: {output_file}，共包含了 {len(result_dict)} 个键。")

if __name__ == "__main__":
    generate_seen_tasks_json()