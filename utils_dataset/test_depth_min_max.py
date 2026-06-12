import os
import h5py
import numpy as np
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

# 核心配置
root_path = "/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/RoboTwin/data"
sub_folder_episode_map = {
    "demo_clean": 50,
    "demo_randomized": 500
}

def get_depth_extremes(file_path):
    """
    单个文件处理函数：只读取 head_camera 的 depth 数据并计算极值
    """
    if not os.path.exists(file_path):
        return None  # 文件不存在
    
    try:
        with h5py.File(file_path, "r") as root:
            # 优化：只读取需要的 dataset，不读取 RGB 和其他关节数据
            # 注意：根据你的hdf5结构，直接定位到 head_camera/depth
            if "/observation/head_camera/depth" in root:
                depth_data = root["/observation/head_camera/depth"][()]
                
                # 计算极值
                return (float(depth_data.max()), float(depth_data.min()))
            else:
                return None # 结构不对
    except Exception as e:
        # print(f"Error reading {file_path}: {e}")
        return None

def main():
    # 1. 收集所有需要处理的文件路径
    print("正在扫描文件列表...")
    task_folders = [
        f for f in os.listdir(root_path) 
        if os.path.isdir(os.path.join(root_path, f))
    ]
    
    all_file_paths = []
    
    for task_folder in task_folders:
        task_folder_path = os.path.join(root_path, task_folder)
        for sub_folder, episode_num in sub_folder_episode_map.items():
            current_path = os.path.join(task_folder_path, sub_folder)
            if not os.path.exists(current_path):
                continue
            
            # 生成该文件夹下所有理论上存在的路径
            for i in range(episode_num):
                file_path = os.path.join(current_path, "data", f"episode{i}.hdf5")
                all_file_paths.append(file_path)

    print(f"共发现 {len(all_file_paths)} 个潜在任务文件，开始并行处理...")

    global_max = -float('inf')
    global_min = float('inf')

    # 2. 使用多进程并行处理
    # max_workers 可以根据你的CPU核数调整，通常设置为 os.cpu_count() 或稍微小一点
    # 如果是机械硬盘(HDD)，设置过大反而会导致磁头乱跳降低速度，建议 4-8 左右
    # 如果是 SSD 或高性能集群存储，可以设置大一些 (16-32)
    workers = min(32, os.cpu_count() or 4) 
    
    with ProcessPoolExecutor(max_workers=workers) as executor:
        # 提交所有任务
        future_to_file = {executor.submit(get_depth_extremes, fp): fp for fp in all_file_paths}
        
        # 使用 tqdm 显示总体进度
        pbar = tqdm(total=len(all_file_paths), unit="file", desc="Computing Depth Stats")
        
        for future in as_completed(future_to_file):
            result = future.result()
            if result is not None:
                local_max, local_min = result
                if local_max > global_max:
                    global_max = local_max
                if local_min < global_min:
                    global_min = local_min
            
            pbar.update(1)
        
        pbar.close()

    print("=" * 80)
    if global_max == -float('inf'):
        print("未找到有效数据！")
    else:
        print(f"所有文件的全局深度最大值: {global_max}")
        print(f"所有文件的全局深度最小值: {global_min}")

if __name__ == "__main__":
    main()