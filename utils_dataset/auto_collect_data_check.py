#!/usr/bin/env python3
import os
from pathlib import Path

def check_data_structure(root_path_str):
    root_path = Path(root_path_str)
    
    if not root_path.exists():
        print(f"❌ 错误: 路径 '{root_path}' 不存在")
        return
    
    # 获取子文件夹
    subfolders = [f for f in root_path.iterdir() if f.is_dir()]
    print(f"📁 总子文件夹数量: {len(subfolders)}")
    
    if len(subfolders) != 50:
        print(f"⚠️  警告: 子文件夹数量为 {len(subfolders)}，不是预期的50个")
    
    issues = []
    
    for subfolder in sorted(subfolders):
        folder_name = subfolder.name
        problems = []
        
        # 检查 demo_clean
        demo_clean = subfolder / "demo_clean" / "data"
        if not demo_clean.exists():
            problems.append("❌ 缺少 demo_clean/data")
        else:
            clean_files = [f for f in demo_clean.iterdir() 
                          if f.name.startswith("episode") and f.name.endswith(".hdf5")]
            if len(clean_files) != 50:
                problems.append(f"❌ demo_clean/data 有 {len(clean_files)} 个hdf5文件 (应为50)")
            else:
                # 验证文件名连续性
                expected = {f"episode{i}.hdf5" for i in range(50)}
                actual = {f.name for f in clean_files}
                if expected != actual:
                    problems.append("❌ demo_clean/data 文件名不连续")
        
        # 检查 demo_randomized
        demo_randomized = subfolder / "demo_randomized" / "data"
        if not demo_randomized.exists():
            problems.append("❌ 缺少 demo_randomized/data")
        else:
            rand_files = [f for f in demo_randomized.iterdir() 
                         if f.name.startswith("episode") and f.name.endswith(".hdf5")]
            if len(rand_files) != 500:
                problems.append(f"❌ demo_randomized/data 有 {len(rand_files)} 个hdf5文件 (应为500)")
            else:
                expected = {f"episode{i}.hdf5" for i in range(500)}
                actual = {f.name for f in rand_files}
                if expected != actual:
                    problems.append("❌ demo_randomized/data 文件名不连续")
        
        if problems:
            issues.append((folder_name, problems))
    
    # 输出结果
    print("\n" + "="*70)
    if not issues and len(subfolders) == 50:
        print("✅ 所有检查通过！结构符合要求")
    else:
        print(f"❌ 发现 {len(issues)} 个不符合要求的子文件夹:\n")
        for folder, probs in issues:
            print(f"▸ {folder}")
            for p in probs:
                print(f"   {p}")
            print()
    print("="*70)
    print(f"总结: {len(subfolders)-len(issues)}/{len(subfolders)} 个文件夹符合要求")
    print("="*70)

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        check_data_structure(sys.argv[1])
    else:
        # 默认路径（请根据实际情况修改）
        default_path = "/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/RoboTwin/data"
        print(f"使用默认路径: {default_path}")
        check_data_structure(default_path)