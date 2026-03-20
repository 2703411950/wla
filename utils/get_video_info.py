import os
import json
import cv2

def generate_video_metadata(root_dir, output_json):
    """
    遍历指定目录，获取MP4视频的相对路径、帧数，并生成JSON文件。
    
    :param root_dir: 包含视频的根目录路径
    :param output_json: 输出的JSON文件路径
    """
    video_records =[]
    
    # 使用 os.walk 递归遍历所有子文件夹
    for dirpath, dirnames, filenames in os.walk(root_dir):
        for filename in filenames:
            # 筛选 mp4 文件（忽略大小写）
            if filename.lower().endswith('.mp4'):
                # 视频的绝对路径
                abs_path = os.path.join(dirpath, filename)
                
                # 视频相对于根目录的相对路径
                # 比如把绝对路径转换为类似 "subfolder1/video1.mp4" 的形式
                rel_path = os.path.relpath(abs_path, root_dir)
                
                # 使用 OpenCV 读取视频以获取帧数
                cap = cv2.VideoCapture(abs_path)
                
                if not cap.isOpened():
                    print(f"⚠️ 无法打开视频文件: {abs_path}")
                    continue
                
                # 获取总帧数
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release() # 释放视频对象
                
                # 构建该视频的字典数据
                video_info = {
                    "relative_path": rel_path.replace("\\", "/"), # 统一使用正斜杠作为路径分隔符
                    "frame_count": frame_count,
                    "caption": "DEBUG"
                }
                
                video_records.append(video_info)
                print(f"✅ 处理完成: {rel_path} | 帧数: {frame_count}")
                
    # 将结果写入 JSON 文件
    with open(output_json, 'w', encoding='utf-8') as f:
        # indent=4 让输出的 json 格式化（美观），ensure_ascii=False 保证中文字符正常显示
        json.dump(video_records, f, indent=4, ensure_ascii=False)
        
    print(f"\n🎉 脚本执行完毕！共处理了 {len(video_records)} 个视频。")
    print(f"📄 结果已保存至: {output_json}")


if __name__ == "__main__":
    # ---------------- 配置区 ----------------
    # 替换为你实际的文件夹路径（绝对路径或相对路径均可）
    TARGET_DIRECTORY = "/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/datasets/RoboTwin-heterog-robot-videos" 
    
    # 替换为你想要保存的 JSON 文件名/路径
    OUTPUT_JSON_FILE = "/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/datasets/video_info.json"   
    # ----------------------------------------
    
    # 确保目标文件夹存在
    if not os.path.exists(TARGET_DIRECTORY):
        print(f"❌ 错误: 找不到文件夹 '{TARGET_DIRECTORY}'，请修改配置区的路径。")
    else:
        generate_video_metadata(TARGET_DIRECTORY, OUTPUT_JSON_FILE)