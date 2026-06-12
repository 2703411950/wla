# Save huggingface checkpoint as simplified models
import os
import sys
import torch
sys.path.append(os.getcwd())
from models.mantis import Mantis

model_path = "/inspire/hdd/project/qproject-fundationmodel/yangyi-253108120173/yangyi/RoboTwin/policy/Mantis_flow_depth_use_metaquery/output_robotwin_all_wo_pretrain_image_action_eef_64_metaqueries/mantis_robotwin_all_wo_pretrain_image_action_eef_64_metaqueries/checkpoint-100000"
mantis = Mantis.from_pretrained(
    model_path,
)
mantis.save_pretrained("/inspire/hdd/project/qproject-fundationmodel/yangyi-253108120173/yangyi/cache_models/mantis_robotwin_all_wo_pretrain_image_action_eef_64_metaqueries")





# import os
# import sys
# import torch
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns

# sys.path.append(os.getcwd())
# from models.mantis import Mantis
# from diffusers import SanaTransformer2DModel

# # 1. 加载模型
# model_path = "/inspire/hdd/project/qproject-fundationmodel/yangyi-253108120173/yangyi/RoboTwin/policy/Mantis_flow_depth_use_metaquery/output_robocoin_image_action/mantis_robocoin_image_action/checkpoint-210000"
# mantis = Mantis.from_pretrained(
#     model_path,
# )

# # 2. 获取权重并转换为 Numpy 数组
# # detach() 用于分离计算图, cpu() 确保在CPU上处理, numpy() 转换格式, flatten() 展平为一维
# action_token = mantis.model.learnable_action_token
# weights = action_token.detach().cpu().numpy().flatten()


# max_val = weights.max()
# min_val = weights.min()
# mean_val = weights.mean()
# std_val = weights.std()
# median_val = np.median(weights)

# # 4. 打印统计结果
# print("=== learnable_action_token 权重统计 ===")
# print(f"最大值 (Max)      : {max_val:.6f}")
# print(f"最小值 (Min)      : {min_val:.6f}")
# print(f"平均值 (Mean)     : {mean_val:.6f}")
# print(f"中位数 (Median)   : {median_val:.6f}")
# print(f"标准差 (Std Dev)  : {std_val:.6f}")
# print(f"权重形状 (Shape)  : {action_token.shape}")

# # 5. 绘制概率分布图
# plt.figure(figsize=(10, 6))

# # 使用 seaborn 绘制带核密度曲线的直方图
# sns.histplot(weights, kde=True, bins=50, color='skyblue', edgecolor='black', stat="density")

# # 添加标注线
# plt.axvline(mean_val, color='red', linestyle='--', label=f'Mean: {mean_val:.4f}')
# plt.axvline(median_val, color='green', linestyle='-', label=f'Median: {median_val:.4f}')

# # 设置标题和标签
# plt.title('Probability Distribution of learnable_action_token Weights', fontsize=15)
# plt.xlabel('Weight Value', fontsize=12)
# plt.ylabel('Density', fontsize=12)
# plt.legend()
# plt.grid(axis='y', alpha=0.3)

# # 6. 保存并显示图片
# save_path = "weight_distribution.png"
# plt.savefig(save_path)
# print(f"\n分布图已保存至: {save_path}")
# plt.show()