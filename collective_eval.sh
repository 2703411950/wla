#!/bin/bash

# 定义 4 个任务名称和 2 个评测环境
TASKS=("place_object_basket" "place_object_scale")    
ENVS=("demo_clean" "demo_randomized")

# 计数器，用于均匀分配 0,1,2,3 号显卡
INDEX=0

echo "开始批量启动 tmux 评测任务..."

for TASK in "${TASKS[@]}"; do
    for ENV in "${ENVS[@]}"; do
        
        # 计算显卡 ID (0, 1, 2, 3 循环分配)
        GPU_ID=$((INDEX % 2))
        
        # 格式化 tmux 会话名称 (例如将 demo_clean 转为 clean，拼接出 click_alarmclock_clean)
        ENV_SUFFIX=${ENV#demo_}
        SESSION_NAME="${TASK}_${ENV_SUFFIX}"
        
        echo "正在建立终端: ${SESSION_NAME} | 任务: ${TASK} | 环境: ${ENV} | GPU: ${GPU_ID}"
        
        # 1. 在后台创建一个分离的 tmux 会话
        tmux new-session -d -s "${SESSION_NAME}"
        
        # 2. 发送环境初始化命令
        # 注意：此处加上 sleep 是为了防止 8 个终端同时执行 conda init 从而引发修改 ~/.bashrc 的读写冲突
        tmux send-keys -t "${SESSION_NAME}" "/inspire/hdd/project/qproject-fundationmodel/yangyi-253108120173/yangyi/miniconda3/bin/conda init" C-m
        tmux send-keys -t "${SESSION_NAME}" "sleep 1" C-m
        tmux send-keys -t "${SESSION_NAME}" "source ~/.bashrc" C-m
        
        # 3. 激活 Conda 环境
        tmux send-keys -t "${SESSION_NAME}" "conda activate RoboTwin" C-m
        
        # 4. 进入工作目录
        tmux send-keys -t "${SESSION_NAME}" "cd /inspire/hdd/project/qproject-fundationmodel/yangyi-253108120173/yangyi/RoboTwin/policy/Mantis_flow_depth_use_metaquery" C-m
        
        # 5. 运行评测命令 (最后跟上特定的 GPU_ID 和 0)
        tmux send-keys -t "${SESSION_NAME}" "sh eval.sh ${TASK} ${ENV} Mantis_flow_depth_use_metaquery 0 ${GPU_ID}" C-m
        
        # 计数器加一，错开时间创建下一个
        ((INDEX++))
        sleep 0.5
        
    done
done

echo "=========================================================="
echo "✅ 8 个评测任务已全部通过 tmux 在后台启动！"
echo "👉 使用 'tmux ls' 查看所有运行中的会话"
echo "👉 使用 'tmux attach -t <会话名>' (例如 tmux attach -t click_alarmclock_clean) 进入某个具体终端"
echo "👉 在 tmux 内部，按 'Ctrl+b' 然后按 'd' 即可退出当前终端并使其保持后台运行"