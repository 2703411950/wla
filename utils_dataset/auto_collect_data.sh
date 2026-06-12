#!/bin/bash

# =================配置区域=================
WORK_DIR="/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/RoboTwin"
CONDA_ENV="RoboTwin"

# 定义任务列表（数组结构，方便扩展）
# 依次是: hanging_mug -> move_can_pot -> open_laptop
TASK_LIST=(
    # "adjust_bottle"
    # "beat_block_hammer"
    # "blocks_ranking_rgb"
    # "blocks_ranking_size"
    # "click_alarmclock"
    # "click_bell"
    # "dump_bin_bigbin"
    # "grab_roller"
    # "handover_block"
    # "handover_mic"

    # "hanging_mug"
    # "lift_pot"
    # "move_can_pot"
    # "move_pillbottle_pad"
    # "move_playingcard_away"

    # "move_stapler_pad"
    # "open_laptop"
    # "open_microwave"
    # "pick_diverse_bottles"
    # "pick_dual_bottles"
    # "place_a2b_left"
    # "place_a2b_right"
    # "place_bread_basket"
    # "place_bread_skillet"
    # "place_burger_fries"

    # "place_can_basket"
    # "place_cans_plasticbox"
    # "place_container_plate"
    # "place_dual_shoes"
    # "place_empty_cup"
    # "place_fan"
    # "place_mouse_pad"
    # "place_object_basket"
    # "place_object_scale"
    # "place_object_stand"

    # "place_phone_stand"
    # "place_shoe"
    # "press_stapler"
    # "put_bottles_dustbin"
    # "put_object_cabinet"
    # "rotate_qrcode"
    "scan_object"
    # "shake_bottle"
    # "shake_bottle_horizontally"
    # "stack_blocks_three"

    # "stack_blocks_two"
    # "stack_bowls_three"
    # "stack_bowls_two"
    # "stamp_seal"
    # "turn_switch"
)

# 定义需要运行的数据类型（如果需要增加其他类型，也可在此添加）
DATA_TYPES=(
    "demo_clean"
    "demo_randomized"
)

# =================执行逻辑=================

# 1. 遍历每一个任务名
for TASK_NAME in "${TASK_LIST[@]}"; do
    
    # 2. 遍历每一个数据类型 (clean 和 randomized)
    for DATA_TYPE in "${DATA_TYPES[@]}"; do
        
        # 拼接会话名称，例如: hanging_mug_demo_clean
        SESSION_NAME="${TASK_NAME}_${DATA_TYPE}"
        
        echo "------------------------------------------------------"
        echo "正在启动任务: $TASK_NAME ($DATA_TYPE)"
        echo "会话名称: $SESSION_NAME"

        # 检查会话是否已存在，避免重复创建报错
        tmux has-session -t "$SESSION_NAME" 2>/dev/null

        if [ $? != 0 ]; then
            # --- 创建新会话 ---
            tmux new-session -d -s "$SESSION_NAME"

            # --- 发送命令 ---
            # 1. 加载 bash 配置
            tmux send-keys -t "$SESSION_NAME" "source ~/.bashrc" C-m
            # 2. 激活 conda 环境
            tmux send-keys -t "$SESSION_NAME" "conda activate $CONDA_ENV" C-m
            # 3. 进入工作目录
            tmux send-keys -t "$SESSION_NAME" "cd $WORK_DIR" C-m
            # 4. 执行具体的采集脚本 (注意这里使用了变量)
            # 对应原脚本: bash collect_data.sh hanging_mug demo_clean 0
            tmux send-keys -t "$SESSION_NAME" "bash collect_data.sh $TASK_NAME $DATA_TYPE 0" C-m

            echo "-> 启动成功。"
        else
            echo "-> [跳过] 会话 $SESSION_NAME 已存在。"
        fi
        
        # 稍微暂停一下，避免瞬间发起太多请求导致打印混乱
        sleep 1
    done
done

echo "======================================================"
echo "所有任务处理完毕！"
echo "使用 'tmux ls' 查看当前运行的会话。"