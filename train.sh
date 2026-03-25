# Available config_file options: libero_spatial_image_action.yaml, libero_object_image_action.yaml, libero_goal_image_action.yaml, libero_long_image_action.yaml

# torchrun --nproc-per-node=8 train.py \
#     --run_name mantis_libero_spatial_image_action \
#     --config_file libero_spatial_image_action.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/mantis_libero_spatial_image_action.log 2>&1

# torchrun --nproc-per-node=8 train.py \
#     --run_name mantis_robotwin_beat_block_hammer_image_action \
#     --config_file robotwin_beat_block_hammer-demo_clean-50_image_action.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/mantis_robotwin_image_action_beat_block_hammer.log 2>&1

# torchrun --nproc-per-node=8 train.py \
#     --run_name mantis_robotwin_blocks_ranking_rgb_image_action \
#     --config_file robotwin_blocks_ranking_rgb-demo_clean-50_image_action.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/mantis_robotwin_image_action_blocks_ranking_rgb.log 2>&1


# torchrun --nproc-per-node=8 train.py \
#     --run_name mantis_robotwin_click_bell_image_action \
#     --config_file robotwin_click_bell-demo_clean-50_image_action.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/mantis_robotwin_image_action_click_bell.log 2>&1


# torchrun --nproc-per-node=8 train.py \
#     --run_name mantis_robotwin_lift_pot_image_action \
#     --config_file robotwin_lift_pot-demo_clean-50_image_action.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/mantis_robotwin_image_action_lift_pot.log 2>&1


# torchrun --nproc-per-node=8 train.py \
#     --run_name mantis_robotwin_pick_dual_bottles_image_action \
#     --config_file robotwin_pick_dual_bottles-demo_clean-50_image_action.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/mantis_robotwin_image_action_pick_dual_bottles.log 2>&1


# torchrun --nproc-per-node=8 train.py \
#     --run_name mantis_robotwin_all \
#     --config_file robotwin_all_image_action.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/mantis_robotwin_image_action_all.log 2>&1

# torchrun --nproc-per-node=8 train.py \
#     --run_name mantis_robotwin_adjust_bottle_ablation_action \
#     --config_file robotwin_adjust_bottle_ablation_action.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/mantis_robotwin_adjust_bottle_ablation_action.log 2>&1

# torchrun --nproc-per-node=8 train.py \
    # --run_name mantis_robotwin_click_bell_image_action \
    # --config_file robotwin_click_bell_image_action.yaml \
    # --base_dir ./ \
    # --logging_dir log \
    # > log/mantis_robotwin_click_bell_image_action.log 2>&1

# torchrun --nproc-per-node=8 train.py \
#     --run_name mantis_robotwin_all_image_action \
#     --config_file robotwin_all_image_action.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/robotwin_all_image_action.log 2>&1

torchrun --nproc-per-node=8 train.py \
    --run_name mantis_robotwin_all_image_action_continue_action \
    --config_file robotwin_all_image_action_continue_action.yaml \
    --base_dir ./ \
    --logging_dir log \
    > log/robotwin_all_image_action_continue_action.log 2>&1

# torchrun --nproc-per-node=8 train.py \
#     --run_name mantis_robotwin_all_action_qwen3_4B \
#     --config_file robotwin_all_action_qwen3_4B.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/robotwin_all_action_qwen3_4B.log 2>&1

# torchrun --nproc-per-node=8 train.py \
#     --run_name mantis_robotwin_all_image_action_use_all_hidden_states \
#     --config_file robotwin_all_image_action_use_all_hidden_states.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/robotwin_all_image_action_use_all_hidden_states.log 2>&1

# torchrun --nproc-per-node=8 train.py \
#     --run_name mantis_robotwin_all_image_action_qwen3_4B \
#     --config_file robotwin_all_image_action_qwen3_4B.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/robotwin_all_image_action_qwen3_4B.log 2>&1

# torchrun --nproc-per-node=8 train.py \
#     --run_name mantis_robotwin_all_image_action_512 \
#     --config_file robotwin_all_image_action_512.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/robotwin_all_image_action_512.log 2>&1

# torchrun --nproc-per-node=8 train.py \
#     --run_name mantis_robotwin_all_image_action_wo_history \
#     --config_file robotwin_all_image_action_wo_history.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/robotwin_all_image_action_wo_history.log 2>&1

# torchrun --nproc-per-node=8 train.py \
#     --run_name mantis_egodex_image \
#     --config_file egodex_image.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/egodex_image.log 2>&1

# torchrun --nproc-per-node=8 train.py \
#     --run_name robotwin_video_adjust_bottle_heterog_robot_ablation_image \
#     --config_file robotwin_video_adjust_bottle_heterog_robot_ablation_image.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/mantis_robotwin_video_adjust_bottle_heterog_robot_ablation_image.log 2>&1


# torchrun --nproc-per-node=8 train.py \
#     --run_name robotwin_adjust_bottle_part_image_action \
#     --config_file robotwin_adjust_bottle_part_image_action.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/robotwin_adjust_bottle_part_image_action.log 2>&1