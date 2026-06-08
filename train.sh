# torchrun --nproc-per-node=8 train.py \
#     --run_name mantis_robotwin_all_image_action \
#     --config_file robotwin_all_image_action.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/robotwin_all_image_action.log 2>&1

# torchrun --nproc-per-node=1 train.py \
#     --run_name robotwin_place_bread_basket_with_human_video_image_action \
#     --config_file robotwin_place_bread_basket_with_human_video_image_action.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/robotwin_place_bread_basket_with_human_video_image_action.log 2>&1

# torchrun --nproc-per-node=1 train.py \
#     --run_name robotwin_place_bread_basket_with_egodex_all_image_action \
#     --config_file robotwin_place_bread_basket_with_egodex_all_image_action.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/robotwin_place_bread_basket_with_egodex_all_image_action.log 2>&1

# torchrun --nproc-per-node=8 train.py \
#     --run_name mantis_robotwin_all_image_action_100k_step \
#     --config_file robotwin_all_image_action_100k_step.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/robotwin_all_image_action_100k_step.log 2>&1

# torchrun --nproc-per-node=8 train.py \
#     --run_name mantis_robotwin_all_image_action_100k_step_grad_accum_4 \
#     --config_file robotwin_all_image_action_100k_step_grad_accum_4.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/robotwin_all_image_action_100k_step_grad_accum_4.log 2>&1

# torchrun --nproc-per-node=8 train.py \
#     --run_name mantis_libero_all_image_action \
#     --config_file libero_all_image_action.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/libero_all_image_action.log 2>&1

# torchrun --nproc-per-node=8 train.py \
#     --run_name mantis_robotwin_all_wo_pretrain_image_action_eef_64_metaqueries \
#     --config_file robotwin_all_wo_pretrain_image_action_eef_64_metaqueries.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/robotwin_all_wo_pretrain_image_action_eef_64_metaqueries.log 2>&1

# torchrun --nproc-per-node=8 train.py \
#     --run_name mantis_robotwin_all_wo_pretrain_image_action_4b_64_metaqueries \
#     --config_file robotwin_all_wo_pretrain_image_action_4b_64_metaqueries.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/robotwin_all_wo_pretrain_image_action_4b_64_metaqueries.log 2>&1

# torchrun --nproc-per-node=8 train.py \
#     --run_name mantis_libero_all_image \
#     --config_file libero_all_image.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/libero_all_image.log 2>&1

# torchrun --nproc-per-node=8 train.py \
#     --run_name mantis_libero_all_image_action \
#     --config_file libero_all_image_action.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/libero_all_image_action.log 2>&1

# torchrun --nproc-per-node=8 train.py \
#     --run_name mantis_libero_all_no_action_cond_image_action \
#     --config_file libero_all_no_action_cond_image_action.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/libero_all_no_action_cond_image_action.log 2>&1

torchrun --nproc-per-node=8 train.py \
    --run_name mantis_libero_10_no_action_cond_image_action \
    --config_file libero_10_no_action_cond_image_action.yaml \
    --base_dir ./ \
    --logging_dir log \
    > log/libero_10_no_action_cond_image_action.log 2>&1

# torchrun --nproc-per-node=8 train.py \
#     --run_name mantis_libero_all_raw_action_image_action \
#     --config_file libero_all_raw_action_image_action.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/libero_all_raw_action_image_action.log 2>&1

# torchrun --nproc-per-node=8 train.py \
#     --run_name mantis_robocoin_image_action \
#     --config_file robocoin_image_action.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/robocoin_image_action.log 2>&1

# torchrun --nproc-per-node=4 train.py \
#     --run_name mantis_piper_unscrew_the_bottle_cap_image_action \
#     --config_file piper_unscrew_the_bottle_cap_image_action.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/piper_unscrew_the_bottle_cap_image_action.log 2>&1

# torchrun --nproc-per-node=4 train.py \
#     --run_name mantis_piper_put_object_into_bag_image_action \
#     --config_file piper_put_object_into_bag_image_action.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/piper_put_object_into_bag_image_action.log 2>&1

# torchrun --nproc-per-node=4 train.py \
#     --run_name mantis_piper_stack_the_cups_image_action \
#     --config_file piper_stack_the_cups_image_action.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/piper_stack_the_cups_image_action.log 2>&1

torchrun --nproc-per-node=1 train.py \
    --run_name mantis_insert_hdmi_tactile_lerobot_image_action \
    --config_file insert_hdmi_tactile_lerobot_image_action.yaml \
    --base_dir ./ \
    --logging_dir log \
    > log/insert_hdmi_tactile_lerobot_image_action.log 2>&1