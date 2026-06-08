torchrun --nproc-per-node=4 train.py \
    --run_name insert_hdmi_tactile_image_action \
    --config_file insert_hdmi_tactile_lerobot_image_action.yaml \
    --base_dir ./ \
    --logging_dir log \
    > log/insert_hdmi_tactile_image_action.log 2>&1

torchrun --nproc-per-node=4 train.py \
    --run_name insert_hdmi_image_action \
    --config_file insert_hdmi_no_tactile_lerobot_image_action.yaml \
    --base_dir ./ \
    --logging_dir log \
    > log/insert_hdmi_image_action.log 2>&1

torchrun --nproc-per-node=4 train.py \
    --run_name insert_hdmi_tactile_encoder_image_action_3w \
    --config_file insert_hdmi_tactile_encoder_lerobot_image_action.yaml \
    --base_dir ./ \
    --logging_dir log \
    > log/insert_hdmi_tactile_encoder_image_action_3w.log 2>&1
