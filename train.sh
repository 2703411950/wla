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

torchrun --nproc-per-node=1 train.py \
    --run_name robotwin_place_bread_basket_with_egodex_all_image_action \
    --config_file robotwin_place_bread_basket_with_egodex_all_image_action.yaml \
    --base_dir ./ \
    --logging_dir log \
    > log/robotwin_place_bread_basket_with_egodex_all_image_action.log 2>&1