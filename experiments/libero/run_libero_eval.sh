# Available task_suite_name options: libero_spatial, libero_object, libero_goal, libero_10
# Available model_id options: Yysrc/LIBERO-Spatial, Yysrc/LIBERO-Object, Yysrc/LIBERO-Goal, Yysrc/LIBERO-Long or your own model path
# Available eval_mode options: action_chunking, temporal_ensemble, adaptive_temporal_ensemble

# export MJLIB_PATH=$HOME/.mujoco/mujoco200/bin/libmujoco200.so
# export MJKEY_PATH=$HOME/.mujoco/mujoco200/mjkey.txt
# export LD_LIBRARY_PATH=$HOME/.mujoco/mujoco200/bin:$LD_LIBRARY_PATH
# export MUJOCO_PY_MJPRO_PATH=$HOME/.mujoco/mujoco200/
# export MUJOCO_PY_MJKEY_PATH=$HOME/.mujoco/mujoco200/mjkey.txt
# export MUJOCO_GL="glfw"


# export MUJOCO_GL="egl"

# python experiments/libero/run_libero_eval.py \
#     --task_suite_name libero_10 \
#     --model_family Mantis_flow_depth_use_metaquery \
#     --model_id /inspire/hdd/project/qproject-fundationmodel/yangyi-253108120173/yangyi/RoboTwin/policy/Mantis_flow_depth_use_metaquery/output_libero_all_no_action_cond_image_loss_1_image_action/mantis_libero_all_no_action_cond_image_action/checkpoint-32670 \
#     --run_id_note None \
#     --use_wandb False \
#     --checkpoints_dir "" \
#     --local_log_dir experiments/libero_eval_logs \
#     --norm_file_path configs/norm_stats.json \
#     --unnorm_key libero_all


# python experiments/libero/run_libero_eval.py \
#     --task_suite_name libero_object \
#     --model_family Mantis_flow_depth_use_metaquery \
#     --model_id /inspire/hdd/project/qproject-fundationmodel/yangyi-253108120173/yangyi/RoboTwin/policy/Mantis_flow_depth_use_metaquery/output_libero_all_no_action_cond_image_action/mantis_libero_all_no_action_cond_image_action/checkpoint-100000 \
#     --run_id_note None \
#     --use_wandb False \
#     --checkpoints_dir "" \
#     --local_log_dir experiments/libero_eval_logs \
#     --norm_file_path configs/norm_stats.json \
#     --unnorm_key libero_all

python experiments/libero/run_libero_eval.py \
    --task_suite_name libero_10 \
    --model_family Mantis_flow_depth_use_metaquery \
    --model_id /inspire/hdd/project/qproject-fundationmodel/yangyi-253108120173/yangyi/RoboTwin/policy/Mantis_flow_depth_use_metaquery/output_libero_10_no_action_cond_image_action/mantis_libero_10_no_action_cond_image_action/checkpoint-24600 \
    --run_id_note None \
    --use_wandb False \
    --checkpoints_dir /inspire/hdd/project/qproject-fundationmodel/yangyi-253108120173/yangyi/RoboTwin/policy/Mantis_flow_depth_use_metaquery/checkpoints_libero_10_no_action_cond_image_action/whole_model/epoch29_27_step12000 \
    --local_log_dir experiments/libero_eval_logs \
    --norm_file_path configs/norm_stats.json \
    --unnorm_key libero_10
