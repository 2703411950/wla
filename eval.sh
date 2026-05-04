#!/bin/bash

policy_name=Mantis_flow_depth_use_metaquery # [TODO] 
task_name=${1} # place_bread_basket
task_config=${2} # demo_clean / demo_randomized
ckpt_setting=${3} # Mantis_flow_depth_use_metaquery
seed=${4} # 0 
gpu_id=${5} # 0
# [TODO] add parameters here

export CUDA_VISIBLE_DEVICES=${gpu_id}
echo -e "\033[33mgpu id (to use): ${gpu_id}\033[0m"

cd ../.. # move to root

PYTHONWARNINGS=ignore::UserWarning \
python script/eval_policy.py --config policy/$policy_name/deploy_policy.yml \
    --overrides \
    --task_name ${task_name} \
    --task_config ${task_config} \
    --ckpt_setting ${ckpt_setting} \
    --seed ${seed} \
    --policy_name ${policy_name} 
    # [TODO] add parameters here

# bash eval.sh place_bread_basket demo_clean Mantis_flow_depth_use_metaquery 0 0