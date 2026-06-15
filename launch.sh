# step1: open work dir
cd /mnt/netdata/Team/Personal/cyy/Mantis_flow_depth_use_metaqury

# step2: activate conda environment
source ~/miniconda3/bin/activate /mnt/netdata/Team/Personal/cyy/envs/wla

# step3: configure wandb (online logging)
export WANDB_API_KEY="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"
export WANDB_MODE="online"
export WANDB_PROJECT="wla_insert_hdmi_tactile_image_action"

# step4: launch training
# torchrun --nproc-per-node=4 train.py \
#     --run_name insert_hdmi_tactile_image_action_3w \
#     --config_file insert_hdmi_tactile_lerobot_image_action.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/insert_hdmi_tactile_image_action_3w.log 2>&1

torchrun --nproc-per-node=4 train.py \
    --run_name insert_hdmi_tactile_encoder_earlyfusion_image_action_3w \
    --config_file insert_hdmi_tactile_encoder_lerobot_image_action_earlyfusion.yaml \
    --base_dir ./ \
    --logging_dir log \
    > log/insert_hdmi_tactile_encoder_earlyfusion_image_action_3w.log 2>&1

# ============== 火山引擎机器学习平台(veMLP) 多 worker 分布式训练 ==============
# 平台会在每个实例自动注入下列环境变量，多 worker 任务对所有实例填这同一条入口命令即可，
# 不要手动写死 rank / master 地址：
#   MLP_WORKER_GPU    单实例 GPU 数（每台 8 卡即为 8）
#   MLP_WORKER_NUM    训练实例(机器)总数
#   MLP_ROLE_INDEX    当前实例编号(从 0 开始)，各实例不同
#   MLP_WORKER_0_HOST 主节点(worker0)地址
#   MLP_WORKER_0_PORT 主节点通信端口
# 下面的 ":-默认值" 只在本机单机调试时生效；在火山云上会被平台注入值覆盖。
GPUS_PER_NODE=${MLP_WORKER_GPU:-8}
NNODES=${MLP_WORKER_NUM:-1}
NODE_RANK=${MLP_ROLE_INDEX:-0}
MASTER_ADDR=${MLP_WORKER_0_HOST:-127.0.0.1}
MASTER_PORT=${MLP_WORKER_0_PORT:-29500}

# 多机通信如遇卡住/超时，按集群网络情况开启(火山云一般有 RDMA)：
# export NCCL_IB_DISABLE=0
# export NCCL_SOCKET_IFNAME=eth0
# export NCCL_DEBUG=INFO

# single node training
# torchrun \
#     --nnodes=${NNODES} \
#     --nproc-per-node=${GPUS_PER_NODE} \
#     --node-rank=${NODE_RANK} \
#     --master-addr=${MASTER_ADDR} \
#     --master-port=${MASTER_PORT} \
#     train.py \
#     --run_name insert_hdmi_tactile_image_action_3w \
#     --config_file insert_hdmi_tactile_lerobot_image_action.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/insert_hdmi_tactile_image_action_3w_node${NODE_RANK}.log 2>&1

# multi node training

# torchrun \
#     --nnodes=${NNODES} \
#     --nproc-per-node=${GPUS_PER_NODE} \
#     --node-rank=${NODE_RANK} \
#     --master-addr=${MASTER_ADDR} \
#     --master-port=${MASTER_PORT} \
#     train.py \
#     --run_name insert_hdmi_tactile_encoder_image_action_3w \
#     --config_file insert_hdmi_tactile_encoder_lerobot_image_action.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/insert_hdmi_tactile_encoder_image_action_3w_node${NODE_RANK}.log 2>&1

# torchrun \
#     --nnodes=${NNODES} \
#     --nproc-per-node=${GPUS_PER_NODE} \
#     --node-rank=${NODE_RANK} \
#     --master-addr=${MASTER_ADDR} \
#     --master-port=${MASTER_PORT} \
#     train.py \
#     --run_name insert_hdmi_tactile_encoder_earlyfusion_image_action_3w \
#     --config_file insert_hdmi_tactile_encoder_lerobot_image_action_earlyfusion.yaml \
#     --base_dir ./ \
#     --logging_dir log \
#     > log/insert_hdmi_tactile_encoder_earlyfusion_image_action_3w_node${NODE_RANK}.log 2>&1

torchrun \
    --nnodes=${NNODES} \
    --nproc-per-node=${GPUS_PER_NODE} \
    --node-rank=${NODE_RANK} \
    --master-addr=${MASTER_ADDR} \
    --master-port=${MASTER_PORT} \
    train.py \
    --run_name insert_hdmi_tactile_encoder_predict_tactile_image_action_3w \
    --config_file insert_hdmi_tactile_encoder_lerobot_image_action_predict_tactile.yaml \
    --base_dir ./ \
    --logging_dir log \
    > log/insert_hdmi_tactile_encoder_predict_tactile_image_action_3w_node${NODE_RANK}.log 2>&1


torchrun \
    --nnodes=${NNODES} \
    --nproc-per-node=${GPUS_PER_NODE} \
    --node-rank=${NODE_RANK} \
    --master-addr=${MASTER_ADDR} \
    --master-port=${MASTER_PORT} \
    train.py \
    --run_name insert_hdmi_tactile_marker_predict_tactile_image_action_3w \
    --config_file insert_hdmi_tactile_marker_lerobot_image_action_predict_tactile.yaml \
    --base_dir ./ \
    --logging_dir log \
    > log/insert_hdmi_tactile_marker_predict_tactile_image_action_3w_node${NODE_RANK}.log 2>&1

