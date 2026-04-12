# Save huggingface checkpoint as simplified models
import os
import sys
import torch
sys.path.append(os.getcwd())
from models.mantis import Mantis
from diffusers import SanaTransformer2DModel

model_path = "/inspire/hdd/project/qproject-fundationmodel/yangyi-253108120173/yangyi/RoboTwin/policy/Mantis_flow_depth_use_metaquery/output_piper_put_object_into_bag_image_action/mantis_piper_put_object_into_bag_image_action/checkpoint-40000"
mantis = Mantis.from_pretrained(
    model_path,
)
mantis.save_pretrained("/inspire/hdd/project/qproject-fundationmodel/yangyi-253108120173/yangyi/cache_models/")












# mantis.load_state_dict(torch.load("model.pt"))
# mantis.save_pretrained("save_dir")

# from transformers import Qwen3VLForConditionalGeneration
# from diffusers import SanaTransformer2DModel

# mantis.model.mllm_backbone = Qwen3VLForConditionalGeneration.from_pretrained(
#     "/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/.cache/models/RynnBrain-2B_1111111"
# )

# mantis.model.transformer = SanaTransformer2DModel.from_pretrained(
#     "/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/.cache/models/Sana_600M_512px_diffusers",
#     subfolder="transformer_new",
#     torch_dtype=torch.bfloat16,
#     use_safetensors=True,         
# )

# mantis.model.mllm_backbone.resize_token_embeddings(151970)

# mantis.save_pretrained("/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/.cache/models/Mantis")