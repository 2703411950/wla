# Save huggingface checkpoint as simplified models
import os
import sys
import torch
sys.path.append(os.getcwd())
from models.mantis import Mantis

model_path = "/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/RoboTwin/policy/Mantis_flow_depth_use_metaquery/output_robotwin_all_image_action_old/mantis_robotwin_all_image_action/checkpoint-210000"
mantis = Mantis.from_pretrained(
    model_path,
)
mantis.



# mantis.save_pretrained("save_dir")


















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