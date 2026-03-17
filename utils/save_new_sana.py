from diffusers import SanaTransformer2DModel
import torch
from torch import nn

transformer = SanaTransformer2DModel.from_pretrained(
    "/inspire/hdd/project/qproject-fundationmodel/yangyi-253108120173/yangyi/.cache/models/Sana_600M_512px_diffusers",
    subfolder="transformer_old",     
)

transformer.patch_embed.proj.in_channels = 64
transformer.patch_embed.in_channels = 64
transformer.config.in_channels = 64
transformer.config.out_channels = 64

# old_weight = transformer.patch_embed.proj.weight.data
# # new_tensor = torch.zeros_like(old_weight)
# new_tensor = old_weight * 0.5

# new_weight_data = torch.cat([new_tensor, new_tensor], dim=1) 
# transformer.patch_embed.proj.weight = nn.Parameter(new_weight_data)

# old_weight = transformer.proj_out.weight.data
# # new_tensor = torch.zeros_like(old_weight)
# new_weight_data = torch.cat([old_weight, old_weight], dim=0) 
# transformer.proj_out.weight = nn.Parameter(new_weight_data)

# old_bias = transformer.proj_out.bias.data
# # new_tensor = torch.zeros_like(old_bias)
# new_bias_data = torch.cat([old_bias, old_bias], dim=0) 
# transformer.proj_out.bias = nn.Parameter(new_bias_data)


old_weight = transformer.patch_embed.proj.weight.data
new_tensor = torch.zeros_like(old_weight)
new_weight_data = torch.cat([old_weight, new_tensor], dim=1) 
transformer.patch_embed.proj.weight = nn.Parameter(new_weight_data)

old_weight = transformer.proj_out.weight.data
new_tensor = torch.zeros_like(old_weight)
new_weight_data = torch.cat([old_weight, new_tensor], dim=0) 
transformer.proj_out.weight = nn.Parameter(new_weight_data)

old_bias = transformer.proj_out.bias.data
new_tensor = torch.zeros_like(old_bias)
new_bias_data = torch.cat([old_bias, new_tensor], dim=0) 
transformer.proj_out.bias = nn.Parameter(new_bias_data)


print(type(transformer.proj_out.weight))
print(type(transformer.proj_out.weight.data))
print(transformer.proj_out.weight.shape)
print(transformer.proj_out.weight.data.shape)

print(type(transformer.proj_out.bias))
print(type(transformer.proj_out.bias.data))
print(transformer.proj_out.bias.shape)
print(transformer.proj_out.bias.data.shape)

transformer.save_pretrained("/inspire/hdd/project/qproject-fundationmodel/yangyi-253108120173/yangyi/.cache/new_sana")
