from PIL import Image
from diffusers.models import AutoencoderDC
from torchvision.transforms.functional import to_tensor
from torchvision.transforms.functional import to_pil_image


vae = AutoencoderDC.from_pretrained(
    "Efficient-Large-Model/Sana_600M_512px_diffusers", 
    subfolder="vae", 
    use_safetensors=True
)


img = Image.open("/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/RoboTwin/policy/Mantis_flow_depth/test_VAE/frame_000007.png").convert("RGB").resize((640, 480))
target = head_camera_tensor = to_tensor(img)

latents = vae.encode(target.unsqueeze(0)).latent
# latents = vae.encode(target).latent
if (
    "shift_factor" in vae.config
    and vae.config.shift_factor is not None
):
    latents = latents - vae.config.shift_factor
latents = latents * vae.config.scaling_factor

latents = latents / vae.config.scaling_factor
if (
    "shift_factor" in vae.config
    and vae.config.shift_factor is not None
):
    latents = latents + vae.config.shift_factor
samples = vae.decode(latents).sample

image = to_pil_image(samples.squeeze(0))
image.save("/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/RoboTwin/policy/Mantis_flow_depth/test_VAE/construction.png")



