import os
import torch
import numpy as np

from PIL import Image
from diffusers import AutoencoderKL, DDIMScheduler
from transformers import CLIPTextModel, CLIPTokenizer
import random

from src.mgd_pipelines.mgd_pipe import MGDPipe
from src.datasets.vitonhd import VitonHDDataset
import torchvision.transforms.functional as tf

# EXPERIMENT SETTINGS

NUM_VARIATIONS = 3

NUM_INFERENCE_STEPS = 40

GUIDANCE_SCALE = 7.5

# MULTI-LEVEL SKETCH CONDITIONING

GENERATION_MODES = {
    "structure_preserving": {
        "sketch_cond_rate": 1.0,
        "start_cond_rate": 0.0,
    },
    "balanced": {
        "sketch_cond_rate": 0.7,
        "start_cond_rate": 0.1,
    },
    "exploratory": {
        "sketch_cond_rate": 0.5,
        "start_cond_rate": 0.25,
    },
}

# SETTINGS

SD_PATH = r"C:\mgd_models\stable-diffusion-inpainting"

# MGD_WEIGHTS = r"C:\mgd_models\vitonhd.pth"

DATA_ROOT = (
    r"C:\Users\osun2\IdeaProjects"
    r"\multimodal-garment-designer-fork"
    r"\assets\data\vitonhd"
)

OUTPUT_DIR = "indiv_tests"

# OUTPUT DIRECTORY

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

# LOAD MGD UNET

print("Loading MGD UNet...")

unet = torch.hub.load(
    repo_or_dir="aimagelab/multimodal-garment-designer",
    source="github",
    model="mgd",
    dataset="vitonhd",
    pretrained=True
)

unet = unet.to("cpu")
unet.eval()

print("MGD UNet loaded!")

# LOAD STABLE DIFFUSION

print("Loading Stable Diffusion components...")

text_encoder = CLIPTextModel.from_pretrained(
    SD_PATH,
    subfolder="text_encoder",
    local_files_only=True
)

vae_config = AutoencoderKL.load_config(SD_PATH + "/vae")

vae = AutoencoderKL.from_config(vae_config)

vae.load_state_dict(
    torch.load(
        SD_PATH + "/vae/diffusion_pytorch_model.bin",
        map_location="cpu"
    )
)

tokenizer = CLIPTokenizer.from_pretrained(
    SD_PATH,
    subfolder="tokenizer",
    local_files_only=True
)

scheduler = DDIMScheduler.from_pretrained(
    SD_PATH,
    subfolder="scheduler",
    local_files_only=True
)

scheduler.set_timesteps(NUM_INFERENCE_STEPS)

# CREATE MGD PIPELINE

print("Creating MGD pipeline...")

mgd_pipe = MGDPipe(
    text_encoder=text_encoder,
    vae=vae,
    unet=unet,
    tokenizer=tokenizer,
    scheduler=scheduler,
)

print("MGD PIPELINE LOADED!")

# LOAD VITON-HD

print("Loading VITON-HD dataset...")

dataset = VitonHDDataset(
    dataroot_path=DATA_ROOT,
    phase="test",
    tokenizer=tokenizer,
    order="unpaired",

    outputlist=(
        "im_name",
        "image",
        "shape",
        "pose_map",
        "im_mask",
        "inpaint_mask",
        "parse_mask_total",
        "im_sketch",
    ),

    size=(512, 384),
)

print("Dataset loaded!")

# SELECT PERSON
# PERSON_INDEX = random.randrange(len(dataset))
PERSON_INDEX = 1873
sample = dataset[PERSON_INDEX]
im_parse = sample["im_parse"]

print("Using person sample:", PERSON_INDEX)
print("Image:", sample["im_name"])

# INPUTS
image = sample["image"].unsqueeze(0)
pose_map = sample["pose_map"].unsqueeze(0)
mask_image = sample["inpaint_mask"].unsqueeze(0)

# Because order="unpaired", this is the
# im_sketch_unpaired image internally.
sketch = sample["im_sketch"].unsqueeze(0)

# SAVE INPUTS
original_np = (image[0].permute(1, 2, 0).cpu().numpy())
original_np = (original_np + 1) / 2 * 255
original_np = np.clip(original_np, 0, 255).astype(np.uint8)

Image.fromarray(original_np).save(
    os.path.join(
        OUTPUT_DIR,
        "original_person.png"
    )
)

# MASK
mask_debug = mask_image[0].cpu()

if mask_debug.ndim == 3:
    mask_debug = mask_debug.squeeze(0)

mask_debug = mask_debug.numpy() * 255

mask_debug = np.clip(mask_debug, 0, 255).astype(np.uint8)

Image.fromarray(mask_debug).save(
    os.path.join(
        OUTPUT_DIR,
        "mask.png"
    )
)

# SKETCH

sketch_debug = sketch[0].cpu()

if sketch_debug.shape[0] == 1:
    sketch_debug = sketch_debug.squeeze(0)

sketch_debug = sketch_debug.numpy() * 255

sketch_debug = np.clip(sketch_debug, 0, 255).astype(np.uint8)

Image.fromarray(sketch_debug).save(
    os.path.join(
        OUTPUT_DIR,
        "garment_sketch.png"
    )
)

# ORIGINAL IMAGE FOR COMPOSITING

original_np = image[0].permute(1, 2, 0).cpu().numpy()
original_np = (original_np + 1) / 2 * 255
original_np = np.clip(original_np, 0, 255)

# MASK FOR COMPOSITING

mask_np = mask_image[0].cpu().numpy()

if mask_np.ndim == 3:
    mask_np = mask_np.squeeze(0)

mask_np = mask_np[:, :, None]

# TEXT PROMPT

prompt = (
    "a creative, original, and visually distinctive fashion design. "
    "Explore a variety of colors, textures, shapes, and design elements "
    "while maintaining a cohesive, realistic, and wearable garment."
)

negative_prompt = ("dense fine speckling, tiny evenly distributed dots, stippled noise, artificial micro-dot patterns, "
                   "fine repetitive pixel-like markings covering the fabric")
# START EXPERIMENT

print("Number of variations:", NUM_VARIATIONS)

print("Prompt:", prompt)

print("Inference steps:", NUM_INFERENCE_STEPS)

print("Person Index:", PERSON_INDEX)

# GENERATE VARIATIONS

for mode_name, settings in GENERATION_MODES.items():

    mode_dir = os.path.join(OUTPUT_DIR, mode_name)
    os.makedirs(mode_dir, exist_ok=True)

    sketch_rate = settings["sketch_cond_rate"]
    start_rate = settings["start_cond_rate"]

    print("GENERATION MODE:", mode_name)
    print("Sketch conditioning:", sketch_rate)
    print("Start conditioning:", start_rate)
    print("========================================")

    for i in range(NUM_VARIATIONS):

        variation_number = i + 1

        print("----------------------------------------")
        print(f"VARIATION {variation_number}/{NUM_VARIATIONS}")

        # SET RANDOM SEED
        seed = 1000 + i
        print("Seed:", seed)

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        generator = torch.Generator(device="cpu").manual_seed(seed)

        # GENERATE
        print("Starting generation...")

        result = mgd_pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=image,
            mask_image=mask_image,
            pose_map=pose_map,
            sketch=sketch,
            height=512,
            width=384,
            num_inference_steps=NUM_INFERENCE_STEPS,
            guidance_scale=GUIDANCE_SCALE,
            sketch_cond_rate=sketch_rate,
            start_cond_rate=start_rate,
            output_type="pil",
        )

        print("Generation complete!")

        generated = result.images[0]

        # SAVE RAW OUTPUT
        raw_filename = f"var_{variation_number:02d}_raw.png"
        raw_path = os.path.join(mode_dir, raw_filename)
        generated.save(raw_path)

        # COMPOSITE ORIGINAL HEAD WITH GENERATED GARMENT
        gt_img = image[0] * 0.5 + 0.5

        seg_head = (
                (im_parse == 1) |
                (im_parse == 2) |
                (im_parse == 4) |
                (im_parse == 13)
        )

        true_head = gt_img * seg_head

        fake_img = tf.pil_to_tensor(generated).float() / 255.0
        generated_body = fake_img * (~seg_head)

        final_img = true_head + generated_body
        final_img = final_img.clamp(0, 1)

        tf.to_pil_image(final_img).save(
            os.path.join(mode_dir, f"var_{variation_number:02d}.png")
        )

# DONE

print("Results saved to:", OUTPUT_DIR)
print("Generated", NUM_VARIATIONS, "variations per mode.")
