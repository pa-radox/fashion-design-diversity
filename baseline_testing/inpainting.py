import os
import random
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch
from PIL import Image
from diffusers import StableDiffusionInpaintPipeline, DDIMScheduler
from transformers import CLIPTokenizer
from src.datasets.vitonhd import VitonHDDataset
import torchvision.transforms.functional as tf
import numpy as np
print("Project root:", PROJECT_ROOT)

# EXPERIMENT SETTINGS

NUM_VARIATIONS = 5
NUM_INFERENCE_STEPS = 40
GUIDANCE_SCALE = 7.5
PERSON_INDEXES = [174, 414, 482, 699, 967, 1351, 1425, 1713]

# PATHS
SD_PATH = r"C:\mgd_models\stable-diffusion-inpainting"

DATA_ROOT = (
    r"C:\Users\osun2\IdeaProjects"
    r"\multimodal-garment-designer-fork"
    r"\assets\data\vitonhd"
)

OUTPUT_DIR = "inpainting_results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# TEXT PROMPT
prompt = (
    "a garment featuring multiple complementary and contrasting colors distributed across its design "
    "with varied textile treatments and intentional surface designs, including printed motifs, "
    "geometric patterns, stripes, and decorative details"
)

# LOAD TOKENIZER

print("Loading tokenizer...")

tokenizer = CLIPTokenizer.from_pretrained(
    SD_PATH,
    subfolder="tokenizer",
    local_files_only=True
)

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
        "im_sketch"
    ),

    size=(512, 384),
)

print("Dataset loaded!")
print("Dataset size:", len(dataset))

# LOAD STABLE DIFFUSION INPAINTING

print("Loading Stable Diffusion Inpainting...")

pipe = StableDiffusionInpaintPipeline.from_pretrained(
    SD_PATH,
    torch_dtype=torch.float32,
    local_files_only=True
)

# Use DDIM, matching the scheduler used by MGD
pipe.scheduler = DDIMScheduler.from_pretrained(
    SD_PATH,
    subfolder="scheduler",
    local_files_only=True
)

pipe = pipe.to("cpu")
pipe.enable_attention_slicing()

print("Stable Diffusion Inpainting loaded!")

# EXPERIMENT INFORMATION
print("Number of variations per person:", NUM_VARIATIONS)
print("Number of people:", len(PERSON_INDEXES))
print("Prompt:", prompt)
print("Inference steps:", NUM_INFERENCE_STEPS)
print("Guidance scale:", GUIDANCE_SCALE)

# GENERATE VARIATIONS

for PERSON_INDEX in PERSON_INDEXES:
    print()
    print("PERSON INDEX:", PERSON_INDEX)

    # SELECT PERSON
    sample = dataset[PERSON_INDEX]

    print("Using person sample:", PERSON_INDEX)
    print("Image:", sample["im_name"])

    # PREPARE INPUTS
    person_tensor = sample["image"]

    sketch_tensor = sample["im_sketch"]

    # Convert person image from [-1, 1] to [0, 255]
    person_np = person_tensor.permute(1, 2, 0).cpu().numpy()

    person_np = (person_np + 1) / 2 * 255
    person_np = person_np.clip(0, 255).astype("uint8")

    person_image = Image.fromarray(person_np).convert("RGB")

    # PREPARE MASK
    mask_tensor = sample["inpaint_mask"]

    # Convert mask from [0, 1] to [0, 255]
    mask_np = mask_tensor.squeeze().cpu().numpy()

    mask_np = mask_np.clip(0, 1) * 255
    mask_np = mask_np.astype("uint8")

    mask_image = Image.fromarray(mask_np).convert("L")

    # Save sketch for documentation.
    # NOTE: Standard Inpainting does NOT receive this sketch.
    sketch_np = sketch_tensor.squeeze().cpu().numpy()

    sketch_np = sketch_np.clip(0, 1) * 255
    sketch_np = sketch_np.astype("uint8")

    sketch_image = Image.fromarray(sketch_np).convert("L")

    # SAVE EXPERIMENT INPUTS
    person_image.save(
        os.path.join(OUTPUT_DIR, f"original_person_{PERSON_INDEX}.png")
    )

    mask_image.save(
        os.path.join(OUTPUT_DIR, f"mask_{PERSON_INDEX}.png")
    )

    sketch_image.save(
        os.path.join(OUTPUT_DIR, f"garment_sketch_{PERSON_INDEX}.png")
    )

    # GENERATE VARIATIONS
    for i in range(NUM_VARIATIONS):

        variation_number = i + 1

        print("----------------------------------------")
        print(
            f"VARIATION {variation_number}/{NUM_VARIATIONS}"
        )
        # SET RANDOM SEED
        seed = random.randint(0, 2**32 - 1)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        generator = torch.Generator(device="cpu").manual_seed(seed)

        print("Starting generation...")

        result = pipe(
            prompt=prompt,
            image=person_image,
            mask_image=mask_image,
            height=512,
            width=384,
            num_inference_steps=NUM_INFERENCE_STEPS,
            guidance_scale=GUIDANCE_SCALE,
            generator=generator
        ).images[0]

        print("Generation complete!")

        # SAVE OUTPUT
        filename = f"var_{PERSON_INDEX}_{variation_number:02d}.png"

        output_path = os.path.join(
            OUTPUT_DIR,
            filename
        )

        result.save(output_path)

        # COMPOSITE ORIGINAL HEAD WITH GENERATED IMAGE
        gt_img = person_tensor * 0.5 + 0.5

        im_parse = sample["im_parse"]

        seg_head = (
                (im_parse == 1) |
                (im_parse == 2) |
                (im_parse == 4) |
                (im_parse == 13)
        )

        true_head = gt_img * seg_head

        fake_img = tf.pil_to_tensor(result).float() / 255.0
        generated_body = fake_img * (~seg_head)

        final_img = true_head + generated_body
        final_img = final_img.clamp(0, 1)

        final_filename = f"var_{PERSON_INDEX}_{variation_number:02d}_final.png"

        final_path = os.path.join(
            OUTPUT_DIR,
            final_filename
        )

        tf.to_pil_image(final_img).save(final_path)

        print("Saved final composite:", final_path)

# DONE
print()
print("Results saved to:", OUTPUT_DIR)
print("Generated", NUM_VARIATIONS * len(PERSON_INDEXES), "variations.")