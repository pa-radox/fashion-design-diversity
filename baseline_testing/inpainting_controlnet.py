import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import random
import torch
import numpy as np

from PIL import Image
# from diffusers import StableDiffusionControlNetInpaintPipeline, ControlNetModel, DDIMScheduler
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, DDIMScheduler
from src.datasets.vitonhd import VitonHDDataset


# EXPERIMENT SETTINGS

NUM_VARIATIONS = 1
NUM_INFERENCE_STEPS = 10
GUIDANCE_SCALE = 7.5

PERSON_INDEXES = [174, 414, 482, 699, 967, 1351, 1425, 1713]

SD_PATH = r"C:\mgd_models\stable-diffusion-inpainting"

CONTROLNET_ID = "lllyasviel/control_v11p_sd15_scribble"

DATA_ROOT = (
    r"C:\Users\osun2\IdeaProjects"
    r"\multimodal-garment-designer-fork"
    r"\assets\data\vitonhd"
)

OUTPUT_DIR = "controlnet_results"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# LOAD CONTROLNET

print("Loading ControlNet...")

controlnet = ControlNetModel.from_pretrained(
    CONTROLNET_ID,
    torch_dtype=torch.float32,
)

controlnet = controlnet.to("cpu")

print("ControlNet loaded!")


# LOAD STABLE DIFFUSION COMPONENTS

print("Loading Stable Diffusion...")

# pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
#     SD_PATH,
#     controlnet=controlnet,
#     torch_dtype=torch.float32,
#     local_files_only=True,
#     safety_checker=None,
#     requires_safety_checker=False,
# )
pipe = StableDiffusionControlNetPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    controlnet=controlnet,
    torch_dtype=torch.float32,
)

pipe.scheduler = DDIMScheduler.from_config(
    pipe.scheduler.config
)

pipe = pipe.to("cpu")
pipe.enable_attention_slicing()

print("Pipeline loaded!")


# LOAD VITON-HD

print("Loading VITON-HD dataset...")

dataset = VitonHDDataset(
    dataroot_path=DATA_ROOT,
    phase="test",
    tokenizer=pipe.tokenizer,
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

# TEXT PROMPT

prompt = (
    "a realistic photograph of a single fashionable women's upper-body garment, "
    "displayed on a plain neutral background, front view, "
    "professional fashion product photography"
)

negative_prompt = (
    "landscape, scenery, person, face, animal, abstract art, "
    "painting, illustration, distorted objects, blurry"
)


def tensor_to_pil(tensor):
    """Convert a normalized dataset tensor to a PIL image."""

    array = tensor.detach().cpu()

    if array.ndim == 3 and array.shape[0] in (1, 3):
        array = array.permute(1, 2, 0)

    array = array.numpy()

    # Convert [-1, 1] to [0, 255]
    if array.min() < 0:
        array = (array + 1) / 2

    array = np.clip(array * 255, 0, 255).astype(np.uint8)

    if array.ndim == 3 and array.shape[-1] == 1:
        array = array.squeeze(-1)

    return Image.fromarray(array)


def run_var(person_index, var_num):
    sample = dataset[person_index]

    print("\nUsing person sample:", person_index)
    print("Image:", sample["im_name"])

    # ORIGINAL IMAGE
    image = tensor_to_pil(sample["image"])

    # INPAINT MASK
    mask = tensor_to_pil(sample["inpaint_mask"])

    # SKETCH CONDITIONING IMAGE
    sketch = tensor_to_pil(sample["im_sketch"]).convert("RGB")
    sketch = Image.eval(sketch.convert("L"), lambda x: 255 - x).convert("RGB")

    # Ensure expected image dimensions
    image = image.convert("RGB").resize((384, 512))
    sketch = sketch.convert("RGB").resize((384, 512))
    mask = mask.convert("L").resize((384, 512))

    # SAVE INPUTS
    image.save(
        os.path.join(
            OUTPUT_DIR,
            f"original_person_{person_index}.png"
        )
    )

    sketch.save(
        os.path.join(
            OUTPUT_DIR,
            f"garment_sketch_{person_index}.png"
        )
    )

    mask.save(
        os.path.join(
            OUTPUT_DIR,
            f"mask_{person_index}.png"
        )
    )

    # RANDOM SEED
    seed = random.randint(0, 2**32 - 1)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    generator = torch.Generator(
        device="cpu"
    ).manual_seed(seed)

    print("Seed:", seed)
    print("Starting generation...")

    # GENERATE
    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,

        #image=image,
        # mask_image=mask,
        #control_image=sketch,

        image=sketch,

        height=512,
        width=384,

        num_inference_steps=NUM_INFERENCE_STEPS,
        guidance_scale=GUIDANCE_SCALE,

        controlnet_conditioning_scale=1.0,

        generator=generator,
    )

    generated = result.images[0]

    print("Generation complete!")

    # SAVE RAW OUTPUT
    raw_path = os.path.join(
        OUTPUT_DIR,
        f"var_{person_index}_{var_num}_raw.png"
    )

    generated.save(raw_path)

    # SAVE FINAL OUTPUT
    # Restore the original head using the parsing map.

    original = sample["image"].detach().cpu()
    original = original * 0.5 + 0.5

    im_parse = sample["im_parse"]

    seg_head = (
            (im_parse == 1) |
            (im_parse == 2) |
            (im_parse == 4) |
            (im_parse == 13)
    )

    if seg_head.ndim == 2:
        seg_head = seg_head.unsqueeze(0)

    generated_tensor = (
        torch.from_numpy(
            np.array(generated).astype(np.float32) / 255.0
        )
        .permute(2, 0, 1)
    )

    true_head = original * seg_head
    generated_body = generated_tensor * (~seg_head)

    final_img = (true_head + generated_body).clamp(0, 1)

    final_path = os.path.join(
        OUTPUT_DIR,
        f"var_{person_index}_{var_num}_final.png"
    )

    from torchvision.transforms.functional import to_pil_image

    to_pil_image(final_img).save(final_path)

    # SAVE SEED FOR REPRODUCIBILITY
    with open(
            os.path.join(
                OUTPUT_DIR,
                f"var_{person_index}_{var_num}_seed.txt"
            ),
            "w"
    ) as f:
        f.write(str(seed))


# START EXPERIMENT

print("Number of variations:", NUM_VARIATIONS)
print("Inference steps:", NUM_INFERENCE_STEPS)
print("Guidance scale:", GUIDANCE_SCALE)
print("Prompt:", prompt)

for index in PERSON_INDEXES:
    for i in range(NUM_VARIATIONS):
        run_var(index, i)

print("\nGeneration complete!")
print("Results saved to:", OUTPUT_DIR)

print(
    "Generated",
    len(PERSON_INDEXES) * NUM_VARIATIONS,
    "images."
)
