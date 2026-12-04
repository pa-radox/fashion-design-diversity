import os
import random

# SETTINGS

NUM_VARIATIONS = 3
NUM_INFERENCE_STEPS = 40
GUIDANCE_SCALE = 7.5

PERSON_INDEXES = [174, 414, 482, 967, 1351]

OUTPUT_DIR = "mgd_original_baseline"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ORIGINAL MGD REFERENCE CONFIGURATION

GENERATION_MODES = {
    "original_mgd": {
        "sketch_cond_rate": 0.2,
        "start_cond_rate": 0.0,
    }
}

# RANDOM SEEDS, GENERATED ONCE AND REUSED ACROSS MODES

SEEDS = {
    (person_index, var_num): random.randint(0, 2**32 - 1)
    for person_index in PERSON_INDEXES
    for var_num in range(1, NUM_VARIATIONS + 1)
}


# GENERATION FUNCTION

def run_var(mode_name, settings, person_index, var_num):

    sample = dataset[person_index]

    print("Using person sample:", person_index)
    print("Variation:", var_num)

    # INPUTS

    image = sample["image"].unsqueeze(0)
    pose_map = sample["pose_map"].unsqueeze(0)
    mask_image = sample["inpaint_mask"].unsqueeze(0)
    sketch = sample["im_sketch"].unsqueeze(0)

    # SEED

    seed = SEEDS[(person_index, var_num)]
    generator = torch.Generator(device="cpu").manual_seed(seed)

    print("Seed:", seed)

    # GENERATE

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
        sketch_cond_rate=settings["sketch_cond_rate"],
        start_cond_rate=settings["start_cond_rate"],
        generator=generator,
        output_type="pil",
    )

    # SAVE OUTPUT

    filename = f"var_{person_index}_{var_num:02d}.png"
    output_path = os.path.join(OUTPUT_DIR, filename)

    result.images[0].save(output_path)

    print("Saved:", output_path)


# RUN ALL GENERATIONS

for mode_name, settings in GENERATION_MODES.items():
    print("\nMODE:", mode_name)
    for person_index in PERSON_INDEXES:

        for var_num in range(1, NUM_VARIATIONS + 1):

            print(f"Person: {person_index}")
            print(f"Variation: {var_num}/{NUM_VARIATIONS}")

            run_var(
                mode_name,
                settings,
                person_index,
                var_num
            )

print("\nGeneration complete!")