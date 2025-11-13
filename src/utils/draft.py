import json


huggingface_metadata_path = 'data/prompts/consumer_goods/metadata.json'
input_path = 'data/prompts/consumer_goods/full_setups.json'
path = 'data/prompts/consumer_goods/metadata.json'
annotation = {
    "objects": "",
    "contextual": "",
    "physical": "",
}

setups = json.load(open(path, "r"))

metadata = []
for setup in setups:
    objects = [f'consumer_goods/objects/{obj}' for obj in setup["objects"]]
    background = f'consumer_goods/backgrounds/{setup["background"]}'
    generated = f'consumer_goods/generated_images/{setup["generated_image"]}'
    metadata.append(
        {
            "objects": objects,
            "background": background,
            "generated_image": generated,
            "prompt": setup["prompt"],
            "hallucination": setup["hallucination"],
        }
    )
    # metadata.append({
    #     'generated_image': f"{'_'.join([obj.split(".")[0] for obj in [*setup['objects'], setup['background']]])}.png",
    #     **setup,
    #     "hallucination": annotation
    # })

json.dump(metadata, open(huggingface_metadata_path, "w"), indent=4)
