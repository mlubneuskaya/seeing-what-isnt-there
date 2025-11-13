import json

from dotenv import load_dotenv
from google import genai
from PIL import Image
from io import BytesIO


OBJECTS_DATA_DIR = "data/images/consumer_goods/objects"
BACKGROUND_DATA_DIR = "data/images/consumer_goods/backgrounds"
IMAGES_OUTPUT_DIR = "data/images/consumer_goods/generated_images"
SETUP_FILENAME = "data/prompts/consumer_goods/full_setups.json"
MODEL_NAME = "gemini-2.5-flash-image"


def get_image_file_path(object_paths: list[str], background_path: str, output_directory: str=None) -> str:
    return f"{output_directory}/{'_'.join([obj.split(".")[0] for obj in [*object_paths, background_path]])}.png"


if __name__ == "__main__":
    load_dotenv()
    client = genai.Client()

    with open(SETUP_FILENAME, "r") as f:
        setups = json.load(f)
    for setup in setups:
        objects = [Image.open(f'{OBJECTS_DATA_DIR}/{object_path}') for object_path in setup["objects"]]
        background = Image.open(f'{BACKGROUND_DATA_DIR}/{setup["background"]}')
        request_contents = [
            *objects,
            background,
            setup["prompt"]
        ]
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=request_contents,
            )
        except Exception as e:
            print(f"error generating content: {e}")
            continue
        try:
            for part in response.candidates[0].content.parts:
                if part.text is not None:
                    print(part.text)
                elif part.inline_data is not None:
                    image = Image.open(BytesIO(part.inline_data.data))
                    image.save(get_image_file_path(object_paths=setup["objects"], background_path=setup["background"], output_directory=IMAGES_OUTPUT_DIR))
        except Exception as e:
            print(f'error saving content: {e}')
            continue
    print("done generating content")
