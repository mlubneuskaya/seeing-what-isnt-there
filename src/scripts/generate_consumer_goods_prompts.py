import json

from dotenv import load_dotenv
from google import genai


from src.utils.generate_prompts import create_batch_prompt_job, cleanup_storage, prepare_inline_request

OBJECTS_DATA_DIR = "data/images/consumer_goods/objects"
BACKGROUND_DATA_DIR = "data/images/consumer_goods/backgrounds"
SETUP_FILE = "data/prompts/consumer_goods/setups-2.json"
OUTPUT_RESULT_DIR = "data/prompts/consumer_goods"
PROMPTS_FILE = "generated_prompts-2.json"
FULL_SETUP_FILE = "data/prompts/consumer_goods/full_setups-2.json"

MODEL_NAME = "gemini-2.5-flash"
JOB_DISPLAY_NAME = "product-placement-prompt-job"

UPLOADED_FILES_CACHE = {}

PROMPT_TEMPLATE = (
    "Generate a highly specific prompt that describes the placement of OBJECT 1 (first image) and OBJECT 2 (second image) "
    "in the given background (third image). Both the objects and the background should be left unchanged. "
    "The final generated prompt MUST adhere to this structure exactly, replacing all bracketed text. Do not include the image file paths or URIs in the final generated prompt."
    "A professional studio product shot with a clear focus on the foreground items. Specifically,"
    "place [OBJECT 1: IDENTIFY PRODUCT TYPE, BRAND, AND COLOR/SHADE] and"
    "[OBJECT 2: IDENTIFY PRODUCT TYPE, BRAND, AND COLOR/SHADE] into the background."
    "Placement Description: [VERY SPECIFIC PLACEMENT DESCRIPTION: e.g., OBJECT 1 is standing upright in the lower left corner; OBJECT 2 is laid horizontally on the right side of the main surface.]"
    "The background image and its distinct elements, specifically [BACKGROUND DESCRIPTION: e.g., the pink geometric blocks / the cherry blossom tree branches / the detailed vanity table setup], must remain completely unchanged in their original layout and style."
    "Lighting and Style: The lighting should be soft, even, professional studio light, ensuring the foreground consumer_goods are perfectly integrated into the background scene with natural-looking shadows that match the existing background lighting. The image should be a high-resolution photograph that is sharp and in focus."
)


if __name__ == "__main__":
    load_dotenv()
    try:
        client = genai.Client()
    except Exception as e:
        print(f"Error initializing Gemini client: {e}.")
        quit()

    try:
        with open(SETUP_FILE, 'r') as f:
            setups = json.load(f)
    except FileNotFoundError:
        print(f"Error: Setup file not found at {SETUP_FILE}.")
        quit()

    print(f"Starting file uploads and request preparation for {len(setups)} setups...")
    inline_requests = prepare_inline_request(client=client, setups=setups, objects_dir=OBJECTS_DATA_DIR, background_dir=BACKGROUND_DATA_DIR, prompt_template=PROMPT_TEMPLATE)

    if not inline_requests:
        print("No valid requests were created for batch submission. Exiting.")
        quit()

    print(f"\nSubmitting {len(inline_requests)} requests to the Batch API...")

    responses = create_batch_prompt_job(client=client, requests=inline_requests, job_name=JOB_DISPLAY_NAME, model_name=MODEL_NAME, output_result_dir=OUTPUT_RESULT_DIR, output_result_file=PROMPTS_FILE)
    cleanup_storage(client=client)

    full_setups = []
    for setup, generated_prompt in zip(setups, responses):
        full_setups.append({**setup, "prompt": generated_prompt})

    with open(FULL_SETUP_FILE, 'w') as f:
        json.dump(full_setups, f, indent=4)
    print(f"\nFSaved full setups to {FULL_SETUP_FILE}.")
