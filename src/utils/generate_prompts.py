import mimetypes
import json
import time
import os

from google import genai
from google.genai.errors import APIError
from google.genai.types import InlinedRequest


def get_mime_type(file_path: str) -> str:
    mime, _ = mimetypes.guess_type(file_path)
    return mime if mime else 'image/jpeg'


def upload_file_and_cache(local_path: str, client: genai.Client, cache: dict) -> str:
    absolute_path = os.path.abspath(local_path)

    if absolute_path in cache:
        return cache[absolute_path]

    if not os.path.exists(absolute_path):
        raise FileNotFoundError(f"Local file not found: {absolute_path}")

    print(f"Uploading: {local_path}...")

    try:
        uploaded_file = client.files.upload(file=absolute_path)
        cache[absolute_path] = uploaded_file.uri
        return uploaded_file.uri
    except APIError as e:
        print(f"Error uploading file {absolute_path}: {e}")
        raise


def cleanup_storage(client: genai.Client, files_to_delete=None):
    if files_to_delete is None:
        files_to_delete = client.files.list()

    print("\nStarting cleanup of uploaded files from the File API...")
    for f in files_to_delete:
        try:
            client.files.delete(name=f.name)
        except Exception as e:
            print(f"Error deleting file {f.name}: {e}")

    print(f"Deleted files from the File API storage.")


def monitor_and_retrieve_batch_results(job_name: str, client: genai.Client, output_result_dir: str,
                                       output_result_file: str = None):
    print(f"\nMonitoring job: {job_name}. This may take a few minutes...")

    while True:
        try:
            batch_job = client.batches.get(name=job_name)
            print(f"Current State: {batch_job.state}...")

            if batch_job.state.name == 'JOB_STATE_SUCCEEDED':

                if batch_job.dest and batch_job.dest.file_name:  # TODO responses in file
                    file_name = batch_job.dest.file_name
                    print(f"Results are in file: {file_name}")

                    print(f"Saved results to file: {output_result_dir}/{file_name}")
                    client.files.download(file=output_result_dir + "/" + file_name)

                elif batch_job.dest and batch_job.dest.inlined_responses:
                    if not output_result_file:
                        output_result_file = 'generated_images.json'
                    print("Results are inline:")
                    responses = []
                    for i, inline_response in enumerate(batch_job.dest.inlined_responses):
                        if inline_response.response:
                            try:
                                responses.append(inline_response.response.text)
                            except AttributeError:
                                print(inline_response.response)
                        elif inline_response.error:
                            print(f"Error: {inline_response.error}")
                    with open(output_result_dir + "/" + output_result_file, "w") as f:
                        json.dump(responses, f)
                    print(f"Saved results to file: {output_result_dir + "/" + output_result_file}")
                    return responses
                else:
                    print("No results found (neither file nor inline).")

            else:

                print(f"Job did not succeed. Final state: {batch_job.state.name}")

                if batch_job.error:
                    print(f"Error: {batch_job.error}")

            time.sleep(30)

        except Exception as e:
            print(f"Error during job monitoring/retrieval: {e}. Stopping.")
            break


def prepare_inline_request(client: genai.Client, setups: list[dict], objects_dir: str, background_dir: str, prompt_template: str):
    inline_requests = []
    for i, setup in enumerate(setups):
        object_paths = setup.get("objects", [])
        background_path = setup.get("background")

        if len(object_paths) != 2 or not background_path:
            continue

        object_local_paths = [os.path.join(objects_dir, path) for path in object_paths]
        background_local_path = os.path.join(background_dir, background_path)
        all_local_paths = object_local_paths + [background_local_path]
        cache = {}
        try:
            all_uris = [upload_file_and_cache(p, client, cache) for p in all_local_paths]

            parts = []
            for local_path, uri in zip(all_local_paths, all_uris):
                parts.append({
                    'file_data': {
                        'mime_type': get_mime_type(local_path),
                        'file_uri': uri
                    }
                })

            parts.append({'text': prompt_template})
            request = {
                'contents': [{'parts': parts, 'role': 'user'}]
            }
            inline_requests.append(request)

        except Exception as e:
            print(f"An error occurred during file processing for setup {i + 1}: {e}. Skipping.")
            continue
    return inline_requests


def create_batch_prompt_job(client: genai.Client, requests: list[InlinedRequest], job_name: str, model_name: str, output_result_dir: str, output_result_file: str = None):

    try:
        inline_batch_job = client.batches.create(
            model=f"models/{model_name}",
            src=requests,
            config={
                'display_name': job_name,
            },
        )
        print(f"\nCreated batch job: {inline_batch_job.name}")

        monitor_and_retrieve_batch_results(inline_batch_job.name, client, output_result_dir=output_result_dir, output_result_file=output_result_file)

    except Exception as e:
        print(f"\nError submitting batch job: {e}")
    return
