import os

from dotenv import load_dotenv
from huggingface_hub import login, HfApi
import datasets


load_dotenv()
login()#os.environ["HUGGINGFACE_TOKEN"])

api = HfApi()
api.upload_folder(
    folder_path="data/images/consumer_goods",
    path_in_repo="consumer_goods",
    repo_id="mlubniewska/seeing-what-isnt-there",
    repo_type="dataset",
    allow_patterns=["*.jpg", ".jpeg", ".png", ".json"],
)

print("done")
