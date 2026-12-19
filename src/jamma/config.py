import os
from dotenv import load_dotenv

load_dotenv()

# Docker Settings
LLAMACPP_IMAGE = os.getenv("LLAMACPP_IMAGE", "llama-cpp-cuda:latest")
LLAMA_CPP_MODEL_DIR = os.getenv("LLAMA_CPP_MODEL_DIR", "/models")
JAMMA_MODEL_DIR = os.getenv("JAMMA_MODEL_DIR", "/Users/juanrosales/models")

DEFAULT_VOLUMES = {JAMMA_MODEL_DIR: {"bind": LLAMA_CPP_MODEL_DIR, "mode": "ro"}}
