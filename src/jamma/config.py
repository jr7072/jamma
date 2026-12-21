import os

from dotenv import load_dotenv

load_dotenv()

# -- State directory ---------------------------------------------------------
# Single directory holding everything jamma owns: registry.json and the
# models/ folder of gguf files. /root/.jamma is the default (the container
# location; docker-compose mounts ${JAMMA_HOME} from the host there). On a
# bare machine, set JAMMA_HOME in .env to a real path.
JAMMA_HOME = os.path.expanduser(os.getenv("JAMMA_HOME", "/root/.jamma"))
JAMMA_REGISTRY_PATH = os.path.join(JAMMA_HOME, "registry.json")
JAMMA_MODEL_DIR = os.path.join(JAMMA_HOME, "models")

# Docker Settings
LLAMACPP_IMAGE = os.getenv("LLAMACPP_IMAGE", "llama-cpp-cuda:latest")
# Model dir INSIDE the llama.cpp container: fixed, not configurable
LLAMA_CPP_MODEL_DIR = "/models"

# -- API endpoint ------------------------------------------------------------
# Single source of truth for the listen address: the server binds here and
# the CLI dials it. 11434 is Ollama's default port, so Ollama clients work
# against jamma with zero configuration.
JAMMA_API_HOST = os.getenv("JAMMA_API_HOST", "0.0.0.0")
JAMMA_API_PORT = int(os.getenv("JAMMA_API_PORT", "11434"))

# Hostname jamma uses to reach the llama.cpp container (container DNS name
# when running inside Docker on the shared network, localhost otherwise)
LLAMA_CPP_REACHABLE_HOST = os.getenv("LLAMA_CPP_REACHABLE_HOST", "localhost")

# Timeout (seconds) for generation requests forwarded to the llama.cpp server
GENERATE_TIMEOUT = float(os.getenv("GENERATE_TIMEOUT", "300"))

# Retry budget for the generate forward: failures where the server went away
# before the first response byte (connection errors, upstream 503 "server is
# shutting down") are retried with exponential backoff. Every other failure
# (4xx, 500, read timeout, ...) fails immediately.
GENERATE_RETRIES = int(os.getenv("GENERATE_RETRIES", "5"))
# Base delay (seconds) for the exponential backoff between retries:
# 0.5, 1, 2, 4, ...
GENERATE_RETRY_BASE_DELAY = float(os.getenv("GENERATE_RETRY_BASE_DELAY", "0.5"))

DEFAULT_VOLUMES = {JAMMA_MODEL_DIR: {"bind": LLAMA_CPP_MODEL_DIR, "mode": "ro"}}
