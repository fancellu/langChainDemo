"""Settings shared by all the examples.

Model names live here so that when a provider retires a model you only change one line.
Each one can also be overridden with an environment variable (or a line in a .env file).
"""
import os

from dotenv import load_dotenv

# Read API keys and overrides from a .env file, if there is one (see .env.example)
load_dotenv()

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
HF_MODEL = os.getenv("HF_MODEL", "Qwen/Qwen3-30B-A3B-Instruct-2507")
