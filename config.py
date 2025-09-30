# config.py
import os
from dotenv import load_dotenv

# Load .env file
load_dotenv()

# Fetch Google API Key
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("Google API key not found. Please set it in .env file.")
