import google.generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv("RAG/.env")
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    print("API Key not found in RAG/.env - checking manual input or environment variables...")
    # simplified for this context
    pass

genai.configure(api_key=api_key)

print("Listing available models...")
try:
    for m in genai.list_models():
        if 'generateContent' in m.supported_generation_methods:
            print(f"Model: {m.name}")
except Exception as e:
    print(f"Error listing models: {e}")
