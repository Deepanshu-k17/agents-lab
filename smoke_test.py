import os
from dotenv import load_dotenv
from google import genai
import ollama

load_dotenv()

PROMPT = "In one sentence, explain what tool calling allows an LLM agent to do."

# 1. Query Gemini
gemini_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
gemini_response = gemini_client.models.generate_content(
    model="gemini-3.8-flash",
    contents=PROMPT,
)
print("Gemini:", gemini_response.text.strip())

# 2. Query local Ollama model
ollama_response = ollama.chat(
    model="qwen3:4b",
    messages=[{"role": "user", "content": PROMPT}],
)
print("Ollama:", ollama_response.message.content.strip())