"""One small door to any LLM that speaks the OpenAI format (Gemini, Groq, Ollama, ...)."""
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def ready():
    """True when the three settings are present."""
    return all(os.environ.get(k) for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"))


def chat(messages, **options):
    client = OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=os.environ["LLM_API_KEY"], timeout=300)
    r = client.chat.completions.create(model=os.environ["LLM_MODEL"], messages=messages, temperature=0, **options)
    return r.choices[0].message


def ask(prompt, system="You are a helpful assistant."):
    return chat([{"role": "system", "content": system}, {"role": "user", "content": prompt}]).content.strip()
