from openai import OpenAI
from app.config import settings

print("Groq API key loaded:", bool(settings.groq_api_key))
print("Model:", settings.groq_model)

client = OpenAI(
    api_key=settings.groq_api_key,
    base_url="https://api.groq.com/openai/v1"
)

response = client.chat.completions.create(
    model=settings.groq_model,
    messages=[
        {
            "role": "user",
            "content": "Explain RAG in two sentences."
        }
    ]
)

print(response.choices[0].message.content)