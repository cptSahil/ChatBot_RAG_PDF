from app.config import settings

print("API key loaded:", bool(settings.openai_api_key))
print("API key length:", len(settings.openai_api_key))
print("Model:", settings.openai_model)