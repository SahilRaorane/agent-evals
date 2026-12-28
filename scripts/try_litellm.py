import litellm

resp = litellm.completion(
    model="ollama_chat/qwen2.5:7b",  # provider prefix / model tag
    api_base="http://localhost:11434",
    messages=[{"role": "user", "content": "What does EBITDA stand for?"}],
    temperature=0,
)
print(resp.choices[0].message.content)
print(resp.usage)
