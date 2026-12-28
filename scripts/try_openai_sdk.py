from openai import OpenAI

# Same SDK you'd use for OpenAI; only base_url and api_key change.
client = OpenAI(
    base_url="http://localhost:11434/v1", api_key="ollama"
)  # key is ignored locally

resp = client.chat.completions.create(
    model="qwen2.5:7b",
    messages=[{"role": "user", "content": "What does EBITDA stand for?"}],
    temperature=0,
)
print(resp.choices[0].message.content)
print(resp.usage)
