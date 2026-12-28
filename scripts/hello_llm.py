from agent_evals.llm import chat, embed

r = chat([{"role": "user", "content": "Name the three financial statements."}])
print(r.text)
print(f"{r.tokens_in} in / {r.tokens_out} out / {r.latency_s}s")
print(len(embed(["hello world"])[0]), "dimensions")
