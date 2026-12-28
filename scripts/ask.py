"""Ask one question against the filings: retrieve 5 chunks, answer with citations."""

import sys

import chromadb

from agent_evals.llm import chat, embed

SYSTEM = """You answer questions about company 10-K filings using ONLY the context.
Cite the chunk ids you used in square brackets, like [3M_2018_10K-p59-c1].
If the context does not contain the answer, reply exactly: not found in the filings."""


def main() -> None:
    question = sys.argv[1]
    col = chromadb.PersistentClient(path="data/index").get_collection("filings")
    hits = col.query(query_embeddings=embed([f"search_query: {question}"]), n_results=5)
    ids, docs = hits["ids"][0], hits["documents"][0]
    context = "\n\n".join(f"[{i}]\n{d}" for i, d in zip(ids, docs))

    r = chat(
        [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ]
    )
    print(r.text)
    print("---")
    print("retrieved:", ids)
    print(f"{r.tokens_in} tokens in / {r.tokens_out} out / {r.latency_s}s")


if __name__ == "__main__":
    main()
