"""Show the chunks the agent retrieves for a question, to debug retrieval vs answering."""

import sys

from agent_evals.llm import embed
from examples.finance_agent.agent import collection

question = sys.argv[1]
k = int(sys.argv[2]) if len(sys.argv) > 2 else 5
hits = collection().query(
    query_embeddings=embed([f"search_query: {question}"]), n_results=k
)
for chunk_id, text in zip(hits["ids"][0], hits["documents"][0], strict=True):
    print("=" * 80)
    print(chunk_id)
    print(text[:700])
