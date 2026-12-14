import os

import ollama
from dotenv import load_dotenv

load_dotenv()

MODEL = os.getenv("OLLAMA_EMBED_MODEL")
if (MODEL==None):
    MODEL = "nomic-embed-text:v1.5"

# Embed a document
document = (
    "search_document: "
    "MCP allows AI applications to interact with external tools."
)

doc_response = ollama.embed(
    model=MODEL,
    input=document
)

doc_embedding = doc_response.embeddings[0]

# Embed a query
query = (
    "search_query: "
    "How can AI applications use external tools?"
)

query_response = ollama.embed(
    model=MODEL,
    input=query
)

query_embedding = query_response.embeddings[0]

print("Document embedding dimensions:", len(doc_embedding))
print("Query embedding dimensions:", len(query_embedding))

assert len(doc_embedding) == 768
assert len(query_embedding) == 768

print("Embedding test successful!")