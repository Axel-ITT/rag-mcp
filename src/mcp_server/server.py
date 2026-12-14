from rag.retrieval.retrieval import retrieve_documents

from mcp.server.fastmcp import FastMCP

# Create MCP server instance
mcp = FastMCP("rag-knowledge-base")

@mcp.tool()
def search_knowledge_base(question: str) -> str:
    """
    Search the internal knowledge base.
    """

    documents = retrieve_documents(
        question=question,
        top_k=5,
    )

    return generate_answer(
        question=question,
        documents=documents,
    )

if __name__ == "__main__":
    mcp.run()