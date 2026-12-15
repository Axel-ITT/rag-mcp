from rag.retrieval.retrieval import retrieve_documents

from mcp.server import MCPServer

from rag.retrieval.chat import ask_question

mcp = MCPServer("RAG Workshop Server")

@mcp.tool()
def ask_rag(question: str) -> dict:
    """
    Answer a question using documents indexed in the RAG system.

    Args:
        question: The question to answer.
    """
    return ask_question(question)

@mcp.tool()
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


@mcp.resource("greeting://{name}")
def greeting(name: str) -> str:
    """Greet someone by name."""
    return f"Hello, {name}!"

if __name__ == "__main__":
    mcp.run()