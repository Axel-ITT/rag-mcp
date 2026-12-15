from mcp.server import MCPServer
from rag.retrieval.chat import ask_question
from rag.indexing.indexing import main as indexing_main
import logging
import sys


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    stream=sys.stderr
)
logger = logging.getLogger(__name__)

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

@mcp.tool()
def index_documents() -> str:
    """Index documents for retrieval."""

    logger.info("Starting document indexing...")
    try:
        indexing_main()

        logger.info("Document indexing completed successfully.")

        return "Documents indexed successfully."

    except Exception:
        logger.exception("Document indexing failed.")
        raise

@mcp.resource("greeting://{name}")
def greeting(name: str) -> str:
    """Greet someone by name."""
    return f"Hello, {name}!"

if __name__ == "__main__":
    mcp.run()