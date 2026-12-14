
from rag.retrieval.retrieval import retrieve_documents
from rag.retrieval.generation import generate_answer


def ask_question(question: str) -> dict:
    """
    Execute the complete RAG pipeline.
    """

    if not question.strip():
        raise ValueError("Question must not be empty.")

    # 1. Retrieve relevant chunks
    documents = retrieve_documents(
        question=question,
        top_k=5,
    )

    # 2. Generate answer
    answer = generate_answer(
        question=question,
        documents=documents,
    )

    # 3. Return answer and source information
    return {
        "question": question,
        "answer": answer,
        "sources": [
            {
                "source": doc["source"],
                "page": doc["page"],
                "score": round(doc["score"], 4),
            }
            for doc in documents
        ],
    }


if __name__ == "__main__":

    print("RAG Assistant started.")
    print("Type 'exit' to quit.\n")

    while True:

        question = input("You: ")

        if question.lower() in ["exit", "quit"]:
            break

        result = ask_question(question)

        print("\nAssistant:")
        print(result["answer"])

        print("\nRetrieved sources:")

        for source in result["sources"]:
            print(
                f"- {source['source']} "
                f"(Page {source['page']}, "
                f"Score: {source['score']})"
            )

        print("\n" + "-" * 50 + "\n")
