from src.retriever import SimpleRetriever

NO_ANSWER = "I could not find this information in the documents."


def answer_question(retriever, question: str) -> str:
    """Retrieve relevant chunks, then generate an answer grounded in them."""
    results = retriever.search(question, top_k=2)
    if not results:
        return NO_ANSWER

    context = "\n".join(f"- {r['text']}" for r in results)
    prompt = f"""Answer the question using ONLY the context below.
If the context does not contain the answer, reply exactly: {NO_ANSWER}

Context:
{context}

Question: {question}

Answer:"""
    response = retriever.client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    return response.text


if __name__ == "__main__":
    retriever = SimpleRetriever()
    retriever.load_documents("documents")
    retriever.build_vectors()

    for question in ["How many days of annual leave do I have?", "What is the capital of Japan?"]:
        print(f"\nQ: {question}")
        print(f"A: {answer_question(retriever, question)}")