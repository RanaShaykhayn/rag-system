from fastapi import FastAPI , HTTPException
from pydantic import BaseModel , StringConstraints
from src.retriever import SimpleRetriever
from typing import Annotated
from src.rag import answer_question

app=FastAPI(title="RAG API")

retriever=SimpleRetriever()
retriever.load_documents("documents")
retriever.build_vectors()

class Query(BaseModel):
     question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


@app.post("/ask")
def ask(query:Query):
    try:
        answer = answer_question(retriever, query.question)
    except Exception:
        raise HTTPException(status_code=502, detail="The language model service failed.")
    return {"answer": answer}