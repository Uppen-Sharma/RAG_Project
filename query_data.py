import argparse
import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from get_embedding_function import get_embedding_function

load_dotenv()

CHROMA_PATH = "chroma"

PROMPT_TEMPLATE = """
You are a helpful assistant. Use only the following pieces of context to answer the question at the end.
If the answer is not present in the context, your response must be exactly: "I don't know the answer based on the provided context."
Do NOT add any apologies or extra text.

Context:
{context}

---

Question: {question}
"""

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query_text", type=str, help="The query text.")
    args = parser.parse_args()
    query_text = args.query_text
    query_rag(query_text)

def query_rag(query_text: str):
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=get_embedding_function())

    results = db.similarity_search_with_score(query_text, k=10)

    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE).format(context=context_text, question=query_text)

    model = ChatOllama(
        model=os.getenv("LOCAL_MODEL"),
        base_url=os.getenv("OLLAMA_BASE_URL"),
        temperature=0
    )
    
    response = model.invoke(prompt)
    response_content = response.content

    sources = [doc.metadata.get("id", None) for doc, _score in results]
    print("\n" + "="*50)
    print(f"QUERY:    {query_text}")
    print("-" * 50)
    print(f"RESPONSE: {response_content}")
    print("-" * 50)
    print(f"SOURCES:  {sources}")
    print("="*50 + "\n")
    
    return response_content

if __name__ == "__main__":
    main()