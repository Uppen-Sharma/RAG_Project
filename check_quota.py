import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama

load_dotenv()

def check_local_llama():
    # Targets llama3.1:8b to match your local Docker setup
    print(f"💎 Checking Local Llama 3.1 (Docker)...")
    try:
        llm = ChatOllama(
            model=os.getenv("LOCAL_MODEL", "llama3.1:8b"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        )
        response = llm.invoke("Are you online? Answer with 'Yes'.")
        print(f"Success! responded: {response.content}")
        return True
    except Exception as e:
        # Guidance updated for the llama3.1:8b pull command
        print(f"Connection failed. Ensure you've run: 'ollama pull llama3.1:8b'")
        print(f"Error: {e}")
        return False

if __name__ == "__main__":
    check_local_llama()