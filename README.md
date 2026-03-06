# Board Game Expert (RAG Project)

A Retrieval-Augmented Generation (RAG) system built to act as a "Board Game Expert". By utilizing local Large Language Models (LLMs) via Ollama and a vector database (ChromaDB), the application ingests board game rulebooks (PDFs) and answers questions related to those rules based strictly on the provided context.

## 🏗️ Architecture & Tech Stack

- **Language/Framework:** Python
- **UI Framework:** Streamlit
- **Vector Database:** ChromaDB
- **LLM Integration Layer:** LangChain
- **Local Inference:** Ollama
- **Data Processing:** PyMuPDF (via LangChain's `PyPDFDirectoryLoader`)

## 🛠️ Setup Instructions

1.  **Clone the repository:**

    ```bash
    git clone https://github.com/Uppen-Sharma/RAG_Project.git
    cd RAG_Project
    ```

2.  **Set up a virtual environment (Recommended):**

    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use: venv\Scripts\activate
    ```

3.  **Install dependencies:**

    ```bash
    pip install -r requirements.txt
    ```

4.  **Install Ollama:**
    Ensure you have [Ollama](https://ollama.com/) installed and running on your system.
    Pull the required models (as defined in your `.env` file, defaulting to these):

    ```bash
    ollama run llama3  # Or whichever local model you prefer
    ollama pull nomic-embed-text
    ```

5.  **Environment Variables:**
    Create a `.env` file in the root directory (similar to the provided example) to configure your models:
    ```env
    LOCAL_MODEL="llama3"
    EMBEDDING_MODEL="nomic-embed-text"
    OLLAMA_BASE_URL="http://localhost:11434"
    ```

## 🚀 Usage

1.  **Add Data:** Place your board game rulebook PDFs into the `data/` directory.
2.  **Populate the Database:**
    Run this script to ingest, chunk, embed, and store the PDFs into ChromaDB:
    ```bash
    python populate_database.py
    ```
    _(Use the `--reset` flag if you need to clear the existing database: `python populate_database.py --reset`)_
3.  **Run the Web App:**
    Start the Streamlit interface:
    ```bash
    streamlit run app.py
    ```
4.  **Ask Questions:** Open the provided Local URL in your browser and ask the expert!

## 📂 Project Structure

- `app.py`: The Streamlit web application.
- `populate_database.py`: Script for processing PDFs from `data/` and loading them into ChromaDB.
- `query_data.py`: Handles querying the ChromaDB and interacting with the local LLM to generate answers.
- `get_embedding_function.py`: Configuration for generating vector embeddings via Ollama.
- `data/`: Directory to place PDF rulebooks.
- `chroma/`: Directory where the vector database is stored locally.
- `.env`: Configuration file for model names and paths (Not pushed to version control).
- `requirements.txt`: Python package dependencies.
