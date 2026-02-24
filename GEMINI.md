# GEMINI Project Context: 医師国家試験 傾向分析RAGツール

This document provides context for the AI assistant to understand and interact with this project.

## Project Overview

This project is a Retrieval-Augmented Generation (RAG) tool designed to analyze past questions from the Japanese National Medical Practitioners Qualifying Examination (医師国家試験). It helps users understand trends and frequently tested concepts from a large database of over 4,700 past questions.

The core functionality is built in Python using the `google-generativeai` library for both embedding and generation tasks with Gemini models. The application has two interfaces:
1.  A web-based GUI (`rag_ui.html` served by `rag_server.py`) for an interactive, chat-like experience.
2.  A command-line interface (`gemini_rag_query.py`) for direct querying from the terminal.

The knowledge base is a pre-computed JSON file (`vector_store_gemini.json`) containing text and corresponding embeddings of past exam questions.

## Building and Running

### 1. Prerequisites
- Python 3.9+
- A Gemini API Key

### 2. Setup
1.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
2.  **Configure API Key:**
    - Create a `.env` file by copying `.env.example`.
    - Open the `.env` file and replace `your_api_key_here` with your actual Gemini API key.

### 3. Running the Application

There are two ways to use this tool:

**A) Web Interface (GUI)**
To start the web server, run:
```bash
python rag_server.py
```
Then, open a web browser and navigate to `http://localhost:8000`.

**B) Command-Line Interface (CLI)**
To run an analysis from the terminal, use the following command format:
```bash
python gemini_rag_query.py "Your query about the exam trends"
```
Example:
```bash
python gemini_rag_query.py "心不全の治療薬に関する出題傾向は？"
```

## Key Files

- **`rag_server.py`**: A simple Python HTTP server that handles API requests for the RAG process (`/api/query`) and serves the static web UI. It uses a streaming response to provide real-time feedback.
- **`gemini_rag_query.py`**: The CLI entry point. It takes a user query, performs the RAG process, and prints the generated analysis directly to the console.
- **`rag_ui.html`**: A single-page HTML file providing the web interface. It uses Tailwind CSS for styling and JavaScript's `fetch` API to communicate with the backend server.
- **`vector_store_gemini.json`**: The core database. This large JSON file contains the pre-embedded text of past exam questions.
- **`requirements.txt`**: Lists the necessary Python packages (`google-generativeai`, `python-dotenv`, `markdown`).
- **`.env.example`**: An example file showing the required environment variables for the API key.
- **`README.md`**: The main documentation file with setup and usage instructions.

## Development Conventions

- The backend logic is written in standard Python.
- The RAG process is implemented in both `rag_server.py` (for the web API) and `gemini_rag_query.py` (for the CLI). The core logic involves:
    1.  Embedding the user's query using the `models/text-embedding-004` model.
    2.  Performing a local cosine similarity search against the vectors in `vector_store_gemini.json`.
    3.  Passing the retrieved documents as context to a generative model (`gemini-3-flash-preview`) to synthesize an answer.
- The web frontend is a simple, dependency-free vanilla JavaScript application.
- All project dependencies and running instructions are clearly documented in `README.md` and this file.
