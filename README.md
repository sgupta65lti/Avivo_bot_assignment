# Retail RAG Document Assistant

This project is a Retrieval-Augmented Generation (RAG) system designed to answer questions based on retail and AI-related PDF documents using a Telegram bot interface.

## Source Documents
The system processes and retrieves information from the following HPE technical documents:
- HPE hybrid cloud solutions for retail-a00144872enw.pdf
- Drive retail profits and productivity with HPE Private Cloud AI-a00142465enw.pdf
- Creating new business advantage at the edge-a50011978enw.pdf

## Setup and Installation

To run this project locally, you need to install the following libraries:

```bash
pip install pypdf langchain-text-splitters sentence-transformers scipy openai python-telegram-bot
```

## Usage

1. **Set Environment Variables:**
   Set your API keys as environment variables:
   ```bash
   export TELEGRAM_BOT_TOKEN='your_telegram_bot_token_here'
   export OPENAI_API_KEY='your_openai_api_key_here'
   ```

2. **Run the Application:**
   ```bash
   python app.py
   ```

## Model Details

- **Embeddings:** `all-MiniLM-L6-v2` (Sentence-Transformers) for vector similarity search.
- **Text Generation:** `gpt-3.5-turbo` (OpenAI) for context-aware answering.

## System Architecture

```mermaid
graph TD
    %% Data Ingestion and Processing
    A[HPE Retail / AI / Edge PDF Files] --> B[Text Extraction with pypdf]
    B --> C[Recursive Character Chunking]

    %% Storage Layer
    C --> D[Embedding Generation<br/>'all-MiniLM-L6-v2']
    D --> E[(pdf_embeddings.db<br/>SQLite Storage)]

    %% Interaction Layer
    F[Telegram UI: /ask query] --> G[Query Embedding<br/>'all-MiniLM-L6-v2']

    %% Retrieval and Generation
    G --> H[Vector Search<br/>Cosine Similarity in SQLite]
    E -.-> H
    H --> I[Context Augmentation<br/>Retrieved Chunks + Query]
    I --> J[OpenAI GPT-3.5 API Call]

    %% Output
    J --> K[Concise Summary / Answer]
    K --> L[Telegram Bot Response]

    %% Styling
    style A fill:#f9f,stroke:#333,stroke-width:2px
    style E fill:#00d2ff,stroke:#333,stroke-width:2px
    style J fill:#00ff88,stroke:#333,stroke-width:2px
    style F fill:#f90,stroke:#333,stroke-width:2px
```
