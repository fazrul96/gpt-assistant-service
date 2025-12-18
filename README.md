# Mini GPT Assistant (Offline + Vector Search)

This project is a **personal AI assistant** for your notes, code snippets, and daily tasks. Fully offline friendly with GPT4All and a vector store for fast retrieval.

## Features

- Load your `.txt` notes dynamically
- Embed documents into **vector store** (ChromaDB)
- Retrieve top relevant notes for your query
- Conversation memory to avoid repetitive answers
- Fully offline with GPT4All

## Requirements

- Python >= 3.10
- Packages:

```bash
pip install llama-index langchain openai chromadb gpt4all sentence-transformers
