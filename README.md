# Multimodal RAG Assistant for Document Intelligence

An end-to-end Retrieval-Augmented Generation (RAG) platform that extracts, indexes and answers questions over unstructured documents. Upload PDFs, scans, Word files or images, ask a question in plain language, and get an answer with its sources.

**Tech stack:** Python, LangChain, ChromaDB, Gemini API, Groq, OCR, Streamlit

## Features

- **Multimodal ingestion:** parses PDF and Word files, and uses Gemini for OCR on scanned pages and images. OCR runs only on the pages that need it.
- **Semantic search:** stores vector embeddings in ChromaDB and retrieves passages by meaning, not only by keyword.
- **Context-aware answers:** the prompt restricts the model to the retrieved passages, asks for file and page citations, and tells it to say when the answer is not in the documents.
- **Two LLM providers:** switch between a Groq-hosted model and Gemini in the sidebar.
- **Tunable retrieval:** chunk size, overlap and search settings can be changed without editing code.
- **Persistent index:** documents stay indexed between runs, and uploading a file again replaces its old version.

## How it works

```mermaid
flowchart LR
    A[PDF, Word, image] --> B{Has text?}
    B -- Yes --> C[Document parsing]
    B -- No --> D[Gemini OCR]
    C --> E[Chunking]
    D --> E
    E --> F[Embeddings]
    F --> G[(ChromaDB)]
    Q[Question] --> H[Semantic search]
    G --> H
    H --> I[Groq or Gemini]
    I --> J[Answer with sources]
```

1. **Extract:** PyMuPDF and python-docx read the text. Scanned PDF pages and images go to Gemini for OCR.
2. **Chunk:** LangChain's `RecursiveCharacterTextSplitter` creates overlapping chunks, each labelled with its filename.
3. **Index:** the `all-MiniLM-L6-v2` model creates embeddings locally, and ChromaDB stores them on disk.
4. **Retrieve:** maximal marginal relevance (MMR) search selects chunks that are relevant without being repetitive.
5. **Answer:** the selected LLM answers from the retrieved chunks.

## Project structure

```text
├── app.py                  # Streamlit interface
├── src/
│   ├── config.py           # Settings
│   ├── document_loader.py  # Parsing and OCR
│   ├── vector_store.py     # Chunking, embeddings and retrieval
│   └── rag_chain.py        # Prompt and LLM providers
├── .env.example            # Environment variable template
└── requirements.txt
```

## Getting started

You need Python 3.10 or later, a [Google Gemini API key](https://aistudio.google.com/apikey) and a [Groq API key](https://console.groq.com/keys).

1. Clone or download this repository and open a terminal in its folder.

2. Create a virtual environment and install the dependencies:

   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and add your API keys.

4. Start the app:

   ```bash
   streamlit run app.py
   ```

5. Upload files in the sidebar, select **Process documents**, and ask a question.

The embedding model is downloaded the first time the app runs.

## Configuration

Set these in `.env`:

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMINI_MODEL` | `gemini-flash-latest` | Model for OCR and Gemini answers |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Model for Groq answers |
| `CHUNK_SIZE` | `1000` | Maximum characters per chunk |
| `CHUNK_OVERLAP` | `200` | Characters shared between neighbouring chunks |
| `TOP_K` | `8` | Chunks sent to the LLM |
| `FETCH_K` | `30` | Candidate chunks considered by MMR |
| `MMR_LAMBDA` | `0.65` | Balance between relevance (1) and diversity (0) |

Changes to the chunking settings apply to files processed afterwards.

## Limitations

- Each question is answered independently, so follow-up questions need their full context.
- Text is extracted from Word files, but images embedded in them are not read.
- The index is shared by everyone using the same running app. There are no user accounts.
- Embeddings are created locally, but scanned pages, images and retrieved passages are sent to the Gemini or Groq API.

## License and credits

Released under the [MIT License](LICENSE). Based on [DocuMind](https://github.com/Rich-Rachel/DocuMind), restructured and simplified.
