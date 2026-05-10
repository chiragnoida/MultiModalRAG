# Multimodal RAG System

A comprehensive Retrieval-Augmented Generation (RAG) system designed to handle multimodal documents (PDFs containing text, images, and tables). This system leverages advanced chunking strategies, multiple retrieval techniques, and powerful language models to provide accurate and context-rich responses.

## Features

- **Multimodal Document Processing**: Extracts and processes text, images, and tables from PDF documents
- **Advanced Chunking Strategies**:
  - Image captioning and description generation
  - Table structure analysis and summarization
  - Semantic text chunking with title-based segmentation
- **Multiple Retrieval Techniques**:
  - Keyword-based search
  - Semantic vector search using embeddings
  - Hybrid search combining both approaches
- **Flexible Generation**: Support for multiple LLM providers (Ollama, OpenRouter)
- **Scalable Storage**: OpenSearch integration with KNN vector support
- **Docker-based Deployment**: Easy setup with containerized services

## Architecture

```mermaid
graph TD
    A[PDF Document] --> B[Unstructured Parser]
    B --> C{Content Type}
    C -->|Images| D[Image Processing]
    C -->|Tables| E[Table Processing]
    C -->|Text| F[Semantic Chunking]

    D --> G[Captioning with LLM]
    E --> H[Description Generation]
    F --> I[Title-based Segmentation]

    G --> J[Embedding Generation]
    H --> J
    I --> J

    J --> K[OpenSearch Index]
    K --> L{Retrieval Type}
    L -->|Keyword| M[Text Matching]
    L -->|Semantic| N[Vector Similarity]
    L -->|Hybrid| O[Combined Scoring]

    M --> P[Context Assembly]
    N --> P
    O --> P

    P --> Q[LLM Generation]
    Q --> R[Final Response]
```

## Installation

### Prerequisites

- Docker and Docker Compose
- Python 3.8+
- Ollama (for local embeddings and generation)

### Setup Steps

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd MultiModalRAG
   ```

2. **Install Python dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Start OpenSearch services**
   ```bash
   docker-compose up -d
   ```

4. **Install Ollama and required models**
   ```bash
   # Install Ollama
   curl -fsSL https://ollama.ai/install.sh | sh

   # Pull required models
   ollama pull nomic-embed-text:latest
   ollama pull deepseek-r1:1.5b
   ```

5. **Set up environment variables**
   Create a `.env` file with:
   ```
   OPENROUTER_API_KEY=your_openrouter_api_key_here
   ```

### Quick Start Example

See `example.py` for a complete end-to-end demonstration of the system.

### Basic Workflow

1. **Document Ingestion**
   ```python
   from ingestion import ingest_all_content_into_OpenSearch
   from chunking import process_AllImages_WithCaptioning, process_AllTables_WithDescription
   from parsing import partition_pdf

   # Parse PDF
   raw_chunks = partition_pdf("Files/your_document.pdf", strategy="hi_res")

   # Process different content types
   processed_images = process_AllImages_WithCaptioning(raw_chunks)
   processed_tables = process_AllTables_WithDescription(raw_chunks)

   # Ingest into OpenSearch
   ingest_all_content_into_OpenSearch("your_index", processed_images, processed_tables, [])
   ```

2. **Query Processing**
   ```python
   from generation import generate_rag_response

   # Generate response with hybrid search
   response = generate_rag_response(
       query="What are the key findings?",
       search_type="hybrid",
       top_k=5,
       model_type="ollama"
   )
   print(response)
   ```

### Chunking Strategies

#### 1. Image Processing
- **Method**: Uses multimodal LLMs (Mistral via OpenRouter) to generate detailed descriptions
- **Input**: Raw image data with optional captions
- **Output**: Rich textual descriptions capturing visual content
- **Fallback**: OCR text extraction if LLM processing fails

#### 2. Table Processing
- **Method**: HTML table structure analysis with LLM summarization
- **Input**: Table HTML representation and raw text
- **Output**: Comprehensive summaries including trends and key insights
- **Fallback**: Raw table text if LLM processing fails

#### 3. Text Chunking
- **Method**: Title-based semantic chunking using Unstructured library
- **Parameters**:
  - `max_characters`: 2000
  - `min_chars_to_combine`: 500
  - `chars_before_new_chunk`: 1500
- **Strategy**: Groups content by document structure and semantic boundaries

### Retrieval Techniques

#### 1. Keyword Search
- **Implementation**: Elasticsearch-style text matching
- **Use Case**: Exact term matching, structured queries
- **Pros**: Fast, interpretable results
- **Cons**: Limited semantic understanding

#### 2. Semantic Search
- **Implementation**: KNN vector similarity in OpenSearch
- **Embedding Model**: nomic-embed-text (768 dimensions)
- **Distance Metric**: Cosine similarity
- **Use Case**: Conceptual similarity, paraphrased queries

#### 3. Hybrid Search
- **Implementation**: Combines vector and text-based scoring
- **Fallback**: Keyword search if vector search fails
- **Use Case**: Balanced approach for diverse query types

### Generation Options

#### Ollama (Local)
- **Models**: DeepSeek R1 1.5B
- **Advantages**: Privacy, no API costs, offline capability
- **Streaming**: Supported for real-time responses

#### OpenRouter (Cloud)
- **Models**: Various free-tier models via router
- **Advantages**: Access to latest models, higher quality
- **Streaming**: Supported with token-by-token output

## Configuration

### OpenSearch Settings
- **Index Mapping**: KNN vector field with 768 dimensions
- **Similarity**: Cosine similarity
- **Bulk Operations**: Batch size of 100 for efficient ingestion

### Environment Variables
- `OPENROUTER_API_KEY`: Required for multimodal processing
- `OLLAMA_HOST`: Default localhost:11434

## API Reference

### Core Functions

#### Chunking
- `process_AllImages_WithCaptioning(chunks, modelOpenRouter=True)`
- `process_AllTables_WithDescription(chunks, modelOpenRouter=True)`
- `prepare_Semantic_SearchChunks(chunks)`

#### Retrieval
- `keyword_search(query, top_k=20)`
- `semantic_search(query, top_k=20)`
- `hybrid_search(query, top_k=20)`

#### Generation
- `generate_rag_response(query, search_type="hybrid", top_k=5, model_type="ollama", stream=False)`

## Testing

Run the test suite:
```bash
python test_model.py
python test.py
```

## Dependencies

- **unstructured**: PDF parsing and chunking
- **opensearch-py**: Vector database operations
- **openai**: OpenRouter API integration
- **ollama**: Local LLM serving
- **langchain**: Prompt templating
- **python-dotenv**: Environment management
- **requests**: HTTP operations

## Docker Services

- **OpenSearch**: 9200 (API), 9600 (performance)
- **OpenSearch Dashboards**: 5601
- **Ollama**: 11434 (default)

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## License

[Add your license information here]

## Acknowledgments

- Unstructured.io for document parsing
- OpenSearch for vector search capabilities
- Ollama for local LLM hosting
- OpenRouter for multimodal model access</content>
<parameter name="filePath">README.md