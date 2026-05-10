#!/usr/bin/env python3
"""
Example usage of the Multimodal RAG system
"""

from ingestion import ingest_all_content_into_OpenSearch
from chunking import process_AllImages_WithCaptioning, process_AllTables_WithDescription, prepare_Semantic_SearchChunks
from generation import generate_rag_response
from unstructured.partition.pdf import partition_pdf

def main():
    # Example PDF file path
    pdf_path = "Files/ragsurveypaper.pdf"

    # Step 1: Parse the PDF
    print("Parsing PDF document...")
    raw_chunks = partition_pdf(
        filename=pdf_path,
        strategy="hi_res",
        infer_table_structure=True,
        extract_image_block_types=["Image", "Figure", "Table"],
        extract_image_block_to_payload=True,
        chunking_strategy=None,
    )

    # Step 2: Process different content types
    print("Processing images...")
    processed_images = process_AllImages_WithCaptioning(raw_chunks, modelOpenRouter=True)

    print("Processing tables...")
    processed_tables = process_AllTables_WithDescription(raw_chunks, modelOpenRouter=True)

    print("Processing text chunks...")
    # For semantic chunks, you might need to re-parse with chunking_strategy
    semantic_chunks = prepare_Semantic_SearchChunks(raw_chunks)

    # Step 3: Ingest into OpenSearch
    index_name = "multimodal_rag_index"
    print(f"Ingesting content into OpenSearch index: {index_name}")
    # ingest_all_content_into_OpenSearch(index_name, processed_images, processed_tables, semantic_chunks)

    # Step 4: Query the system
    query = "What are the main components of a RAG system?"
    print(f"\nQuery: {query}")

    # Test different retrieval methods
    print("\n--- Hybrid Search Results ---")
    response = generate_rag_response(query, search_type="hybrid", top_k=3, model_type="ollama")
    print(response)

    print("\n--- Semantic Search Results ---")
    response = generate_rag_response(query, search_type="semantic", top_k=3, model_type="ollama")
    print(response)

    print("\n--- Keyword Search Results ---")
    response = generate_rag_response(query, search_type="keyword", top_k=3, model_type="ollama")
    print(response)

if __name__ == "__main__":
    main()