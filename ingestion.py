from unstructured.documents.elements import (
    Image,
    FigureCaption,
    Table,
    CompositeElement,
)
from dotenv import load_dotenv
import os, base64
from openai import OpenAI
from unstructured.partition.pdf import partition_pdf
from unstructured.documents.elements import Element,Text,Image,FigureCaption,Table,CompositeElement
from opensearchpy.helpers import bulk
from embedding_helper import get_Opensearch_Client
import requests
from opensearchpy import OpenSearch
load_dotenv()


def create_index_if_not_exists(client,index_name):
    if client.indices.exists(index=index_name):
        print(f"Index '{index_name}' already exists.")
        client.indices.delete(index=index_name)

    # Define the index settings and mappings
    mappings = {
        "mappings" : {
            "properties" : {
                "content": {"type": "text"},
                "content_type": {"type": "keyword"},
                "file_name": {"type": "keyword"},
                "embedding": {"type": "knn_vector", "dimension": 768}
            }
        },
        "settings" : {
            "index": {
                "knn": True,
                "knn.space_type": "cosinesimil"
            }
        }
    }

    try:
        client.indices.create(index=index_name, body=mappings)
        print(f"Index '{index_name}' created successfully.")
    except Exception as e:
        print(f"Error creating index '{index_name}': {e}")
        raise e
    
def prepare_Chunks_with_corresponding_Embeddings(chunks):
    from embedding_helper import get_embeddings

    Prepared_Chunks_forIngestion = []
    #embeddings= get_embeddings([chunk["content"] for chunk in chunks])

    for index,chunk in enumerate(chunks):
        if not chunk.get("content"):
            print(f" Chunk at index {index} has empty content. Skipping embedding generation.")
            continue

        embedding =get_embeddings(chunk["content"])

        # ingestion_doc = {
        #         "content": chunk["content"],
        #         "content_type": chunk.get("content_type", "text"),
        #         "embedding": embedding,
        #         "metadata": {
        #             "filename": chunk.get("filename", ""),
        #             "caption": chunk.get("caption", ""),
        #             "image_text": chunk.get("image_text", ""),
        #         },
        #  }

        chunk_with_embeddings = {
            "content": chunk.get("content", ""),
            "content_type": chunk.get("content_type", ""),
            "file_name": chunk.get("file_name", None),
            "embedding": embedding,
        }
        if (index + 1) % 10 == 0:
                print(f"Prepared {index+1}/{len(chunks)} chunks")

        Prepared_Chunks_forIngestion.append(chunk_with_embeddings)
        
    
    print(f"Successfully prepared {len(Prepared_Chunks_forIngestion)} chunks for ingestion")

    return Prepared_Chunks_forIngestion

def ingest_Chunks_to_OpenSearch(client, index_name,Prepared_Chunks_forIngestion ):
    """
    Ingest prepared chunks into OpenSearch.

    Args:
        client: OpenSearch client instance
        index_name: Name of the index
        chunks: Prepared chunks with embeddings and token counts

    Returns:
        Number of successfully ingested documents
    """
    # Track successful and failed operations
    successful = 0
    failed = 0

    # Use bulk API for better performance
    from opensearchpy.helpers import bulk

    # Prepare bulk operations
    operations = []
    for i, chunk in enumerate(Prepared_Chunks_forIngestion):
        operations.append({"_index": index_name, "_source": chunk})

        # Process in batches of 100
        if (i + 1) % 100 == 0 or i == len(Prepared_Chunks_forIngestion) - 1:
            try:
                success, failed_items = bulk(client, operations, stats_only=True)
                successful += success
                failed += len(operations) - success
                operations = []  # Reset for next batch
                print(f"Ingested {successful} chunks so far ({failed} failed)")
            except Exception as e:
                print(f"Bulk ingestion error: {str(e)}")
                failed += len(operations)
                operations = []  # Reset after error

    # Final bulk operation if any remaining
    if operations:
        try:
            success, failed_items = bulk(client, operations, stats_only=True)
            successful += success
            failed += len(operations) - success
        except Exception as e:
            print(f"Bulk ingestion error: {str(e)}")
            failed += len(operations)

    print(f"Ingestion complete: {successful} successful, {failed} failed")
    return successful

def combine_All_Chunks_For_Ingestion(processed_Images,processed_Tables,semantic_Chunks):
    image_chunks = prepare_Chunks_with_corresponding_Embeddings(processed_Images)
    table_chunks = prepare_Chunks_with_corresponding_Embeddings(processed_Tables)
    semantic_chunks = prepare_Chunks_with_corresponding_Embeddings(semantic_Chunks)
    return image_chunks + table_chunks + semantic_chunks

def ingest_all_content_into_OpenSearch(index_name,processed_Images,processed_Tables,semantic_Chunks):
    from embedding_helper import get_Opensearch_Client
    
    client = get_Opensearch_Client("localhost", 9200)

    create_index_if_not_exists(client,index_name)

    Prepared_Chunks_forIngestion = combine_All_Chunks_For_Ingestion(processed_Images,processed_Tables,semantic_Chunks)
    print(f"Total chunks for ingestion: {len(Prepared_Chunks_forIngestion)}")

    
    ingest_Chunks_to_OpenSearch(client,index_name,Prepared_Chunks_forIngestion)

if __name__ == "__main__":
    from unstructured.partition.pdf import partition_pdf
    from unstructured.documents.elements import Element,Text,Image,FigureCaption,Table,CompositeElement
    from chunking import process_AllImages_WithCaptioning,process_AllTables_WithDescription,prepare_Semantic_SearchChunks

    ##File name and path
    dir_name="Files"
    pdf_name ="ragsurveypaper.pdf"
    file_path = f"{dir_name}/{pdf_name}"

    # semantic_Chunk = partition_pdf(
    #     filename=file_path,
    #     strategy="hi_res",
    #     chunking_strategy="by_title",
    #     max_characters=2000,
    #     min_chars_to_combine=500,
    #     chars_before_new_chunk=1500,
    # )
    # semantic_Chunks = prepare_Semantic_SearchChunks(semantic_Chunk)

     ##caliing the partition_pdf function to parse the pdf file
    raw_chunks = partition_pdf(
        filename=file_path,
        ## we can choose fast/hires there's a tradeoff between speed and accuracy
        strategy="hi_res",
        ## if we want to infer table from pdf
        infer_table_structure=True,
        extract_image_block_types=["Image","Figure","Table"],
        extract_image_block_to_payload=True,
        ##if we want semantic then we use other strategy; None is very naive used for basic parsing;
        chunking_strategy=None,
    )
    print("Raw Chunks extracted from the PDF file:using UnStructured Library")
    processed_Images =process_AllImages_WithCaptioning(raw_chunks,modelOpenRouter=True)
    print("ALL images processed with Captioning")
    processed_Tables = process_AllTables_WithDescription(raw_chunks,modelOpenRouter=True)
    print("ALL tables description addition completed")

    # index_name="ragindex"

    # successful_Count = ingest_all_content_into_OpenSearch(index_name,processed_Images,processed_Tables,semantic_Chunks)
    # print(f"Successfully ingested {successful_Count} chunks into OpenSearch")
    
            
   