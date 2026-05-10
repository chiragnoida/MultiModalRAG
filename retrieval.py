from embedding_helper import get_embeddings, get_Opensearch_Client

def keyword_search(query,top_k=20):

    client = get_Opensearch_Client("localhost", 9200)

    index_name = "name_index_Search"

    try:
        search_query = {
            "size": top_k,
            "query": {
                "match": {
                    "content": query
                }
            },
            "_source": ["content", "content_type", "token_count"],
        }

        response = client.search(
            index=index_name,
            body=search_query
        )

        return response["hits"]["hits"]
    except Exception as e:
        print(f"Error during keyword search: {e}")
        return []


def semantic_search(query,top_k=20):


    client = get_Opensearch_Client("localhost", 9200)

    index_name = "name_index_Search"

    try:
        query_embedding = get_embeddings(query)

        search_query = {
            "size": top_k,
            "query": {
                "knn": {
                    "embedding": {
                        "vector": query_embedding,
                        "k": top_k
                    }
                }
            },
            "_source": ["content", "content_type", "token_count"],
        }

        response = client.search(
            index=index_name,
            body=search_query
        )

        return response["hits"]["hits"]
    
    except Exception as e:
        print(f"Error during semantic search: {e}")
        return []

def hybrid_search(query,top_k=20):

    client = get_Opensearch_Client("localhost", 9200)

    index_name = "name_index_Search"

    try:
        query_embedding = get_embeddings(query)

        search_query = {
            "size": top_k,
            "query": {
                "bool": {
                    "should": [
                        {
                            "knn": {
                                "embedding": {
                                    "vector": query_embedding,
                                    "k": top_k
                                }
                            }
                        },
                        {
                            "match": {
                                "content": query
                            }
                        }
                    ]
                }
            },
            "_source": ["content", "content_type", "token_count"],
        }

        response = client.search(
            index=index_name,
            body=search_query
        )
        return response["hits"]["hits"]
    except Exception as e:
        print(f"Error during hybrid search: {e}")
        try:
            return keyword_search(query, top_k)
        
        except Exception as keyword_e:
            print(f"Error during fallback keyword search: {keyword_e}")
            return []
        

if __name__ == "__main__":
    from pprint import pprint

    query = "fine-tuning"
    # results = keyword_search(query, top_k=10)
    # results = semantic_search(query, top_k=10)
    results = hybrid_search(query, top_k=10)
    pprint(results)
