import requests
from opensearchpy import OpenSearch
def get_embeddings(prompt,model="nomic-embed-text:latest"):
    import requests
    url = "http://localhost:11434/api/embeddings"

    data={
        "model":model,
        "prompt":prompt
    }

    response = requests.post(url, json=data)
    response.raise_for_status() 
    return response.json().get("embedding", [])



def get_Opensearch_Client(host,port):
    from opensearchpy import OpenSearch

    client = OpenSearch(
        hosts=[{"host": host, "port": port}],
        http_compress=True,  # enables gzip compression for request bodies
        timeout = 30,  # timeout in seconds
        max_retries=3,  # number of retries on failure
        retry_on_timeout=True,  # retry on timeout errors
    )
    if client.ping():
        print("Connected to OpenSearch successfully!")
    return client

##testing code for embedding helper
if __name__ == "__main__":
    #client = get_Opensearch_Client("localhost", 9200)
    test_prompt = "What is the capital of France?"
    embedding = get_embeddings(test_prompt)
    print(f"Embedding for the prompt: {embedding}")
    print ("The embedding is a list of floats with length:", len(embedding))
