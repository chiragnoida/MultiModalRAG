import os
import json
import requests
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from openai import OpenAI
from retrieval import keyword_search, semantic_search, hybrid_search

load_dotenv()  # Load environment variables from .env file

# Define RAG prompt template
RAG_PROMPT_TEMPLATE = """
You are an AI assistant helping answer questions about Retrieval-Augmented Generation (RAG).
Use the following retrieved documents to answer the user's question.
If the retrieved documents don't contain relevant information, say that you don't know.

RETRIEVED DOCUMENTS:
{context}

USER QUESTION:
{question}

YOUR ANSWER (be comprehensive, accurate, and helpful):
"""

prompt = PromptTemplate(
    input_variables=["context", "question"],
    template=RAG_PROMPT_TEMPLATE,
)

def generate_with_ollama(prompt_text, model_name="deepseek-r1:1.5b", stream=False):
    """Generate response using Ollama with Deepseek model"""
    try:
        url = "http://localhost:11434/api/generate"
        #used for else case when we want to generate response without streaming and directly get the final response after generation is complete
        data = {
            "model": model_name,
            "prompt": prompt_text,
            "stream": stream,
            "options": {"temperature": 0.7},
        }

        if stream:
            response = requests.post(url, json=data, stream=True)
            response.raise_for_status()

            for line in response.iter_lines():
                if line:
                    try:
                        chunk = json.loads(line.decode("utf-8"))
                        if "response" in chunk:
                            yield chunk["response"]
                    except json.JSONDecodeError:
                        continue
        else:
            response = requests.post(url, json=data)
            response.raise_for_status()
            return response.json().get("response", "No response generated")
    except Exception as e:
        error_msg = f"Error generating response with Ollama: {str(e)}"
        if stream:
            yield error_msg
        else:
            return error_msg

def generate_with_OpenRouter(prompt_text,stream=False):
    #user_message = prompt.format(context=context, question=prompt_text)
    
    client = OpenAI(
            api_key=os.environ["OPENROUTER_API_KEY"],
            base_url="https://openrouter.ai/api/v1",
        )

    # 3) Create completion (streaming or not)
    if stream:
        # Streaming response
        resp = client.chat.completions.create(
            model="openrouter/free",
            messages=[{"role": "user", "content": prompt_text}],
            temperature=0.2,
            stream=True,
        )

        # Yield/print tokens as they come
        full_text = []
        for chunk in resp:
            delta = chunk.choices[0].delta
            if delta and getattr(delta, "content", None):
                # piece = delta.content
                # full_text.append(piece)
                yield delta.content
        return #"".join(full_text).strip()

    else:
        # Non-streaming response
        resp = client.chat.completions.create(
            model="openrouter/free",
            messages=[{"role": "user", "content": prompt_text}],
            temperature=0.2,
        )
        return resp.choices[0].message.content.strip()
    


def generate_rag_response(
    query, search_type="hybrid", top_k=5, model_type="ollama", stream=False
):
    """
    Generate RAG response using retrieved chunks.

    Args:
        query: User query
        search_type: Type of search (keyword, semantic, hybrid)
        top_k: Number of chunks to retrieve
        model_type: Type of model to use (gemini, ollama)
        stream: Whether to stream the response

    Returns:
        Generated response or generator for streaming
    """
    try:
        # Step 1: Retrieve relevant chunks based on search type
        if search_type == "keyword":
            results = keyword_search(query, top_k=top_k)
        elif search_type == "semantic":
            results = semantic_search(query, top_k=top_k)
        else:  # hybrid
            results = hybrid_search(query, top_k=top_k)

        if not results:
            message = "No relevant information found. Please try a different search type or refine your question."
            if stream:
                yield message
                return
            else:
                return message

        # Step 2: Format retrieved contexts
        contexts = []
        for i, hit in enumerate(results):
            source = hit["_source"]
            content = source.get("content", "")
            content_type = source.get("content_type", "unknown")

            # Add metadata if available
            metadata_info = ""
            if "metadata" in source and source["metadata"]:
                if "caption" in source["metadata"] and source["metadata"]["caption"]:
                    metadata_info += f"\nCaption: {source['metadata']['caption']}"

            context_entry = (
                f"[Document {i+1} - {content_type}]{metadata_info}\n{content}"
            )
            contexts.append(context_entry)

        # Step 3: Format the prompt using LangChain template
        context_text = "\n\n---\n\n".join(contexts)
        prompt_text = prompt.format(context=context_text, question=query)

        # Step 4: Generate response with selected model
        if model_type == "openrouter":
            if stream:
                yield from generate_with_OpenRouter(prompt_text, stream=True)
            else:
                return generate_with_OpenRouter(prompt_text, stream=False)
        else:  # ollama
            if stream:
                yield from generate_with_ollama(prompt_text, stream=True)
            else:
                return generate_with_ollama(prompt_text, stream=False)

    except Exception as e:
        error_message = f"Error in RAG process: {str(e)}"
        if stream:
            yield error_message
        else:
            return error_message


# For testing
if __name__ == "__main__":
    # Test both streaming and non-streaming
    query = "How does RAG work?"

    # Test streaming
    print("Response: ", end="", flush=True)
    for chunk in generate_rag_response(query, "hybrid", 3, "openrouter", True):
        print(chunk, end="", flush=True)

    # Generating streaming response with Ollama
    print("\n\nOllama Streaming Response: ", end="", flush=True)
    for chunk in generate_rag_response(query, "hybrid", 3, "ollama", True):
        print(chunk, end="", flush=True)



