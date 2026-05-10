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
import requests
from opensearchpy import OpenSearch
load_dotenv()


def process_AllImages_WithCaptioning(rawchunks,modelOpenRouter=True):

    Processed_Image_Captions=[]

    def check_caption(index):
        if index + 1 < len(rawchunks) and isinstance(rawchunks[index + 1],FigureCaption):
                caption = rawchunks[index + 1].text
        else :
            caption = "No caption available"
        return caption
    
    from dotenv import load_dotenv
    import os, base64
    # from openai import OpenAI
    load_dotenv()  # Load environment variables from .env file
    #open_router_key = os.environ.get("OPENROUTER_API_KEY")
    # 1) Configure OpenRouter via OpenAI client (OpenAI-compatible)
    client = OpenAI(
        api_key=os.environ["OPENROUTER_API_KEY"],
        #os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",  # OpenRouter base URL
    )

    def describe_image_base64(img_b64: str, caption: str = "", ocr_text: str = "") -> str:
        """
        Sends a multimodal chat request through OpenRouter's free router.
        Pass raw base64 (NO 'data:image/...;base64,' prefix).
        """
        # Build the message content: text + image



        
        content = [
            {"type": "text",
            "text": (
                "Describe this image in 5–7 sentences. Be factual and concise. "
                f"Caption (if any): {caption}\nOCR text (if any): {ocr_text}"
            )},
            {"type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{img_b64}"}}
        ]

        # 2) Ask the router to pick a FREE vision-capable model
        #    The router filters for image understanding automatically when content includes an image.
        #    (Availability varies; free pool may change.)  [2](https://openrouter.ai/openrouter/free)
        resp = client.chat.completions.create(
            model="mistralai/mistral-small-3.1-24b-instruct:free",
            messages=[{"role": "user", "content": content}],
            temperature=0.2,
        )

        
        # Optional: log backend that was actually used
        # used_model = getattr(resp, "model", "unknown")
        # print("Backend model used by router:", used_model)

        return resp.choices[0].message.content.strip()

    for index,chunk_item in enumerate(rawchunks):
        if isinstance(chunk_item,Image):

            caption = check_caption(index)
            
            Image_fetched ={
                "caption": caption,
                "Image_text": chunk_item.text,
                "Image_base64": chunk_item.metadata.image_base64,
                "content": chunk_item.text, #Fallback to image text if unable to fetch description of image from model
                "content_type": "image",
                "file_name": chunk_item.metadata.filename
            }
            if modelOpenRouter:
                processed_Image_Caption = describe_image_base64(Image_fetched["Image_base64"], Image_fetched["caption"], Image_fetched["Image_text"])
                Image_fetched["content"] = processed_Image_Caption

            Processed_Image_Captions.append(Image_fetched)

    
    return Processed_Image_Captions
    

def process_AllTables_WithDescription(rawchunks,modelOpenRouter=True):

    from dotenv import load_dotenv
    import os, base64
    from openai import OpenAI
    load_dotenv()  # Load environment variables from .env file
    #open_router_key = os.environ.get("OPENROUTER_API_KEY")
    # 1) Configure OpenRouter via OpenAI client (OpenAI-compatible)
    client = OpenAI(
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",  # OpenRouter base URL
    )
    def describe_Table_Html(table_html: str, caption: str = "") -> str:
        """
        Sends a chat request to OpenRouter's free router to describe a table based on its HTML representation.
        """
        # Build the message content: text + table HTML
        content = [
            {"type": "text",
            "text": (
                "Describe the content and structure of this table in 4–7 sentences.Include any notable trends insights or key data points. Be factual and concise. "
                f"Caption (if any): {caption}"
            )},
            {"type": "table_html",
            "table_html": table_html}
        ]

        # Ask the router to pick a FREE model capable of understanding tables
        resp = client.chat.completions.create(
            model="openrouter/free",
            messages=[{"role": "user", "content": content}],
            temperature=0.2,
        )

        return resp.choices[0].message.content.strip()
    

    Tables_fetched = []
    for index,chunk_item in enumerate(rawchunks):
        if isinstance(chunk_item,Table):
            Table_fetched = {
                "table_html": chunk_item.metadata.text_as_html,
                "table_text": chunk_item.text,
                "content" : chunk_item.text, #Fallback to table text if unable to fetch description of table from model
                "content_type": "table",
                "file_name": chunk_item.metadata.filename
            }
            if modelOpenRouter:
                processed_Table_Description = describe_Table_Html(Table_fetched["table_html"], Table_fetched["table_text"])
                Table_fetched["content"] = processed_Table_Description

            Tables_fetched.append(Table_fetched)
        
    return Tables_fetched


def prepare_Semantic_SearchChunks(rawchunks):

    chunks_Fetched = []
    for index,chunk_item in enumerate(rawchunks):
        if isinstance(chunk_item,CompositeElement):
            chunnk_data = {
                "content": chunk_item.text,
                "content_type": "text",
                "file_name": chunk_item.metadata.filename
            }
            chunks_Fetched.append(chunnk_data)
    return chunks_Fetched



if __name__ == "__main__":
    ##Imports for Unstructured Library to parse the PDF file and extract the chunks
    from unstructured.partition.pdf import partition_pdf
    from unstructured.documents.elements import Element,Text,Image,FigureCaption,Table,CompositeElement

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

    #caliing the partition_pdf function to parse the pdf file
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
    # processed_Chunks = prepare_Semantic_SearchChunks(semantic_Chunk)

    # for chunk in processed_Chunks:
    #     print(f"File Name: {chunk['file_name']}")
    #     print(f"Content: {chunk['content']}")
    #     print("-" * 50)

    # for table in processed_Tables:
    #     print(f"File Name: {table['file_name']}")
    #     print(f"Description: {table['content']}")
    #     print("-" * 50)

    # for image in processed_Images:
    #     print(f"File Name: {image['file_name']}")
    #     print(f"Caption: {image['caption']}")
    #     print(f"Description: {image['content']}")
    #     print("-" * 50)



