import os

from openai import OpenAI



def call_Mistral():

    client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
    )
    completion = client.chat.completions.create(
#   extra_headers={
#     "HTTP-Referer": "<YOUR_SITE_URL>", # Optional. Site URL for rankings on openrouter.ai.
#     "X-Title": "<YOUR_SITE_NAME>", # Optional. Site title for rankings on openrouter.ai.
#   },
    extra_body={},
    model="mistralai/mistral-small-3.1-24b-instruct:free",
    messages=[
        {
        "role": "user",
        "content": [
            {
            "type": "text",
            "text": "What is in this image?"
            },
            {
            "type": "image_url",
            "image_url": {
                "url": "https://live.staticflickr.com/3851/14825276609_098cac593d_b.jpg"
            }
            }
        ]
        }
    ]
    )
    print(completion.choices[0].message.content)

if __name__ =="__main__":
    call_Mistral()


