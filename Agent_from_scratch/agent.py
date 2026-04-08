import os
from huggingface_hub import InferenceClient
from dotenv import load_dotenv
from systemprompt import SYSTEM_PROMPT

load_dotenv()


HF_TOKEN = os.environ.get("HF_TOKEN")
if HF_TOKEN:
    print(f"Token loaded successfully (Length: {len(HF_TOKEN)})")
else:
    print("Token NOT found in environment!")

prompt=SYSTEM_PROMPT



  

# Dummy function
def get_weather(location):
    return f"the weather in {location} is sunny with low temperatures. \n"

get_weather('London')

if __name__ == "__main__":
    client = InferenceClient(model="moonshotai/Kimi-K2.5", token=HF_TOKEN)
    
    messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": "What is the weather in Uttar Pradesh"},
            
    ]

    output = client.chat.completions.create(
    messages=messages,
    stream=False,
    max_tokens=1024,
    extra_body={'thinking': {'type': 'disabled'}},
    )

    
    messages2=[
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": "What's the weather in London ?"},
    {"role": "assistant", "content": output.choices[0].message.content + "Observation:\n" + get_weather('London')},
    ]  

    output2 = client.chat.completions.create(
    messages=messages2,
    stream=False,
    max_tokens=1024,
    extra_body={'thinking': {'type': 'disabled'}},
    )
    print(output2.choices[0].message.content)

