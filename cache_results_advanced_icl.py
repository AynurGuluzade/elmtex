import json
import requests
from tqdm import tqdm
from openai import OpenAI

# icl api
ICL_APP_API = "http://xxx:8181/retrieve"

# prepare vllm client
MODEL_NAME = "Llama-3.1-8B-Instruct"
MODEL_API = 'http://xxx:4551/v1'

LANG = "de"
OUTPUT_FILE_NAME = f"test_{MODEL_NAME}_advanced_icl"
SYSTEM_PROMPT = open("/prompts/advanced_icl.txt", "r").read()
DATA_PATH = f"/data/{LANG}"

vllm_client = OpenAI(
    api_key="EMPTY",
    base_url=MODEL_API
)

# read data
data = json.load(open(f"{DATA_PATH}/test.json"))

def get_icl_examples(report, top_k=5):
    data = {
        'query': report,
        'top_k': top_k
    }

    response = requests.post(ICL_APP_API, json=data)

    if response.status_code == 200:
        response_data = json.loads(response.text)
        return response_data.get('results')
    else:
        print("API request failed with status code:", response.status_code)
        return None

def prepare_prompt(examples):
    formatted_prompt = "### Examples:\n\n"
    for i, example in enumerate(examples):
        report = example.get('report')
        summary = example.get('summary')
        formatted_prompt += f"### Clinical Report {i+1}:\n"
        formatted_prompt += f"```\n"
        formatted_prompt += report + "\n"
        formatted_prompt += f"```\n\n"
        formatted_prompt += f"Output:\n\n"
        formatted_prompt += f"```json\n"
        formatted_prompt += summary + "\n"
        formatted_prompt += f"```\n\n"
        formatted_prompt += f"---\n"

    formatted_prompt += "Now Begin! If you solve the task correctly, you will receive a reward of $1,000,000."

    return f"{SYSTEM_PROMPT}\n{formatted_prompt}"

for i, d in enumerate(tqdm(data)):
    clinical_report = d['report']
    response_content = None

    try:
        icl_examples = get_icl_examples(clinical_report)
        system_prompt = prepare_prompt(icl_examples)
        model_response = vllm_client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"### Clinical Report:\n```\n{clinical_report}\n```\n\nOutput:"}
            ],
            seed=1234,
            temperature=0.1
        )
        response_content = model_response.choices[0].message.content
        cleaned_output = response_content.replace("```json\n", "").replace("\n```", "")
        response_json = json.loads(cleaned_output)

        d['model_prediction'] = response_json
    except Exception as e:
        print(e)
        if response_content:
            d['model_prediction'] = response_content
        else:
            d['model_prediction'] = None

    if (i+1) % 50 == 0:
        with open(f"{DATA_PATH}/cached_results/{OUTPUT_FILE_NAME}.json", "w") as _file:
            json.dump(data, _file, ensure_ascii=False, indent=4)

with open(f"{DATA_PATH}/cached_results/{OUTPUT_FILE_NAME}.json", "w") as _file:
    json.dump(data, _file, ensure_ascii=False, indent=4)