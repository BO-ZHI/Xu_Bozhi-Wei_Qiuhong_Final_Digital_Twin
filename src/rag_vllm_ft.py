import os
import time
import json
import argparse
import requests
import pandas as pd
from tqdm import tqdm
from llama_index.core import Document, VectorStoreIndex, Settings
from llama_index.llms.openai_like import OpenAILike
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import StorageContext, load_index_from_storage

parser = argparse.ArgumentParser(description="Generate YAML configuration for model.")
parser.add_argument("--id_num", required=True, help="The ID number to be used in the adapter path")
args = parser.parse_args()
id_num = args.id_num


output_dir = "/root/autodl-tmp/LLaMA-Factory/RAG/customer_304_test"
os.makedirs(output_dir, exist_ok=True)


def convert_df_to_documents(df, purchased_value):

    print("Converting DataFrame to Document objects...")

    metadata_fields = ['title_y', 'main_category']

    documents = [
        Document(
            text="\n".join([f"**{key.replace('_', ' ').title()}**: {value}" for key, value in row.to_dict().items()]),
            metadata={**{key: row.get(key) for key in metadata_fields}, "purchased": purchased_value}
        )
        for _, row in df.iterrows()
    ]

    print(f"Converted {len(documents)} documents.")
    return documents



def check_port():
    try:
        response = requests.get("http://localhost:8000/v1/models")

        if response.status_code == 200:
            return True
        else:
            return False
    except requests.exceptions.RequestException as e:
        return False

# Print the status of the port check
print(f"Checking connection to port 8000...")

time.sleep(30)  # Wait for 30 seconds before starting to check

while not check_port():
    print("Port 8000 not accessible, retrying in 5 seconds...")
    time.sleep(5) 

print("Successfully connected to port 8000.")



print(f"Initializing RAG engine and models for id_num: {id_num}...")

embed_model = HuggingFaceEmbedding(model_name="/root/autodl-tmp/LLaMA-Factory/RAG/BAAI/bge-base-en-v1.5")
Settings.embed_model = embed_model


start_time = time.time()


print("Reading no_rag_50.csv file...")
no_rag_file = "/root/autodl-tmp/LLaMA-Factory/RAG/no_rag_50.csv"
df_no = pd.read_csv(no_rag_file)
documents_no = convert_df_to_documents(df_no, 'No.')

print(f"Reading {args.id_num}_rag_yes.csv file...")
id_file_path = f"/root/autodl-tmp/LLaMA-Factory/RAG/yes_304_rag/{args.id_num}_rag_yes.csv"
df_yes = pd.read_csv(id_file_path)
documents_yes = convert_df_to_documents(df_yes, 'Yes.')

print("Merging 'Yes' and 'No' documents...")
documents = documents_yes + documents_no

print("Creating RAG index...")
index = VectorStoreIndex.from_documents(documents)
print("RAG engine initialized.")

end_time = time.time()
elapsed_time = end_time - start_time
print(f"Time taken to merge documents: {elapsed_time:.2f} seconds")


llm = OpenAILike(
    model="/root/autodl-tmp/LLaMA-Factory/models/Qwen2.5-7B-Instruct-LoRA-SFT",
    api_base="http://localhost:8000/v1",
    api_key="fake",
    is_chat_model=True,
)
Settings.llm = llm
print("Models initialized.")


json_file_path = f'/root/autodl-tmp/LLaMA-Factory/RAG/customer_306_test_100_json/{id_num}_test.json'
print(f"Processing data from {json_file_path}...")


chat_engine = index.as_chat_engine()

with open(json_file_path, 'r', encoding='utf-8') as file:
    data = json.load(file)

print(f"Loaded {len(data)} data units.")

data_seq = []
for data_unit in tqdm(data):
    print("-")
    try:

        instruction_text = data_unit['instruction']
        input_text = data_unit['input']
        output_text = data_unit['output']

        rag_text1 = f"Summarize the product information in 30 words for {input_text}."
        print(f"Generating RAG summary for product: {input_text}")
        resp_rag = chat_engine.chat(message=rag_text1)

        rag_text2 = f"""
                        **Task Description**:
                        Consider whether to buy based on your purchase preferences and selectively refer product information {instruction_text}
                        
                        **Product**:
                        {input_text}

                        **Product Information**:
                        {resp_rag.response}
                        
                        **Reference Answer**:
                        When answering "No," do not provide any reasoning.
                    """
        print(f"Generating final RAG-based response for product: {input_text}")
        rag_resp = llm.complete(rag_text2)
        rag_resp_text = rag_resp.text
        data_unit['output_qwen_7b_lora_rag'] = rag_resp_text
    except:
        print(data_unit)
        pass
    data_seq.append(data_unit)


output_file_path = f'{output_dir}/{id_num}_test.json'

print(f"Saving results to {output_file_path}...")
with open(output_file_path, 'w', encoding='utf-8') as json_file:
    json.dump(data_seq, json_file, ensure_ascii=False, indent=4)

print(f"Finished processing {id_num}. Results saved to {output_file_path}.")
