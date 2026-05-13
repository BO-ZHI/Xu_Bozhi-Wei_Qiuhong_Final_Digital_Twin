import yaml
import os
import argparse


parser = argparse.ArgumentParser(description="Generate YAML configuration for model.")
parser.add_argument("--id_num", required=True, help="The ID number to be used in the adapter path")
args = parser.parse_args()


id_num = args.id_num


data = {
    'model_name_or_path': '/root/autodl-tmp/LLaMA-Factory/models/Qwen2.5-7B-Instruct',
    'adapter_name_or_path': f'/root/autodl-tmp/LLaMA-Factory/saves/Qwen-7B/lora/{id_num}',  
    'template': 'qwen',
    'infer_backend': 'huggingface',  
    'trust_remote_code': True
}


output_dir = '/root/autodl-tmp/LLaMA-Factory/examples/inference'
os.makedirs(output_dir, exist_ok=True)


file_path = os.path.join(output_dir, 'qwen_7b_lora_sft.yaml')


with open(file_path, 'w') as yaml_file:
    yaml.dump(data, yaml_file, default_flow_style=False)

print(f"YAML created: {file_path}")
