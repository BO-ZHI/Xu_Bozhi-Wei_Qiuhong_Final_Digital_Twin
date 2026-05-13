# Xu_Bozhi-Wei_Qiuhong_Final_Digital_Twin

This repository contains the final project materials for predicting consumer behavior with LLM-powered digital twins. The project combines consumer-specific fine-tuning with retrieval-augmented generation (RAG) to model purchase decisions using Amazon Reviews data.

## Repository Structure

```text
.
|-- docs/
|   |-- README.docx
|   |-- Xu_Bozhi-Wei_Qiuhong_final_paper.docx
|   `-- Xu_Bozhi-Wei_Qiuhong_final_slides.pdf
|-- notebooks/
|   `-- test_metrics.ipynb
|-- scripts/
|   |-- rag_test_base.sh
|   `-- rag_test_ft.sh
|-- src/
|   |-- rag_gen_yaml.py
|   |-- rag_vllm_base.py
|   `-- rag_vllm_ft.py
|-- .gitignore
|-- requirements.txt
`-- README.md
```

## Contents

- `src/rag_gen_yaml.py`: generates the LLaMA-Factory inference YAML for a fine-tuned LoRA adapter.
- `src/rag_vllm_base.py`: runs RAG evaluation with the base Qwen2.5-7B model.
- `src/rag_vllm_ft.py`: runs RAG evaluation with a fine-tuned Qwen2.5-7B LoRA model served through the LLaMA-Factory API.
- `scripts/rag_test_base.sh`: batch runner for base-model RAG tests across customer IDs.
- `scripts/rag_test_ft.sh`: batch runner for fine-tuning and fine-tuned RAG tests across customer IDs.
- `notebooks/test_metrics.ipynb`: notebook for aggregating JSON outputs and computing accuracy, precision, recall, F1, ROC-AUC, confusion matrix counts, and related metrics.
- `docs/`: original setup notes, final paper, and final slide deck.

## External Data and Models

The scripts expect the LLaMA-Factory project, Qwen2.5-7B-Instruct model files, Amazon Reviews derived datasets, RAG CSV files, and embedding model files to exist in the absolute paths used in the source code. The original setup notes in `docs/README.docx` describe those data and model locations.

Key external resources referenced by the project:

- Amazon Reviews 2023 dataset: https://amazon-reviews-2023.github.io/
- LLaMA-Factory: https://github.com/hiyouga/LLaMA-Factory
- Qwen2.5-7B-Instruct model
- BAAI/bge-base-en-v1.5 embedding model

Large data files and model checkpoints are intentionally excluded from this repository.

## Environment

Install Python dependencies with:

```bash
pip install -r requirements.txt
```

The training script also requires a working LLaMA-Factory installation with `llamafactory-cli` available on `PATH`.

## Usage

Run the base model RAG batch from the repository root:

```bash
bash scripts/rag_test_base.sh
```

Run the fine-tuning plus RAG batch from the repository root:

```bash
bash scripts/rag_test_ft.sh
```

For a single customer ID, run:

```bash
python src/rag_vllm_base.py --id_num CUSTOMER_ID
python src/rag_gen_yaml.py --id_num CUSTOMER_ID
python src/rag_vllm_ft.py --id_num CUSTOMER_ID
```

## GitHub

Suggested remote:

```bash
git remote add origin https://github.com/BO-ZHI/Xu_Bozhi-Wei_Qiuhong_Final_Digital_Twin.git
```
