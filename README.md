# LLaMA 3 LoRA Project

This project allows you to fine-tune **LLaMA 3.2B Instruct** using **LoRA adapters** on CPU. The base model is in GGUF format for `llama.cpp`, and the LoRA adapter will be saved in `.safetensors` format.

## Setup

1. Clone or create the project folder:

```sh
git clone https://github.com/mrepol742/llama3-lora-project
cd llama3-lora-project
```

2. Download the base LLaMA 3.2B Instruct model in GGUF format and place it in the `models/` directory.
   [Download LLaMA 3.2B Instruct GGUF](https://huggingface.co/NousResearch/LLaMA-3.2B-Instruct-GGUF)

3 Create and activate a Python virtual environment:

```sh
python -m venv venv
source venv/bin/activate
```

4. Install the required dependencies:

```
pip install -r requirements.txt
```

## Dataset

Prepare your training dataset in a JSON format where each entry contains a "prompt" and a "response". For example:

```json
[
  {
    "prompt": "Explain gravity in simple terms.",
    "completion": "Gravity is the force that pulls objects toward each other."
  },
  {
    "prompt": "What is AI?",
    "completion": "AI is the simulation of human intelligence by machines."
  }
]
```

## Training LoRA Adapter

```sh
python scripts/train_lora.py
```

## License

This project is licensed under the **MIT License**.  
You are free to use, modify, and distribute this project for personal or commercial purposes.

> Note: The base LLaMA 3.2B model itself is under **Meta LLaMA non-commercial research license**; you must **not redistribute the full model**. Only this LoRA adapters and scripts fall under MIT.
