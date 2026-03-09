from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
import os
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dataset_path = os.path.join(BASE_DIR, "data", "train.json")
adapter_output_path = os.path.join(BASE_DIR, "adapters", "lora_adapter")
base_model_path = os.path.join(BASE_DIR, "models", "Llama-3.2-3B-Instruct-Q6_K_L.gguf")

model = AutoModelForCausalLM.from_pretrained(
    ".", gguf_file="models/Llama-3.2-3B-Instruct-Q6_K_L.gguf"
)
tokenizer = AutoTokenizer.from_pretrained(
    ".", gguf_file="models/Llama-3.2-3B-Instruct-Q6_K_L.gguf"
)
tokenizer.pad_token = tokenizer.eos_token

lora_config = LoraConfig(
    r=8,  # small rank for CPU
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

lora_model = get_peft_model(model, lora_config)

dataset = load_dataset("json", data_files=dataset_path)

def tokenize(batch):
    tokens = tokenizer(batch["prompt"], batch["completion"], truncation=True, padding="max_length", max_length=128)
    tokens["labels"] = [
        [(t if t != tokenizer.pad_token_id else -100) for t in seq]
        for seq in tokens["input_ids"]
    ]
    return tokens

tokenized_dataset = dataset["train"].map(tokenize, batched=True)

training_args = TrainingArguments(
    output_dir=adapter_output_path,
    per_device_train_batch_size=1,  # CPU-friendly
    num_train_epochs=1,  # small for testing
    learning_rate=1e-4,
    logging_steps=1,
    save_strategy="epoch",
    fp16=False,
)

trainer = Trainer(model=lora_model, args=training_args, train_dataset=tokenized_dataset)

trainer.train()

lora_model.save_pretrained(adapter_output_path, safe_serialization=True)
print(f"LoRA adapter saved to {adapter_output_path}")
