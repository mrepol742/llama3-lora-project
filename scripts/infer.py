from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_model = AutoModelForCausalLM.from_pretrained(
    "../models/Llama-3.2-3B-Instruct-Q6_K_L.gguf", device_map="cpu"
)
adapter_model = PeftModel.from_pretrained(base_model, "../adapters/my_lora_adapter")

tokenizer = AutoTokenizer.from_pretrained("../models/Llama-3.2-3B-Instruct-Q6_K_L.gguf")
prompt = "Explain photosynthesis in simple terms."

inputs = tokenizer(prompt, return_tensors="pt")
outputs = adapter_model.generate(**inputs, max_new_tokens=100)
print(tokenizer.decode(outputs[0]))
