import os
os.environ['HF_TOKEN'] = "xxx" # Add Huggingface token
import torch
from trl import SFTTrainer
from peft import LoraConfig
from datasets import load_dataset
from transformers import TrainingArguments, AutoTokenizer, AutoModelForCausalLM

MODEL = "meta-llama/Llama-3.1-8B-Instruct"
# Run /scripts/prepare_train_chat_data.py to generate train_chat_en_de.json file
DATA = "/data/train_chat_en_de.json"
OUTPUT_DIR = f"/checkpoints/{MODEL}"
BATCH_SIZE = 4
GRAD_ACC_STEPS = 8

# Load jsonl data from disk
dataset = load_dataset("json", data_files=DATA, split="train")

# Hugging Face model id
model_id = MODEL

# Load model and tokenizer
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto",
    attn_implementation="flash_attention_2",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
tokenizer.padding_side = 'right' # to prevent warnings
tokenizer.add_special_tokens({'pad_token': '[PAD]'}) # Only for llama 3 since they dont have a pad token

peft_config = LoraConfig(
    lora_alpha=128,
    lora_dropout=0.05,
    r=256,
    bias="none",
    target_modules="all-linear",
    task_type="CAUSAL_LM"
)

args = TrainingArguments(
    output_dir=OUTPUT_DIR,                          # directory to save and repository id
    num_train_epochs=3,                             # number of training epochs
    per_device_train_batch_size=BATCH_SIZE,         # batch size per device during training
    gradient_accumulation_steps=GRAD_ACC_STEPS,     # number of steps before performing a backward/update pass
    gradient_checkpointing=True,                    # use gradient checkpointing to save memory
    optim="adamw_torch_fused",                      # use fused adamw optimizer
    logging_steps=5,                                # log every 5 steps
    save_strategy="epoch",                          # save checkpoint every epoch
    learning_rate=2e-4,                             # learning rate, based on QLoRA paper
    bf16=True,                                      # use bfloat16 precision
    tf32=True,                                      # use tf32 precision
    max_grad_norm=0.3,                              # max gradient norm based on QLoRA paper
    warmup_ratio=0.03,                              # warmup ratio based on QLoRA paper
    lr_scheduler_type="constant",                   # use constant learning rate scheduler
)

max_seq_length = 5120 # max sequence length for model and packing of the dataset

trainer = SFTTrainer(
    model=model,
    args=args,
    train_dataset=dataset,
    peft_config=peft_config,
    max_seq_length=max_seq_length,
    tokenizer=tokenizer,
    packing=True,
    dataset_kwargs={
        "add_special_tokens": False,  # We template with special tokens
        "append_concat_token": False, # No need to add additional separator token
    }
)

# start training, the model will be automatically saved to the hub and the output directory
trainer.train()
trainer.save_model()