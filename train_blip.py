import os
import json
from PIL import Image
from datasets import Dataset
from transformers import BlipProcessor, BlipForConditionalGeneration
from torch.utils.data import DataLoader
from transformers import default_data_collator
import torch
from tqdm import tqdm

# --- CONFIG ---
image_folder = "my_dataset/images"
caption_file = "my_dataset/real/captions.json"
checkpoint_path = "blip_finetuned"
num_epochs = 15
batch_size = 2
lr = 5e-5

# --- LOAD DATASET ---
with open(caption_file, encoding="utf-8") as f:
    captions = json.load(f)

data = []
for filename, caption in captions.items():
    image_path = os.path.join(image_folder, filename)
    if os.path.exists(image_path):
        data.append({"image": image_path, "text": caption})

dataset = Dataset.from_list(data)
print(f"📊 จำนวนข้อมูลที่โหลดได้: {len(dataset)}")


# --- LOAD MODEL OR CHECKPOINT ---
if os.path.exists(checkpoint_path):
    print("🔄 Loading model from checkpoint...")
    model = BlipForConditionalGeneration.from_pretrained(checkpoint_path)
    processor = BlipProcessor.from_pretrained(checkpoint_path)
else:
    print("🆕 Loading base model...")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")

# --- PREPROCESS ---
def transform(example):
    image = Image.open(example["image"]).convert("RGB")
    inputs = processor(
        images=image,
        text=example["text"],
        padding="max_length",
        return_tensors="pt",
        max_length=32,
        truncation=True
    )
    inputs["labels"] = inputs["input_ids"]
    return {k: v.squeeze(0) for k, v in inputs.items()}

dataset = dataset.map(transform, remove_columns=dataset.column_names)

# --- DATALOADER ---
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=default_data_collator)

# --- TRAINING SETUP ---
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.train()

# --- TRAIN LOOP ---
for epoch in range(num_epochs):
    print(f"📚 Epoch {epoch+1}/{num_epochs}")
    for batch in tqdm(dataloader):
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

# --- SAVE MODEL ---
print("💾 Saving model to blip_finetuned...")
model.save_pretrained("blip_finetuned")
processor.save_pretrained("blip_finetuned")
print("✅ Training complete and model saved!")
