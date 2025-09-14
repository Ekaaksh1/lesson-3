from PIL import Image
import requests
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration

# Load the processor and model
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

# Load an image (local or from URL)
image_url = "https://example.com/sample.jpg"  # Replace with your image URL or local path
image = Image.open(requests.get(image_url, stream=True).raw).convert("RGB")

# Preprocess the image
inputs = processor(images=image, return_tensors="pt")

# Generate caption
with torch.no_grad():
    output = model.generate(**inputs)

caption = processor.decode(output[0], skip_special_tokens=True)
print("📝 Caption:", caption)
