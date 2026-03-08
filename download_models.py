import os
import sys

print("==================================================")
print("1/2: Downloading EasyOCR Language Models...")
print("==================================================")
try:
    import easyocr
    # This will trigger the download of the detection and recognition models
    reader = easyocr.Reader(['en'], gpu=False)
    print("✅ EasyOCR models downloaded successfully!\n")
except Exception as e:
    print(f"❌ Error downloading EasyOCR models: {e}\n")

print("==================================================")
print("2/2: Downloading HuggingFace Flan-T5 Explainer Model...")
print("==================================================")
try:
    from transformers import pipeline
    # This will trigger the download of the flan-t5-base model (~300MB)
    pipe = pipeline("text2text-generation", model="google/flan-t5-base", tokenizer="google/flan-t5-base")
    print("✅ HuggingFace model downloaded successfully!\n")
except Exception as e:
    print(f"❌ Error downloading HuggingFace model: {e}\n")

print("==================================================")
print("🎉 All models downloaded! You can now run the Streamlit app without it freezing.")
print("==================================================")
