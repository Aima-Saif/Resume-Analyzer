# sentence_rewriter.py (No sentencepiece)

from transformers import BartTokenizer, BartForConditionalGeneration
import torch

# Load BART model
model_name = "facebook/bart-large-cnn"
tokenizer = BartTokenizer.from_pretrained(model_name)
model = BartForConditionalGeneration.from_pretrained(model_name)

def rewrite_sentences(text):
    prompt = f"Rewrite this professionally:\n{text}"

    # Tokenize
    inputs = tokenizer(prompt, return_tensors="pt", max_length=1024, truncation=True)
    
    # Generate
    summary_ids = model.generate(
        inputs["input_ids"],
        num_beams=4,
        max_length=512,
        early_stopping=True
    )

    output = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    return {"rewritten_text": output}
