import fitz  # PyMuPDF
import re
import time
import torch
import nltk
from nltk.tokenize import sent_tokenize
from transformers import T5ForConditionalGeneration, T5Tokenizer

# ==========================================
# 0. SETUP
# ==========================================
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
device = torch.device("cpu")

LOCAL_MODEL_DIR = "./my_local_t5"
print("\n================ SYSTEM BOOT ================")
print("🚀 Engine: CPU | Loading T5 AI...")
tokenizer = T5Tokenizer.from_pretrained(LOCAL_MODEL_DIR, legacy=False)
model = T5ForConditionalGeneration.from_pretrained(LOCAL_MODEL_DIR).to(device)
print("=============================================\n")

# ==========================================
# 1. PDF INGESTION PIPELINE
# ==========================================
def extract_text_from_pdf(pdf_path):
    print(f"[PDF INGESTION] -> Reading '{pdf_path}'...")
    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        print(f"❌ ERROR: Could not open {pdf_path}. Make sure the file exists!")
        return None

    full_text = ""
    for page_num in range(doc.page_count):
        full_text += doc.load_page(page_num).get_text("text") + "\n"
        
    # Clean text for AI processing
    clean_text = re.sub(r'\s+', ' ', full_text)
    clean_text = re.sub(r'-\s+', '', clean_text)
    
    print(f"-> Successfully extracted {len(clean_text.split())} words from {doc.page_count} pages.\n")
    return clean_text.strip()

# ==========================================
# 2. AI TASK PROCESSOR
# ==========================================
def run_t5_task(prefix, text, max_out_length):
    inputs = tokenizer([prefix + text], max_length=512, return_tensors="pt", truncation=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        output_ids = model.generate(
            inputs["input_ids"],
            num_beams=2, 
            min_length=15,
            max_length=max_out_length,
            early_stopping=True
        )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)

# ==========================================
# 3. CHUNKING & MULTI-LINGUAL STITCHING
# ==========================================
def process_full_document(text, max_words_per_chunk=150):
    print("[CHUNKING PROCESS INITIATED]")
    sentences = sent_tokenize(text)
    chunks, current_chunk, current_word_count = [], [], 0

    for sentence in sentences:
        word_count = len(sentence.split())
        if current_word_count + word_count > max_words_per_chunk:
            chunks.append(" ".join(current_chunk))
            current_chunk = [sentence]
            current_word_count = word_count
        else:
            current_chunk.append(sentence)
            current_word_count += word_count
    if current_chunk:
        chunks.append(" ".join(current_chunk))

    print(f"-> Document safely split into {len(chunks)} chunks.\n")
    master_english, master_french, master_german = [], [], []

    for i, chunk in enumerate(chunks):
        print(f">> Processing Chunk {i+1}/{len(chunks)}...")
        eng_summary = run_t5_task("summarize: ", chunk, max_out_length=80)
        master_english.append(eng_summary)
        
        fra_summary = run_t5_task("translate English to French: ", eng_summary, max_out_length=100)
        master_french.append(fra_summary)

        ger_summary = run_t5_task("translate English to German: ", eng_summary, max_out_length=100)
        master_german.append(ger_summary)

    return " ".join(master_english), " ".join(master_french), " ".join(master_german)

# ==========================================
# 4. RUN THE REAL-WORLD TEST
# ==========================================
if __name__ == "__main__":
    # Change this to the exact name of a real PDF in your folder!
    target_pdf = "sample_research.pdf" 
    
    total_start = time.time()
    
    # 1. Extract the text
    paper_text = extract_text_from_pdf(target_pdf)
    
    if paper_text:
        # 2. Process the text through the AI
        eng_final, fra_final, ger_final = process_full_document(paper_text)

        print("\n================ 🇬🇧 MASTER ENGLISH SUMMARY ================\n")
        print(eng_final)
        
        print("\n================ 🇫🇷 MASTER FRENCH SUMMARY ================\n")
        print(fra_final)

        print(f"\n⏱ Total Processing Time: {round(time.time() - total_start, 2)} seconds")