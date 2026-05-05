import json
import os
import time
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel
from typing import List
from tqdm import tqdm

# Định nghĩa cấu trúc output cho OpenAI (Structured Outputs)
class Triple(BaseModel):
    subject: str
    predicate: str
    object: str

class ExtractionResult(BaseModel):
    triples: List[Triple]

def chunk_text(text, chunk_size=2000):
    """Chia nhỏ văn bản thành các chunk có độ dài khoảng `chunk_size` ký tự."""
    words = text.split()
    chunks = []
    current_chunk = []
    current_length = 0
    for word in words:
        current_chunk.append(word)
        current_length += len(word) + 1
        if current_length >= chunk_size:
            chunks.append(" ".join(current_chunk))
            current_chunk = []
            current_length = 0
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks

def extract_triples(client, text_chunk):
    """Sử dụng LLM để trích xuất triples từ một đoạn văn bản."""
    system_prompt = """
    You are an expert knowledge graph extractor. 
    Extract the most important entities and relationships from the text.
    Return them as a list of triples: (subject, predicate, object).
    Examples of predicates: FOUNDED_BY, CEO_OF, DEVELOPED, PARTNERSHIP_WITH, ACQUIRED, COMPETES_WITH, BASED_IN, HAS_PRODUCT, etc.
    Keep entities concise (e.g., "OpenAI" instead of "the AI research company OpenAI").
    Only extract factual and objective relationships.
    """
    
    try:
        completion = client.beta.chat.completions.parse(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text_chunk}
            ],
            response_format=ExtractionResult,
            temperature=0.1
        )
        return completion.choices[0].message.parsed.triples
    except Exception as e:
        print(f"Error during extraction: {e}")
        return []

def main():
    # Load environment variables từ file .env
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Lỗi: Không tìm thấy OPENAI_API_KEY trong file .env")
        return

    client = OpenAI(api_key=api_key)

    # Đọc corpus
    print("Đang đọc file corpus.json...")
    try:
        with open('corpus.json', 'r', encoding='utf-8') as f:
            corpus = json.load(f)
    except FileNotFoundError:
        print("Lỗi: Không tìm thấy corpus.json. Hãy chạy Bước 1 trước.")
        return

    all_triples = []
    
    print("Bắt đầu quá trình trích xuất thực thể và quan hệ...")
    
    for doc in corpus:
        source = doc["source"]
        text = doc["text"]
        print(f"\n-> Xử lý công ty: {source} (Độ dài: {len(text)} ký tự)")
        
        chunks = chunk_text(text, chunk_size=2000)
        
        # Để tránh việc gọi API quá nhiều và tốn thời gian/token cho bài Lab, 
        # ta giới hạn xử lý 5 chunk đầu tiên (khoảng ~1500-2000 từ) của mỗi công ty.
        max_chunks = 5
        chunks_to_process = chunks[:max_chunks]
        
        for i, chunk in enumerate(chunks_to_process):
            print(f"  - Extracting chunk {i+1}/{len(chunks_to_process)}...")
            triples = extract_triples(client, chunk)
            if triples:
                for t in triples:
                    all_triples.append({
                        "subject": t.subject,
                        "predicate": t.predicate,
                        "object": t.object,
                        "source": source
                    })
            # Tạm dừng 1s để tránh hit rate limit
            time.sleep(1) 

    # Khử trùng lặp (Deduplication)
    print("\nĐang tiến hành khử trùng lặp các Triples...")
    unique_triples = []
    seen = set()
    for t in all_triples:
        # Tạo key để so sánh, chuyển thành chữ thường để chuẩn hóa
        key = f"{t['subject'].strip().lower()}|{t['predicate'].strip().lower()}|{t['object'].strip().lower()}"
        if key not in seen:
            seen.add(key)
            unique_triples.append(t)

    print(f"=> Tổng số triples trích xuất được: {len(all_triples)}")
    print(f"=> Tổng số triples sau khi khử trùng lặp: {len(unique_triples)}")
    
    # Lưu kết quả
    output_file = 'triples.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(unique_triples, f, ensure_ascii=False, indent=2)
        
    print(f"=> Đã lưu kết quả vào file: {os.path.abspath(output_file)}")

if __name__ == "__main__":
    main()
