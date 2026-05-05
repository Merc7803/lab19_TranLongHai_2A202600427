import os
import json
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from openai import OpenAI

class FlatRAGEngine:
    def __init__(self, collection_name="tech_companies_corpus"):
        load_dotenv()
        self.api_key = os.getenv("OPENAI_API_KEY")
        
        if not self.api_key:
            print("Lỗi: Không tìm thấy OPENAI_API_KEY trong file .env")
            
        self.llm_client = OpenAI(api_key=self.api_key)
        
        # Thiết lập ChromaDB lưu trữ local trong thư mục ./chroma_db
        self.chroma_client = chromadb.PersistentClient(path="./chroma_db")
        
        # Sử dụng model nhúng (embedding) của OpenAI
        self.embedding_function = embedding_functions.OpenAIEmbeddingFunction(
            api_key=self.api_key,
            model_name="text-embedding-3-small"
        )
        
        # Lấy hoặc tạo mới collection (tương tự như bảng trong database)
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_function
        )

    def chunk_text(self, text: str, chunk_size=1000, overlap=200):
        """Hàm chia nhỏ văn bản thành các đoạn (chunks) với kích thước cố định và có đoạn gối nhau."""
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            
            # Tìm khoảng trắng gần nhất để không cắt ngang từ đang viết dở
            if end < len(text):
                last_space = text.rfind(' ', start, end)
                if last_space != -1:
                    end = last_space
                    
            chunks.append(text[start:end])
            
            # Đảm bảo start luôn tăng ít nhất 1 để tránh infinite loop
            next_start = end - overlap
            start = max(start + 1, next_start)
            
        return chunks

    def build_index(self):
        """Đọc văn bản từ corpus.json, chia nhỏ, và lưu vào ChromaDB."""
        # Kiểm tra xem dữ liệu đã được index chưa để tránh chạy lại tốn API
        if self.collection.count() > 0:
            print(f"Collection đã có sẵn {self.collection.count()} chunks. Bỏ qua bước tạo vector embedding.")
            return

        print("Đang đọc file corpus.json...")
        try:
            with open("corpus.json", "r", encoding="utf-8") as f:
                corpus = json.load(f)
        except FileNotFoundError:
            print("Lỗi: Không tìm thấy corpus.json. Hãy đảm bảo Bước 1 đã chạy.")
            return

        print("Bắt đầu chia nhỏ văn bản và tạo embeddings (có thể mất khoảng 1-2 phút)...")
        documents = []
        metadatas = []
        ids = []
        
        for doc in corpus:
            company = doc["source"]
            text = doc["text"]
            
            print(f"  - Xử lý công ty: {company}")
            chunks = self.chunk_text(text)
            
            for i, chunk in enumerate(chunks):
                documents.append(chunk)
                metadatas.append({"company": company, "chunk_index": i})
                ids.append(f"{company.replace(' ', '_')}_{i}")

        print(f"Tổng cộng có {len(documents)} chunks. Đang tiến hành lưu vào ChromaDB...")
        
        # Batching: ChromaDB có giới hạn số lượng docs được thêm mỗi lần, thường batch_size = 100 là an toàn
        batch_size = 100
        for i in range(0, len(documents), batch_size):
            end = min(i + batch_size, len(documents))
            self.collection.add(
                documents=documents[i:end],
                metadatas=metadatas[i:end],
                ids=ids[i:end]
            )
            print(f"  -> Đã lưu {end}/{len(documents)} chunks...")
            
        print("=> Xây dựng cơ sở dữ liệu Vector (ChromaDB) hoàn tất!\n")

    def query(self, question: str, top_k=5):
        """Hàm chính: Truy vấn ChromaDB và dùng LLM sinh câu trả lời."""
        print(f"\n[Flat RAG] Question: '{question}'")
        
        # 1. RETRIEVE: Biến câu hỏi thành vector và tìm 5 chunks giống nhất
        results = self.collection.query(
            query_texts=[question],
            n_results=top_k
        )
        
        if not results['documents'] or not results['documents'][0]:
            print("  -> ⚠️ Không tìm thấy thông tin liên quan trong database.")
            return "Tôi không có đủ thông tin để trả lời câu hỏi này."
            
        retrieved_chunks = results['documents'][0]
        context = "\n\n---\n\n".join(retrieved_chunks)
        print(f"  -> 🔍 Đã tìm thấy {len(retrieved_chunks)} đoạn văn bản liên quan từ ChromaDB.")
        
        # 2. GENERATE: Đưa context cho LLM để sinh câu trả lời
        system_prompt = """
        You are a highly capable AI assistant answering questions based on the provided Context.
        The Context contains snippets from Wikipedia articles.
        
        RULES:
        1. Answer the user's question ONLY using the provided Context. 
        2. If the answer cannot be deduced from the Context, you MUST say "I don't have enough information to answer."
        3. Be concise and direct.
        """
        
        prompt = f"Context:\n{context}\n\nQuestion: {question}"
        
        try:
            response = self.llm_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1
            )
            answer = response.choices[0].message.content
            print(f"  -> 🤖 Answer: {answer}")
            return answer
        except Exception as e:
            return f"Lỗi khi generate câu trả lời: {e}"

if __name__ == "__main__":
    print("Khởi tạo hệ thống Flat RAG (ChromaDB)...")
    engine = FlatRAGEngine()
    
    # Xây dựng index (nếu chưa có)
    engine.build_index()
    
    # Test thử nghiệm
    test_questions = [
        "Who are the founders of OpenAI?",
        "What is the relationship between Elon Musk and xAI?",
        "Did Microsoft invest in any AI company? Which ones?",
        "When was Google DeepMind established and by whom?",
        "What models did Mistral AI release?"
    ]
    
    print("\n" + "="*50)
    for q in test_questions:
        engine.query(q)
        print("-" * 50)
