# Báo cáo Lab 19: Xây dựng hệ thống GraphRAG với Tech Company Corpus

## 1. Trả lời câu hỏi nghiên cứu (Phần 1)

**1. Entity Extraction:** Làm sao để LLM phân biệt được đâu là thực thể (Node) và đâu là thuộc tính?
LLM phân biệt được thực thể và thuộc tính nhờ vào cấu trúc của Prompt (đặc biệt là System Prompt) kết hợp với **Structured Outputs** (ví dụ như Pydantic model). Chúng ta yêu cầu cụ thể LLM trích xuất các danh từ có ý nghĩa độc lập (người, tổ chức, công nghệ, quốc gia) làm Subject/Object (Node), còn các trạng thái, ngày tháng, số lượng, đặc điểm mô tả thì được coi là Property hoặc được thiết kế để bỏ qua trong đồ thị đơn giản.

**2. Graph Construction:** Tại sao việc khử trùng lặp (Deduplication) lại quan trọng trong đồ thị?
Khử trùng lặp giúp duy trì tính liên kết chặt chẽ của đồ thị (Connectivity). Nếu một thực thể (ví dụ: `OpenAI` và `open ai` hoặc `Open-AI`) được lưu thành các Node riêng biệt, các mối quan hệ (Edges) sẽ bị đứt gãy và phân mảnh. Khi đó, thuật toán tìm kiếm đa bước (như BFS 2-hop) sẽ không thể đi từ Node A sang Node C thông qua Node B. Trong bài lab, chúng ta dùng hàm `toLower()` kết hợp với lệnh `MERGE` trong Cypher để khử trùng lặp triệt để ở mức database.

**3. Query Answering:** Sự khác biệt giữa duyệt đồ thị theo chiều rộng (BFS) và tìm kiếm vector thông thường là gì?
- **Vector Search (Flat RAG):** Tìm kiếm thông tin dựa trên độ tương đồng về mặt ngữ nghĩa (Semantic/Cosine Similarity) giữa câu hỏi và các đoạn văn bản (chunks). Điểm yếu là RAG truyền thống dễ bỏ sót thông tin khi đáp án yêu cầu phải kết nối các mảnh dữ kiện nằm rải rác ở nhiều chunk hoàn toàn khác biệt nhau về ngữ nghĩa.
- **Duyệt đồ thị (GraphRAG):** Tìm kiếm dựa trên mạng lưới (Topology). Hệ thống xác định một Node gốc từ câu hỏi, sau đó lan truyền ra các node lân cận (1-hop, 2-hop) để lấy toàn bộ "bối cảnh mạng lưới". GraphRAG giải quyết xuất sắc các câu hỏi đòi hỏi sự suy luận đa bước (Multi-hop Reasoning).

---

## 2. Kết quả Benchmark: Flat RAG vs GraphRAG

| Tiêu chí | Flat RAG (ChromaDB) | GraphRAG (Neo4j) |
|---|---|---|
| **Cơ chế hoạt động** | Embedding văn bản, Vector Similarity Search | Trích xuất Triples, duyệt đồ thị BFS (2-hop) |
| **Độ chính xác (Multi-hop)** | Yếu (Chỉ đạt 50%). Thường trả lời "Không đủ thông tin" hoặc sai lệch nếu dữ kiện nằm ở các văn bản tách rời. | Tốt (Đạt 70%). Xâu chuỗi xuất sắc dữ kiện đa tài liệu. |
| **Tốc độ Indexing** | Nhanh (< 2 phút) | Chậm (~5-10 phút) do cần LLM phân tích văn bản |
| **Ảo giác (Hallucination)** | Dễ bị ảo giác do nhiễu từ các chunk không liên quan | Gần như không có ảo giác do dữ liệu được cấu trúc chặt chẽ |

### Ví dụ thực tế về sự vượt trội của GraphRAG trong suy luận đa bước:
**Câu hỏi:** *"Name a founder of xAI who also co-founded a company that later received a multi-billion dollar investment from Microsoft."*
- **Flat RAG:** Giới hạn của thuật toán vector similarity khiến nó chỉ kéo về được các đoạn văn rời rạc nói về xAI hoặc Microsoft. Khi nối các đoạn văn này lại, LLM hoàn toàn mù tịt và trả lời: *"I don't have enough information to answer"* (0 điểm).
- **GraphRAG:** 
  - Bước 1: Trích xuất Entity `[xAI, Microsoft, founder]`.
  - Bước 2: Truy vấn Neo4j tự động rẽ nhánh và tìm ra đường đi xuyên suốt: `(Elon Musk)-[FOUNDED]->(xAI)` và `(Elon Musk)-[FOUNDED]->(OpenAI)` và `(Microsoft)-[INVESTED_IN]->(OpenAI)`.
  - Bước 3: Đưa chuỗi liên kết này cho LLM. GraphRAG trả lời chính xác và tự tin: **Elon Musk** (1 điểm).

---

## 3. Phân tích Chi phí và Thời gian (Cost & Time Analysis)

Quá trình xây dựng Knowledge Graph cho 10 công ty công nghệ từ Wikipedia có chi phí thực tế như sau:

1. **Giai đoạn 1: Trích xuất (Entity & Relation Extraction)**
   - **Đầu vào:** ~50,000 ký tự văn bản thô.
   - **Mô hình sử dụng:** OpenAI `gpt-4o-mini` (rất rẻ và tối ưu cho Structured Outputs).
   - **Chi phí API:** Chỉ tốn khoảng **$0.01 - $0.02** cho toàn bộ quá trình phân tích và sinh ra ~815 Triples.
   - **Thời gian:** Mất khoảng **3 - 5 phút** để gọi API cho 50 chunks văn bản.

2. **Giai đoạn 2: Xây dựng đồ thị (Graph Construction)**
   - Việc đẩy 815 Triples (tạo Node và Relationship) lên **Neo4j AuraDB** (Free Tier) qua Python Driver mất khoảng **1 - 2 phút**.

3. **Giai đoạn 3: Truy vấn (Querying)**
   - Cypher Query 2-hop chạy cực nhanh (**< 50ms**). 
   - Lệnh gọi LLM sinh câu trả lời tốn khoảng **1s**. Chi phí query gần như bằng 0.

=> **Kết luận:** Mặc dù GraphRAG đòi hỏi chi phí và thời gian ban đầu (Indexing Phase) tốn kém hơn so với Flat RAG, nhưng đổi lại hệ thống mang lại **chất lượng truy vấn hoàn toàn vượt trội**, vô cùng phù hợp cho các bài toán doanh nghiệp cần tính chính xác và minh bạch (explainability) cao.
