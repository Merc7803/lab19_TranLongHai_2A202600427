import json
import os
import re
from dotenv import load_dotenv
from neo4j import GraphDatabase

def sanitize_predicate(predicate):
    """
    Làm sạch tên relationship type cho Neo4j.
    Neo4j relationship type không nên chứa ký tự đặc biệt hoặc khoảng trắng.
    """
    pred = str(predicate).strip()
    # Thay thế các ký tự không phải chữ/số thành dấu gạch dưới
    pred = re.sub(r'[^a-zA-Z0-9]', '_', pred)
    # Loại bỏ dấu _ liên tiếp
    pred = re.sub(r'_+', '_', pred)
    # Xóa dấu _ ở đầu/cuối
    pred = pred.strip('_')
    # Chuyển thành in hoa theo chuẩn Neo4j
    return pred.upper()

def main():
    # Load thông tin kết nối từ .env
    load_dotenv()
    uri = os.getenv("NEO4J_URI")
    user = os.getenv("NEO4J_USERNAME")
    password = os.getenv("NEO4J_PASSWORD")

    if not all([uri, user, password]):
        print("Lỗi: Thiếu thông tin kết nối Neo4j (NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD) trong file .env")
        return

    print("Đang kết nối đến Neo4j AuraDB...")
    try:
        # Cấu hình driver Neo4j
        driver = GraphDatabase.driver(uri, auth=(user, password))
        driver.verify_connectivity()
        print("Kết nối thành công!\n")
    except Exception as e:
        print(f"Lỗi kết nối Neo4j: {e}")
        return

    # Đọc dữ liệu từ file JSON
    print("Đang tải dữ liệu từ triples.json...")
    try:
        with open("triples.json", "r", encoding="utf-8") as f:
            triples = json.load(f)
    except FileNotFoundError:
        print("Lỗi: Không tìm thấy triples.json. Hãy đảm bảo Bước 2 đã chạy xong.")
        return

    print(f"Bắt đầu quá trình đẩy {len(triples)} triples lên đồ thị...\n")
    
    # Định nghĩa logic thực thi cypher query
    def create_triple(tx, subject, predicate, obj, source):
        rel_type = sanitize_predicate(predicate)
        if not rel_type: 
            return # Bỏ qua nếu predicate rỗng
            
        # Cypher Query:
        # Sử dụng id: toLower() để merge không phân biệt hoa thường (ví dụ: 'OpenAI' và 'openai' là một)
        query = f"""
        MERGE (s:Entity {{id: toLower($subject)}})
        ON CREATE SET s.name = $subject, s.source = $source
        MERGE (o:Entity {{id: toLower($object)}})
        ON CREATE SET o.name = $object
        MERGE (s)-[r:`{rel_type}`]->(o)
        """
        tx.run(query, subject=subject, object=obj, source=source)

    # Khởi tạo session và ghi dữ liệu
    with driver.session() as session:
        # Tùy chọn: Xóa sạch dữ liệu cũ để tránh trùng lặp khi chạy lại script nhiều lần
        print("Đang xóa dữ liệu đồ thị cũ (nếu có)...")
        session.run("MATCH (n) DETACH DELETE n")
        print("Đã xóa xong dữ liệu cũ.\n")
        
        count = 0
        for t in triples:
            session.execute_write(
                create_triple, 
                t.get("subject", ""), 
                t.get("predicate", ""), 
                t.get("object", ""), 
                t.get("source", "Unknown")
            )
            count += 1
            if count % 100 == 0 or count == len(triples):
                print(f"Đã xử lý {count}/{len(triples)} triples...")
                
    print("\nHOÀN THÀNH!")
    print(f"=> Đã xây dựng thành công Knowledge Graph với {len(triples)} mối quan hệ.")
    print("=====================================================================")
    print("MẸO: Hãy mở Neo4j Workspace trên web, vào mục 'Query' và chạy thử:")
    print("MATCH (n)-[r]->(m) RETURN n,r,m LIMIT 100")
    print("=====================================================================")
    
    driver.close()

if __name__ == "__main__":
    main()
