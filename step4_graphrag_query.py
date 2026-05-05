import os
import json
from dotenv import load_dotenv
from openai import OpenAI
from neo4j import GraphDatabase
from pydantic import BaseModel
from typing import List

# Cấu trúc để parse entities từ câu hỏi bằng Structured Outputs
class QuestionEntities(BaseModel):
    entities: List[str]

class GraphRAGEngine:
    def __init__(self):
        load_dotenv()
        self.api_key = os.getenv("OPENAI_API_KEY")
        self.neo4j_uri = os.getenv("NEO4J_URI")
        self.neo4j_user = os.getenv("NEO4J_USERNAME")
        self.neo4j_password = os.getenv("NEO4J_PASSWORD")
        
        if not all([self.api_key, self.neo4j_uri, self.neo4j_user, self.neo4j_password]):
            print("Lỗi: Thiếu thông tin cấu hình trong .env")
            
        self.llm_client = OpenAI(api_key=self.api_key)
        self.driver = GraphDatabase.driver(self.neo4j_uri, auth=(self.neo4j_user, self.neo4j_password))

    def extract_entities_from_question(self, question: str) -> List[str]:
        """Bước 1: Sử dụng LLM để trích xuất danh sách các thực thể chính từ câu hỏi."""
        system_prompt = """
        You are an entity extractor. 
        Extract the main entities (e.g. companies, people, products, technologies, concepts) from the user's question. 
        Return ONLY a JSON list of strings representing the entities. Keep them concise.
        """
        
        try:
            completion = self.llm_client.beta.chat.completions.parse(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": question}
                ],
                response_format=QuestionEntities,
                temperature=0.0
            )
            return completion.choices[0].message.parsed.entities
        except Exception as e:
            print(f"Lỗi khi trích xuất entities từ câu hỏi: {e}")
            return []

    def get_subgraph_context(self, entities: List[str], max_hops=2) -> str:
        """Bước 2: Truy vấn Neo4j lấy 2-hop subgraph xung quanh các entities và textualize."""
        context_sentences = set()
        
        with self.driver.session() as session:
            for entity in entities:
                # Cypher query để lấy 1-hop và 2-hop relationships
                # Chúng ta dùng CONTAINS để tìm kiếm linh hoạt hơn
                query = """
                // Lấy các quan hệ 1-hop
                MATCH (s:Entity)-[r]-(m:Entity)
                WHERE toLower(s.name) CONTAINS toLower($entity)
                WITH s, r, m
                RETURN s.name AS sub, type(r) AS pred, m.name AS obj
                
                UNION
                
                // Lấy các quan hệ 2-hop
                MATCH (s:Entity)-[r1]-(m:Entity)-[r2]-(o:Entity)
                WHERE toLower(s.name) CONTAINS toLower($entity)
                RETURN m.name AS sub, type(r2) AS pred, o.name AS obj
                
                LIMIT 100
                """
                
                try:
                    results = session.run(query, entity=entity)
                    for record in results:
                        sub = record["sub"]
                        pred = record["pred"]
                        obj = record["obj"]
                        
                        # Textualization: Chuyển triple (sub, pred, obj) thành câu tiếng Anh/Việt
                        # Ví dụ: "OpenAI FOUNDED_BY Sam Altman" -> "OpenAI founded by Sam Altman."
                        readable_pred = pred.replace('_', ' ').lower()
                        sentence = f"{sub} {readable_pred} {obj}."
                        context_sentences.add(sentence)
                except Exception as e:
                    print(f"Lỗi khi query đồ thị cho entity '{entity}': {e}")
                    
        return " ".join(context_sentences)

    def generate_answer(self, question: str, context: str) -> str:
        """Bước 3: Dựa vào context (subgraph text), gọi LLM trả lời câu hỏi."""
        system_prompt = """
        You are a highly capable AI assistant answering questions based on a Knowledge Graph.
        You are provided with a 'Context' which contains relationships extracted directly from the graph.
        
        RULES:
        1. Answer the user's question ONLY using the provided Context. 
        2. If the answer cannot be deduced from the Context, you MUST say "I don't have enough information to answer."
        3. Be concise and direct.
        """
        
        prompt = f"Context from Knowledge Graph:\n{context}\n\nQuestion: {question}"
        
        try:
            response = self.llm_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Lỗi khi generate câu trả lời: {e}"

    def query(self, question: str):
        """Hàm chính thực thi toàn bộ pipeline GraphRAG."""
        print(f"\n[GraphRAG] Question: '{question}'")
        
        # 1. Extract entities
        entities = self.extract_entities_from_question(question)
        print(f"  -> 🔍 Extracted Entities: {entities}")
        if not entities:
            return "Không tìm thấy thực thể nào trong câu hỏi."
            
        # 2. Retrieve Graph Context
        context = self.get_subgraph_context(entities)
        print(f"  -> 🕸️ Graph Context Length: {len(context)} characters ({len(context.split('.'))} triples found)")
        if not context:
            print("  -> ⚠️ No relevant context found in Graph")
            
        # 3. Generate Answer
        answer = self.generate_answer(question, context)
        print(f"  -> 🤖 Answer: {answer}")
        
        return answer

    def close(self):
        self.driver.close()

if __name__ == "__main__":
    print("Khởi tạo GraphRAG Engine...")
    engine = GraphRAGEngine()
    
    # Chạy thử một vài câu hỏi để test pipeline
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
        
    engine.close()
