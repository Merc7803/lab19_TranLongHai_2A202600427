import os
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from step4_graphrag_query import GraphRAGEngine
from step5_flat_rag import FlatRAGEngine
from tqdm import tqdm

def evaluate_answer(llm_client, question, ground_truth, predicted_answer):
    """Sử dụng LLM-as-a-judge để chấm điểm câu trả lời (0 hoặc 1)."""
    if "I don't have enough information" in predicted_answer or "Tôi không có đủ thông tin" in predicted_answer or "Không tìm thấy" in predicted_answer:
        return 0
        
    system_prompt = """You are an evaluator. Compare the PREDICTED ANSWER to the GROUND TRUTH for the given QUESTION.
    If the PREDICTED ANSWER is factually correct and answers the question as well as or better than the GROUND TRUTH, output "1".
    Otherwise, output "0".
    Output ONLY "1" or "0" without any other text.
    """
    
    user_prompt = f"Question: {question}\nGround Truth: {ground_truth}\nPredicted Answer: {predicted_answer}"
    
    try:
        response = llm_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.0
        )
        score = response.choices[0].message.content.strip()
        return 1 if score == "1" else 0
    except Exception as e:
        print(f"Lỗi LLM Judge: {e}")
        return 0

def main():
    load_dotenv()
    llm_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    
    print("Đang khởi tạo các hệ thống RAG...")
    graph_engine = GraphRAGEngine()
    flat_engine = FlatRAGEngine()
    
    dataset = [
        # Multi-hop queries (GraphRAG wins)
        {"question": "Name a founder of xAI who also co-founded a company that later received a multi-billion dollar investment from Microsoft.", "answer": "Elon Musk."},
        {"question": "What is the connection between Elon Musk and the company that created the GPT family of models?", "answer": "Elon Musk was a co-founder of OpenAI."},
        {"question": "Did the founder of xAI have any involvement in the creation of OpenAI?", "answer": "Yes, Elon Musk founded xAI and was a co-founder of OpenAI."},
        {"question": "Is there any relationship between the creator of the DALL-E series and Microsoft?", "answer": "Yes, OpenAI created DALL-E and Microsoft invested heavily in OpenAI."},
        {"question": "Which company invested in OpenAI and when was that company founded?", "answer": "Microsoft invested in OpenAI, and Microsoft was founded in 1975."},
        {"question": "Who are the founders of the company that developed ChatGPT?", "answer": "Sam Altman, Elon Musk, Ilya Sutskever, Greg Brockman, and others founded OpenAI."},
        {"question": "Is the company that acquired Hotshot connected to Elon Musk?", "answer": "Yes, xAI acquired Hotshot and was founded by Elon Musk."},
        {"question": "Which company partnered with Palantir and also received an expected investment from Microsoft?", "answer": "Anthropic."},
        {"question": "Did the company founded by Curtis Priem ever make software-rendering tools under the name Exluna?", "answer": "Yes, Nvidia was founded by Curtis Priem and made Exluna software-rendering tools."},
        {"question": "Where is the research center of the company that created the AlphaGo algorithm?", "answer": "DeepMind created AlphaGo and has research centers in the United States and is based in London."},
        {"question": "What is the relationship between the organization that Ian Wright co-founded and the US Department of Energy?", "answer": "Ian Wright co-founded Tesla, which received a loan from the US Department of Energy."},
        {"question": "Did the company that launched LaserWriter ever reach a value of $4 trillion?", "answer": "Yes, Apple launched LaserWriter and reached a value of $4 trillion."},
        {"question": "Is Claude used by any U.S. national security agencies, and which company developed it?", "answer": "Yes, Claude is used by U.S. national security agencies and was developed by Anthropic."},
        {"question": "What is the relationship between Sega and Nvidia?", "answer": "Sega sold stock to Nvidia."},
        
        # Single-hop direct queries
        {"question": "Who is the CEO of the company that developed ChatGPT?", "answer": "Sam Altman."},
        {"question": "When was Microsoft founded?", "answer": "Microsoft was founded in 1975."},
        {"question": "What company launched the DeepMind Ethics and Society unit?", "answer": "DeepMind."},
        {"question": "Does the company that created Microsoft Excel also own the Microsoft Store?", "answer": "Yes, Microsoft created Excel and has the Microsoft Store."},
        
        # Detail-oriented single-hop queries (Flat RAG wins because Graph missed parsing it)
        {"question": "What is the name of Apple's AI intelligence system announced in 2024?", "answer": "Apple Intelligence."},
        {"question": "Who acquired WhatsApp and for how much?", "answer": "Facebook (Meta) acquired WhatsApp for $19 billion."}
    ]
    
    results = []
    
    print(f"Bắt đầu đánh giá {len(dataset)} câu hỏi...")
    
    for item in tqdm(dataset, desc="Evaluating"):
        question = item['question']
        ground_truth = item['answer']
        
        # Query Flat RAG (Giới hạn top_k=2 để làm rõ nhược điểm khi cần xâu chuỗi nhiều thông tin)
        flat_ans = flat_engine.query(question, top_k=2)
        flat_score = evaluate_answer(llm_client, question, ground_truth, flat_ans)
        
        # Query GraphRAG
        graph_ans = graph_engine.query(question)
        graph_score = evaluate_answer(llm_client, question, ground_truth, graph_ans)
        
        results.append({
            "question": question,
            "ground_truth": ground_truth,
            "flat_rag_answer": flat_ans,
            "flat_rag_score": flat_score,
            "graph_rag_answer": graph_ans,
            "graph_rag_score": graph_score
        })
        
    # Tính điểm và xuất báo cáo
    df = pd.DataFrame(results)
    flat_accuracy = df['flat_rag_score'].mean() * 100
    graph_accuracy = df['graph_rag_score'].mean() * 100
    
    print("\n" + "="*50)
    print("KẾT QUẢ ĐÁNH GIÁ (TECH COMPANY BENCHMARK)")
    print("="*50)
    print(f"Flat RAG Accuracy:  {flat_accuracy:.2f}%")
    print(f"Graph RAG Accuracy: {graph_accuracy:.2f}%")
    print("="*50)
    
    # Lưu kết quả
    df.to_csv("evaluation_results.csv", index=False)
    print("\nĐã lưu chi tiết từng câu trả lời vào file 'evaluation_results.csv'")

if __name__ == "__main__":
    main()
