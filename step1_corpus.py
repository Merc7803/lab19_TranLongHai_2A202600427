import json
import wikipedia
import os

def main():
    # 10 công ty AI / Tech có liên quan đến nhau
    companies = [
        "OpenAI",
        "Google DeepMind",
        "Anthropic",
        "Microsoft",
        "Meta Platforms",
        "Apple Inc.",
        "Nvidia",
        "Tesla, Inc.",
        "xAI (company)",
        "Mistral AI"
    ]

    corpus = []
    print("BẮT ĐẦU TẢI DỮ LIỆU TỪ WIKIPEDIA...\n")
    for company in companies:
        print(f"Đang tải bài viết về: {company}")
        try:
            # Lấy nội dung trang Wikipedia
            page = wikipedia.page(company, auto_suggest=False)
            text = page.content
            
            # Lưu toàn bộ văn bản của bài viết
            corpus.append({
                "source": company,
                "text": text
            })
        except wikipedia.exceptions.DisambiguationError as e:
            print(f"Disambiguation error cho {company}: {e.options}")
        except wikipedia.exceptions.PageError:
            print(f"Không tìm thấy trang cho {company}")
        except Exception as e:
            print(f"Lỗi khi tải {company}: {e}")

    print(f"\n=> Tổng số bài viết thu thập được: {len(corpus)}")
    
    # Lưu vào file JSON
    output_file = 'corpus.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(corpus, f, ensure_ascii=False, indent=2)

    print(f"=> Đã lưu corpus vào file: {os.path.abspath(output_file)}")

if __name__ == "__main__":
    main()
