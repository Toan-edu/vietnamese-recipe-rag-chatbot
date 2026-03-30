import os
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import json
from datetime import datetime

def parse_recipe_to_chunks(text: str, filename: str) -> list[Document]:
    """
    Parse công thức theo từng phần (Tên món, Nguyên liệu, Cách làm, Mẹo...) 
    rồi tạo Document + metadata cho từng phần.
    """
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    
    sections = {}
    current_section = "Tên món"
    recipe_name = "Không xác định"
    
    headers = ["Tên món", "Tên khác", "Nguyên liệu", "Cách làm", "Mẹo", "Thưởng thức"]
    
    for line in lines:
        # Phát hiện header (có dấu :)
        if any(line.startswith(h + ":") or line.startswith(h) for h in headers):
            # Lấy tên section
            if ":" in line:
                current_section = line.split(":", 1)[0].strip()
                content = line.split(":", 1)[1].strip()
            else:
                current_section = line.strip()
                content = ""
            
            # Lưu tên món
            if current_section in ["Tên món", "Tên khác"] and content:
                recipe_name = content
            
            sections[current_section] = content
        else:
            # Tiếp tục thêm nội dung vào section hiện tại
            if current_section not in sections:
                sections[current_section] = ""
            sections[current_section] += "\n" + line if sections[current_section] else line
    
    # Tạo Document cho từng section
    docs = []
    for section_name, section_text in sections.items():
        if not section_text.strip():
            continue
            
        full_content = f"{section_name}:\n{section_text}"
        
        doc = Document(
            page_content=full_content,
            metadata={
                "source": filename,
                "recipe_name": recipe_name,
                "section": section_name,
                "filename": filename,
                "chunk_type": "section",          # sau này dễ filter
                "ingested_at": datetime.now().isoformat()
            }
        )
        docs.append(doc)
    
    return docs


def main():
    data_dir = "data/recipes"
    all_chunks = []
    
    print("🔄 Đang đọc và chunking 63 công thức...\n")
    
    for filename in os.listdir(data_dir):
        if not filename.endswith(".txt"):
            continue
            
        filepath = os.path.join(data_dir, filename)
        
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()
        
        chunks = parse_recipe_to_chunks(text, filename)
        all_chunks.extend(chunks)
        
        print(f"✅ {filename} → {len(chunks)} chunk(s) | Recipe: {chunks[0].metadata['recipe_name']}")
    
    # Nếu có section nào quá dài cắt nhỏ thêm
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,     
        chunk_overlap=100,
        separators=["\n\n", "\n", "。", "!", "?", " ", ""]
    )
    
    final_chunks = text_splitter.split_documents(all_chunks)
    
    print("\n" + "="*60)
    print(f"🎉 HOÀN THÀNH CHUNKING!")
    print(f"   Tổng số chunk: {len(final_chunks)}")
    print(f"   Ví dụ chunk đầu tiên:")
    print(f"   Recipe : {final_chunks[0].metadata['recipe_name']}")
    print(f"   Section: {final_chunks[0].metadata['section']}")
    print(f"   Source : {final_chunks[0].metadata['source']}")
    print("="*60)
    
    # Lưu chunk ra file để kiểm tra
    os.makedirs("vector_db", exist_ok=True)
    with open("vector_db/chunks_preview.json", "w", encoding="utf-8") as f:
        json.dump([{
            "content": doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content,
            "metadata": doc.metadata
        } for doc in final_chunks[:10]], f, ensure_ascii=False, indent=2)
    
    print("💾 Đã lưu 10 chunk đầu tiên vào vector_db/chunks_preview.json để bạn xem")
    print("📂 Bạn có thể tiếp tục bước 3: Embedding + Vector Database ngay bây giờ!")
    
    return final_chunks


if __name__ == "__main__":
    chunks = main()
   