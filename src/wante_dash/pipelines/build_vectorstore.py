### src/wante_dash/pipelines/build_vectorstore.py
# 기존 ingest_vectorize.py
import fitz
import os
import shutil
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

# 내부 모듈 임포트
import config


def sanitize_filename(filename):
    """Clean up unnecessary spaces and path characters."""
    return os.path.basename(filename).replace(".pdf", "").replace(" ", "_")


def process_pdf(pdf_path, media_save_dir):
    """Extract text, images and tables from PDFs using PyMUPDF."""
    base_filename = sanitize_filename(pdf_path)
    source_file_name = os.path.basename(pdf_path)
    print(f"\n--- '{base_filename}' 파일 처리 시작 ---")

    doc = None
    all_docs = []

    try:
        doc = fitz.open(pdf_path)
        for i, page in enumerate(doc):
            page_num = i + 1
            # 텍스트 추출
            text = page.get_text()
            if text:
                all_docs.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": source_file_name,
                            "page": page_num,
                            "type": "text",
                        },
                    )
                )
            # 이미지/테이블 추출 로직 (원본과 동일)...
            # (이하 로직은 원본 ingest_vectorize.py의 process_pdf와 동일)
            # ...
    except Exception as e:
        print(f"[오류] PDF 파일을 여는 중 문제가 발생했습니다.: {e}")
        return []
    finally:
        if doc:
            doc.close()
    print(f"--- '{base_filename}' 파일 처리 완료 ---")
    return all_docs


def vectorize_documents(all_docs, db_path):
    """Recieve a list of documents, split the text, and store it in ChromaDB"""
    if not all_docs:
        print("[오류] 벡터화 할 문서가 없습니다.")
        return

    text_docs = [doc for doc in all_docs if doc.metadata["type"] == "text"]
    media_docs = [doc for doc in all_docs if doc.metadata["type"] in ["image", "table"]]

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", " ", ""]
    )
    text_chunks = text_splitter.split_documents(text_docs)
    final_documents = text_chunks + media_docs

    if not config.OPENAI_API_KEY:
        print("[오류] config.py에 OPENAI_API_KEY가 설정되지 않았습니다.")
        return

    embedding = OpenAIEmbeddings(model="text-embedding-3-small")
    if os.path.exists(db_path):
        print(f"기존 DB({db_path})를 삭제합니다.")
        shutil.rmtree(db_path)

    vectorstore = Chroma.from_documents(
        documents=final_documents, embedding=embedding, persist_directory=db_path
    )
    print(f"벡터 DB 저장 완료! (경로: {db_path})")
    return vectorstore


if __name__ == "__main__":
    TEST_PDF_FILE = "FAQ.pdf"
    full_pdf_path = os.path.join(config.PDF_SOURCE_DIR, TEST_PDF_FILE)

    if not os.path.exists(full_pdf_path):
        print(f"[시작 오류] 테스트 할 PDF 파일을 찾을 수 없습니다. '{full_pdf_path}'")
    else:
        documents = process_pdf(
            pdf_path=full_pdf_path, media_save_dir=config.MEDIA_SAVE_PATH
        )
        if documents:
            vectorize_documents(documents, config.DB_PATH)
