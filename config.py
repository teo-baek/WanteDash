### config.py
import os
from dotenv import load_dotenv

# .env 파일 로드
load_dotenv()

# API 키
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
DISCORD_TOKEN = os.getenv("DISCORD_TOKEN")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# 기본 경로
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 데이터 및 자산 경로
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "vectorstore/chromadb_rag")
CACHE_DB_PATH = os.path.join(DATA_DIR, "vectorstore/chromadb_cache")
LOG_DB_PATH = os.path.join(DATA_DIR, "chat_logs.db")
CONVERSATION_DB_PATH = os.path.join(DATA_DIR, "conversations.db")

MEDIA_SAVE_PATH = os.path.join(BASE_DIR, "media_assets")
REPORT_SAVE_PATH = os.path.join(BASE_DIR, "reports")
PDF_SOURCE_DIR = os.path.join(BASE_DIR, "source_documents")

# 필요한 폴더 생성
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
os.makedirs(os.path.dirname(CACHE_DB_PATH), exist_ok=True)
os.makedirs(MEDIA_SAVE_PATH, exist_ok=True)
os.makedirs(REPORT_SAVE_PATH, exist_ok=True)
os.makedirs(PDF_SOURCE_DIR, exist_ok=True)
