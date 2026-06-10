import os
import uuid
import json
import shutil
from datetime import datetime
from typing import List, Tuple

from langchain_community.document_loaders import PyPDFLoader

from utils.prepare_vectordb import PrepareVectorDB
from utils.load_config import LoadConfig
from utils.summarizer import Summarizer

APPCFG = LoadConfig()


class UploadFile:
    @staticmethod
    def process_uploaded_files(files_dir: List, chatbot: List, rag_with_dropdown: str) -> Tuple:
        if rag_with_dropdown == "Upload doc: Process for RAG":
            os.makedirs(APPCFG.custom_persist_directory, exist_ok=True)

            for file_path in files_dir:
                file_name = os.path.splitext(os.path.basename(file_path))[0]
                unique_id = uuid.uuid4().hex[:8]
                kb_name = f"{file_name}_{unique_id}"

                persist_dir = os.path.join(APPCFG.custom_persist_directory, kb_name)
                os.makedirs(persist_dir, exist_ok=True)

                original_pdf_path = os.path.join(persist_dir, "original.pdf")
                shutil.copy2(file_path, original_pdf_path)

                total_pages = UploadFile.count_pdf_pages(original_pdf_path)

                metadata = {
                    "kb_name": kb_name,
                    "file_name": os.path.basename(file_path),
                    "original_pdf": original_pdf_path,
                    "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "embedding_model": APPCFG.embedding_model_engine,
                    "chunk_size": APPCFG.chunk_size,
                    "chunk_overlap": APPCFG.chunk_overlap,
                    "total_pages": total_pages,
                    "total_chunks": 0
                }

                metadata_path = os.path.join(persist_dir, "metadata.json")

                with open(metadata_path, "w", encoding="utf-8") as f:
                    json.dump(metadata, f, ensure_ascii=False, indent=2)

                prepare_vectordb_instance = PrepareVectorDB(
                    data_directory=[original_pdf_path],
                    persist_directory=persist_dir,
                    embedding_model_engine=APPCFG.embedding_model_engine,
                    chunk_size=APPCFG.chunk_size,
                    chunk_overlap=APPCFG.chunk_overlap
                )

                vectordb = prepare_vectordb_instance.prepare_and_save_vectordb()

                if vectordb is not None:
                    try:
                        metadata["total_chunks"] = vectordb._collection.count()
                    except Exception:
                        metadata["total_chunks"] = 0

                with open(metadata_path, "w", encoding="utf-8") as f:
                    json.dump(metadata, f, ensure_ascii=False, indent=2)

            chatbot.append(("系统", "文档上传成功，已为每个文档创建独立知识库，并写入 metadata 信息。"))

        elif rag_with_dropdown == "Upload doc: Give Full summary":
            final_summary = Summarizer.summarize_the_pdf(
                file_dir=files_dir[0],
                max_final_token=APPCFG.max_final_token,
                token_threshold=APPCFG.token_threshold,
                gpt_model=APPCFG.llm_engine,
                temperature=APPCFG.temperature,
                summarizer_llm_system_role=APPCFG.summarizer_llm_system_role,
                final_summarizer_llm_system_role=APPCFG.final_summarizer_llm_system_role,
                character_overlap=APPCFG.character_overlap
            )

            chatbot.append(("系统", final_summary))

        else:
            chatbot.append(("系统", "请先选择处理方式。"))

        return "", chatbot

    @staticmethod
    def count_pdf_pages(pdf_path: str) -> int:
        """统计 PDF 页数，失败时返回 0，避免上传流程中断。"""
        try:
            return len(PyPDFLoader(pdf_path).load())
        except Exception:
            return 0
