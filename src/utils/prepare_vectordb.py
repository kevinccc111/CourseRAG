import os
import re
from typing import List

from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings


class PrepareVectorDB:
    """
    准备并保存 Chroma 向量库。

    当前项目架构：
    - Ollama
    - Qwen2.5:7B
    - bge-m3 / nomic-embed-text
    - Chroma

    这里重点优化中文教材 / 课程资料场景：
    1. 更小的 chunk_size
    2. 更合理的 chunk_overlap
    3. 更适合中文段落和章节的 separators
    4. 为 chunk 写入 metadata，方便来源展示
    """

    def __init__(
        self,
        data_directory: str,
        persist_directory: str,
        embedding_model_engine: str,
        chunk_size: int,
        chunk_overlap: int
    ) -> None:

        self.embedding_model_engine = embedding_model_engine

        self.chunk_size = self.normalize_chunk_size(chunk_size)
        self.chunk_overlap = self.normalize_chunk_overlap(
            chunk_overlap=chunk_overlap,
            chunk_size=self.chunk_size
        )

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=[
                "\n\n第",
                "\n第",
                "\n\n",
                "\n",
                "。",
                "！",
                "？",
                "；",
                "：",
                "，",
                " ",
                ""
            ]
        )

        self.data_directory = data_directory
        self.persist_directory = persist_directory

        self.embedding = OllamaEmbeddings(
            model=self.embedding_model_engine
        )

    @staticmethod
    def normalize_chunk_size(chunk_size: int) -> int:
        """
        中文课程资料推荐 chunk_size 约 300~500。
        如果配置过大，则自动使用 500。
        """

        try:
            chunk_size = int(chunk_size)
        except Exception:
            return 500

        if chunk_size <= 0:
            return 500

        if chunk_size > 800:
            return 500

        return chunk_size

    @staticmethod
    def normalize_chunk_overlap(chunk_overlap: int, chunk_size: int) -> int:
        """
        中文课程资料推荐 overlap 约 80~100。
        overlap 不应超过 chunk_size 的一半。
        """

        try:
            chunk_overlap = int(chunk_overlap)
        except Exception:
            return 100

        if chunk_overlap <= 0:
            return 80

        max_allowed = max(50, int(chunk_size * 0.35))

        if chunk_overlap > max_allowed:
            return min(100, max_allowed)

        return chunk_overlap

    def __load_all_documents(self) -> List:
        """
        加载所有 PDF 文档。
        """

        doc_counter = 0
        docs = []

        if isinstance(self.data_directory, list):
            print("Loading the uploaded documents...")

            for doc_dir in self.data_directory:
                if not os.path.isfile(doc_dir):
                    continue

                if not doc_dir.lower().endswith(".pdf"):
                    continue

                docs.extend(PyPDFLoader(doc_dir).load())
                doc_counter += 1

        else:
            print("Loading documents manually...")

            if not os.path.exists(self.data_directory):
                print(f"Data directory does not exist: {self.data_directory}")
                return []

            document_list = os.listdir(self.data_directory)

            for doc_name in document_list:
                file_path = os.path.join(self.data_directory, doc_name)

                if not os.path.isfile(file_path):
                    continue

                if not doc_name.lower().endswith(".pdf"):
                    continue

                docs.extend(PyPDFLoader(file_path).load())
                doc_counter += 1

        print("Number of loaded documents:", doc_counter)
        print("Number of pages:", len(docs), "\n\n")

        return docs

    def __chunk_documents(self, docs: List) -> List:
        """
        切分文档，并补充 chunk metadata。
        """

        print("Chunking documents...")
        print(f"chunk_size={self.chunk_size}, chunk_overlap={self.chunk_overlap}")

        chunked_documents = self.text_splitter.split_documents(docs)

        total_chunks = len(chunked_documents)

        for index, doc in enumerate(chunked_documents, start=1):
            doc.metadata["chunk_index"] = index
            doc.metadata["total_chunks"] = total_chunks
            doc.metadata["section"] = self.extract_section_title(doc.page_content)

        print("Number of chunks:", total_chunks, "\n\n")

        return chunked_documents

    @staticmethod
    def extract_section_title(text: str) -> str:
        """
        尝试从 chunk 中提取章节标题。

        适配：
        - 第7章
        - 第 7 章
        - 3.4.3 神经网络的实现
        - 1.2 卷积神经网络
        - 一、绪论
        """

        if not text:
            return "未识别"

        lines = [line.strip() for line in text.splitlines() if line.strip()]

        section_patterns = [
            r"^第\s*\d+\s*[章节篇]\s*.*",
            r"^\d+(\.\d+){1,4}\s+.+",
            r"^[一二三四五六七八九十]+[、.．]\s*.+"
        ]

        for line in lines[:10]:
            clean_line = re.sub(r"\s+", " ", line).strip()

            for pattern in section_patterns:
                if re.match(pattern, clean_line):
                    return clean_line[:80]

        return "未识别"

    def prepare_and_save_vectordb(self):
        """
        加载、切分、Embedding，并保存 Chroma 向量库。
        """

        docs = self.__load_all_documents()

        if not docs:
            print("No valid PDF documents found.")
            return None

        chunked_documents = self.__chunk_documents(docs)

        print("Preparing vectordb...")
        print(f"Embedding model: {self.embedding_model_engine}")

        vectordb = Chroma.from_documents(
            documents=chunked_documents,
            embedding=self.embedding,
            persist_directory=self.persist_directory
        )

        print("VectorDB is created and saved.")
        print(
            "Number of vectors in vectordb:",
            vectordb._collection.count(),
            "\n\n"
        )

        return vectordb