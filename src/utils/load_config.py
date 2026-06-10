import os
import shutil
import yaml

from pyprojroot import here
from langchain_ollama import OllamaEmbeddings


class LoadConfig:
    """
    加载项目配置。

    当前项目架构：
    - Ollama
    - Qwen2.5:7B
    - bge-m3 / nomic-embed-text
    - Chroma
    """

    def __init__(self) -> None:
        with open(here("configs/app_config.yml"), "r", encoding="utf-8") as cfg:
            app_config = yaml.load(cfg, Loader=yaml.FullLoader)

        # LLM configs
        llm_config = app_config.get("llm_config", {})

        self.llm_engine = llm_config.get("engine", "qwen2.5:7b")
        self.llm_system_role = llm_config.get(
            "llm_system_role",
            "你是一个课程知识库智能学习助手，请基于课程资料严谨回答问题。"
        )
        self.temperature = llm_config.get("temperature", 0.0)

        # Directories
        directories = app_config.get("directories", {})

        self.persist_directory = str(here(
            directories.get("persist_directory", "data/vectordb/processed/chroma/")
        ))

        self.custom_persist_directory = str(here(
            directories.get("custom_persist_directory", "data/vectordb/uploaded/chroma/")
        ))

        self.data_directory = directories.get("data_directory", "data/docs")

        # Embedding
        embedding_config = app_config.get("embedding_model_config", {})

        self.embedding_model_engine = embedding_config.get(
            "engine",
            "bge-m3"
        )

        self.embedding_model = OllamaEmbeddings(
            model=self.embedding_model_engine
        )

        # Retrieval configs
        retrieval_config = app_config.get("retrieval_config", {})

        self.k = retrieval_config.get("k", 10)
        self.retriever_k = retrieval_config.get("retriever_k", 10)
        self.retriever_fetch_k = retrieval_config.get("fetch_k", 40)
        self.retriever_lambda_mult = retrieval_config.get("lambda_mult", 0.45)
        self.min_docs = retrieval_config.get("min_docs", 2)
        self.enable_llm_filter = retrieval_config.get("enable_llm_filter", True)

        # Splitter configs
        splitter_config = app_config.get("splitter_config", {})

        self.chunk_size = splitter_config.get("chunk_size", 500)
        self.chunk_overlap = splitter_config.get("chunk_overlap", 100)

        # Summarizer config
        summarizer_config = app_config.get("summarizer_config", {})

        self.max_final_token = summarizer_config.get("max_final_token", 3000)
        self.token_threshold = summarizer_config.get("token_threshold", 0)
        self.summarizer_llm_system_role = summarizer_config.get(
            "summarizer_llm_system_role",
            "You are an expert text summarizer. Keep the summary concise and complete."
        )
        self.character_overlap = summarizer_config.get("character_overlap", 100)
        self.final_summarizer_llm_system_role = summarizer_config.get(
            "final_summarizer_llm_system_role",
            "You are an expert text summarizer. Give a comprehensive final summary."
        )

        # Memory
        memory_config = app_config.get("memory", {})
        self.number_of_q_a_pairs = memory_config.get("number_of_q_a_pairs", 2)

        # Create required directories
        self.create_directory(self.persist_directory)
        self.create_directory(self.custom_persist_directory)

    def create_directory(self, directory_path: str):
        """
        如果目录不存在，则创建目录。
        """

        if not os.path.exists(directory_path):
            os.makedirs(directory_path)

    def remove_directory(self, directory_path: str):
        """
        删除指定目录。
        """

        if os.path.exists(directory_path):
            try:
                shutil.rmtree(directory_path)
                print(f"The directory '{directory_path}' has been successfully removed.")
            except OSError as e:
                print(f"Error: {e}")
        else:
            print(f"The directory '{directory_path}' does not exist.")