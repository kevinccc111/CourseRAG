"""
终端版 RAG 测试脚本。

运行方式：
python src/terminal_q_and_a.py
"""

from typing import List

from langchain_community.vectorstores import Chroma
from langchain_ollama import ChatOllama

from utils.load_config import LoadConfig
from utils.retriever import LocalRetriever

APPCFG = LoadConfig()


embedding = APPCFG.embedding_model

vectordb = Chroma(
    persist_directory=APPCFG.persist_directory,
    embedding_function=embedding
)

print("Number of vectors in vectordb:", vectordb._collection.count())

llm = ChatOllama(
    model=APPCFG.llm_engine,
    temperature=0
)

retriever = LocalRetriever(
    vectordb=vectordb,
    model_name=APPCFG.llm_engine,
    temperature=0,
    k=getattr(APPCFG, "retriever_k", 8),
    fetch_k=getattr(APPCFG, "retriever_fetch_k", 30),
    lambda_mult=getattr(APPCFG, "retriever_lambda_mult", 0.5)
)

while True:
    question = input("\n\nEnter your question or press 'q' to exit: ")

    if question.lower() == "q":
        break

    docs, rewritten_query = retriever.retrieve(question)

    retrieved_docs_page_content: List[str] = [
        f"【片段 {i + 1}】\n{x.page_content}\n"
        for i, x in enumerate(docs)
    ]

    retrieved_docs_str = "\n\n".join(retrieved_docs_page_content)

    prompt = f"""
请基于检索到的课程资料回答用户问题。
如果资料中没有答案，请明确说明“资料中没有找到相关内容”，不要编造。

用户问题：
{question}

检索改写查询：
{rewritten_query}

检索内容：
{retrieved_docs_str}
"""

    response = llm.invoke([
        ("system", APPCFG.llm_system_role),
        ("human", prompt)
    ])

    print(response.content)