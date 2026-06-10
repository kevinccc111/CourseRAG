import re
from typing import List, Tuple

from langchain_ollama import ChatOllama
from langchain_core.documents import Document


class LocalRetriever:
    """
    通用 Retriever 层。

    功能：
    1. 查询改写
    2. MMR 检索
    3. 去重
    4. DIRECT / RELATED / NOISE 三分类过滤
    5. 返回更适合 LLM 回答的课程资料片段
    """

    def __init__(
        self,
        vectordb,
        model_name: str = "qwen2.5:7b",
        temperature: float = 0.0,
        k: int = 10,
        fetch_k: int = 40,
        lambda_mult: float = 0.45,
        enable_llm_filter: bool = True,
        min_docs: int = 2
    ) -> None:
        self.vectordb = vectordb
        self.k = k
        self.fetch_k = fetch_k
        self.lambda_mult = lambda_mult
        self.enable_llm_filter = enable_llm_filter
        self.min_docs = min_docs

        self.llm = ChatOllama(
            model=model_name,
            temperature=temperature
        )

    def rewrite_query(self, question: str) -> str:
        """
        将用户问题改写成更适合向量检索的查询。
        注意：这里不是回答问题，而是扩展检索关键词。
        """

        question = question.strip()

        if not question:
            return question

        prompt = f"""
你是一个课程知识库检索助手。

请把用户问题改写成适合向量数据库检索的中文查询。

要求：
1. 保留用户问题的核心概念。
2. 补充常见教材术语、英文缩写或同义表达。
3. 不要回答问题。
4. 不要编造具体结论。
5. 只输出一行改写后的检索查询。

用户问题：
{question}
"""

        try:
            response = self.llm.invoke(prompt)
            rewritten = response.content.strip()
        except Exception:
            rewritten = question

        if not rewritten:
            rewritten = question

        rewritten = re.sub(r"^改写后的检索查询[:：]\s*", "", rewritten)
        rewritten = rewritten.split("\n")[0].strip()

        return rewritten or question

    def retrieve(self, question: str) -> Tuple[List[Document], str]:
        """
        主检索流程：
        原始问题 -> 查询改写 -> MMR -> 去重 -> 三分类过滤
        """

        rewritten_query = self.rewrite_query(question)

        retriever = self.vectordb.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": self.k,
                "fetch_k": self.fetch_k,
                "lambda_mult": self.lambda_mult
            }
        )

        docs = retriever.invoke(rewritten_query)
        docs = self.deduplicate_docs(docs)

        if self.enable_llm_filter:
            filtered_docs = self.filter_relevant_docs(
                question=question,
                rewritten_query=rewritten_query,
                docs=docs
            )

            if filtered_docs:
                docs = filtered_docs
            else:
                docs = docs[:self.min_docs]

        return docs, rewritten_query

    def filter_relevant_docs(
        self,
        question: str,
        rewritten_query: str,
        docs: List[Document]
    ) -> List[Document]:
        """
        使用本地 LLM 对 chunk 做三分类相关性判断：

        DIRECT:
            可以直接回答用户问题。

        RELATED:
            和问题属于同一知识领域，但更适合作为补充。

        NOISE:
            不适合用于回答当前问题。
        """

        direct_docs = []
        related_docs = []

        for doc in docs:
            content = self.normalize_text(doc.page_content)

            if len(content) < 40:
                continue

            judge_prompt = f"""
你是课程资料检索结果评估器。

请判断下面的资料片段与用户问题的相关性。

用户问题：
{question}

检索改写查询：
{rewritten_query}

资料片段：
{content[:1200]}

请只输出以下三个标签之一：

DIRECT
RELATED
NOISE

判断标准：

DIRECT：
片段可以直接回答用户问题。
例如用户问“什么是卷积神经网络”，片段中包含“卷积神经网络”“CNN”“整体结构”“定义”“作用”“结构”等核心解释。

RELATED：
片段与问题属于同一知识领域，但不能直接回答问题，只适合作为补充。
例如用户问“什么是卷积神经网络”，片段讲 FCN、图像分割、具体应用，可以算 RELATED。

NOISE：
片段不能帮助回答问题，或者只是泛泛出现相似词。
例如用户问“什么是卷积神经网络”，片段主要讲反向传播、梯度、普通神经网络训练，则为 NOISE。

只输出 DIRECT、RELATED 或 NOISE，不要解释。
"""

            try:
                response = self.llm.invoke(judge_prompt)
                label = response.content.strip().upper()
            except Exception:
                label = "RELATED"

            if "DIRECT" in label:
                doc.metadata["relevance_label"] = "直接相关"
                direct_docs.append(doc)
            elif "RELATED" in label:
                doc.metadata["relevance_label"] = "扩展相关"
                related_docs.append(doc)

        if len(direct_docs) >= self.min_docs:
            return direct_docs

        if direct_docs:
            needed = self.min_docs - len(direct_docs)
            return direct_docs + related_docs[:needed]

        return related_docs[:self.min_docs]

    @staticmethod
    def normalize_text(text: str) -> str:
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def deduplicate_docs(self, docs: List[Document]) -> List[Document]:
        """
        去除重复或高度相似的 chunk。
        """

        unique_docs = []
        seen_keys = set()

        for doc in docs:
            content = self.normalize_text(doc.page_content)

            if not content:
                continue

            key = content[:160]

            if key in seen_keys:
                continue

            seen_keys.add(key)
            unique_docs.append(doc)

        return unique_docs