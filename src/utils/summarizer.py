import re
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import ChatOllama


class Summarizer:
    """
    快速版 PDF 摘要器：
    PDF -> 程序抽取重点句 -> 单次调用本地 LLM -> 最终摘要
    """

    MAX_EVIDENCE_CHARS = 6000

    @staticmethod
    def summarize_the_pdf(
        file_dir: str,
        max_final_token: int,
        token_threshold: int,
        gpt_model: str,
        temperature: float,
        summarizer_llm_system_role: str,
        final_summarizer_llm_system_role: str,
        character_overlap: int
    ) -> str:
        try:
            pages = PyPDFLoader(file_dir).load()
        except Exception as e:
            return f"PDF 读取失败：{e}"

        page_texts = []

        for page in pages:
            text = Summarizer.clean_text(page.page_content)
            if text:
                page_texts.append(text)

        if not page_texts:
            return "未能从 PDF 中提取到可用文本。该文件可能是扫描版 PDF，请先进行 OCR。"

        full_text = "\n\n".join(page_texts)

        evidence = Summarizer.build_global_evidence(
            text=full_text,
            max_chars=Summarizer.MAX_EVIDENCE_CHARS
        )

        if not evidence:
            return "未能从 PDF 中提取到有效内容。"

        llm = ChatOllama(
            model=gpt_model,
            temperature=temperature
        )

        final_prompt = f"""
请根据下面课程资料内容生成摘要。

要求：
1. 严格基于资料内容，不要补充外部知识。
2. 用中文输出。
3. 结构清晰，适合学生复习。
4. 保留核心概念、定义、流程、结论、例子和应用场景。
5. 不要写空泛套话。

输出格式：

### 文档核心主题

### 主要内容概括

### 关键知识点

### 学习重点

### 简要总结

资料内容：
{evidence}
"""

        summary = Summarizer.safe_llm_invoke(
            llm=llm,
            system_role=final_summarizer_llm_system_role
            or summarizer_llm_system_role
            or "你是课程资料摘要助手，请基于原文证据生成结构化中文摘要。",
            prompt=final_prompt
        )

        if summary:
            return summary

        return Summarizer.extractive_fallback_summary(evidence)

    @staticmethod
    def build_global_evidence(text: str, max_chars: int = 6000) -> str:
        """
        不调用 LLM，直接从全文中抽取高价值句子。
        """
        text = Summarizer.clean_text(text)

        if not text:
            return ""

        headings = Summarizer.extract_headings(text)
        sentences = Summarizer.split_sentences(text)

        if not sentences:
            return text[:max_chars]

        scored = []

        for idx, sentence in enumerate(sentences):
            score = Summarizer.score_sentence(sentence)

            if idx < 20:
                score += 2

            if 20 <= len(sentence) <= 180:
                score += 1

            scored.append((score, idx, sentence))

        scored.sort(key=lambda x: (-x[0], x[1]))

        selected = []
        selected_set = set()
        current_len = 0

        for score, idx, sentence in scored:
            if score <= 0:
                continue

            if sentence in selected_set:
                continue

            if current_len + len(sentence) > max_chars:
                break

            selected.append((idx, sentence))
            selected_set.add(sentence)
            current_len += len(sentence)

        selected.sort(key=lambda x: x[0])

        evidence_parts = []

        if headings:
            heading_text = "\n".join(headings[:10])
            evidence_parts.append("可能的章节标题：\n" + heading_text)

        if selected:
            sentence_text = "\n".join(sentence for _, sentence in selected)
            evidence_parts.append("高价值内容：\n" + sentence_text)

        evidence = "\n\n".join(evidence_parts).strip()

        if not evidence:
            return text[:max_chars]

        return evidence[:max_chars]

    @staticmethod
    def extract_headings(text: str) -> List[str]:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        headings = []

        for line in lines:
            if len(line) > 70:
                continue

            if re.match(r"^第[一二三四五六七八九十\d]+[章节部分]", line):
                headings.append(line)
                continue

            if re.match(r"^\d+(\.\d+)*\s+.+", line):
                headings.append(line)
                continue

            if line.endswith(("概述", "简介", "总结", "小结", "目标", "方法", "流程", "原理", "应用")):
                headings.append(line)
                continue

        return Summarizer.deduplicate_keep_order(headings)

    @staticmethod
    def split_sentences(text: str) -> List[str]:
        text = Summarizer.clean_text(text)

        parts = re.split(r"(?<=[。！？；.!?;])|\n+", text)

        sentences = []

        for part in parts:
            sentence = part.strip()

            if len(sentence) < 8:
                continue

            if len(sentence) > 300:
                sentence = sentence[:300]

            sentences.append(sentence)

        return sentences

    @staticmethod
    def score_sentence(sentence: str) -> int:
        score = 0

        keywords = [
            "定义", "概念", "特点", "作用", "原因", "目的",
            "方法", "步骤", "流程", "结构", "分类", "区别",
            "联系", "优点", "缺点", "问题", "原理", "公式",
            "模型", "实验", "数据", "结果", "结论", "影响",
            "应用", "案例", "例子", "注意", "重点", "难点",
            "总结", "包括", "分为", "指的是", "意味着",
            "principle", "definition", "method", "process",
            "result", "conclusion", "example", "application"
        ]

        for word in keywords:
            if word in sentence:
                score += 3

        if re.search(r"\d+|[①②③④⑤⑥⑦⑧⑨]", sentence):
            score += 1

        if re.search(r"首先|其次|然后|最后|第一|第二|第三|因此|所以|由于|例如", sentence):
            score += 2

        if any(mark in sentence for mark in ["：", "包括", "分为", "指的是", "意味着"]):
            score += 2

        return score

    @staticmethod
    def extractive_fallback_summary(text: str) -> str:
        sentences = Summarizer.split_sentences(text)

        if not sentences:
            return text[:800]

        return "\n".join(sentences[:12])

    @staticmethod
    def safe_llm_invoke(llm, system_role: str, prompt: str) -> str:
        try:
            response = llm.invoke([
                ("system", system_role),
                ("human", prompt)
            ])

            content = getattr(response, "content", "")

            if not content:
                return ""

            return content.strip()

        except Exception as e:
            print(f"LLM summary invoke failed: {e}")
            return ""

    @staticmethod
    def clean_text(text: str) -> str:
        if not text:
            return ""

        text = text.replace("\x00", " ")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()

    @staticmethod
    def deduplicate_keep_order(items: List[str]) -> List[str]:
        seen = set()
        result = []

        for item in items:
            if item in seen:
                continue

            seen.add(item)
            result.append(item)

        return result

    @staticmethod
    def get_llm_response(
        gpt_model: str,
        temperature: float,
        llm_system_role: str,
        prompt: str
    ) -> str:
        llm = ChatOllama(
            model=gpt_model,
            temperature=temperature
        )

        return Summarizer.safe_llm_invoke(
            llm=llm,
            system_role=llm_system_role,
            prompt=prompt
        )