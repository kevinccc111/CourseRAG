import os
import re
import html
from urllib.parse import quote
from typing import List, Tuple

from langchain_ollama import ChatOllama
from langchain_community.vectorstores import Chroma

from utils.load_config import LoadConfig
from utils.retriever import LocalRetriever

APPCFG = LoadConfig()


class ChatBot:
    @staticmethod
    def respond(
        chatbot: List,
        message: str,
        data_type: str = "Upload doc: Process for RAG",
        temperature: float = 0.0,
        selected_kb: str = None,
        answer_mode: str = "标准回答"
    ) -> Tuple:

        if not message or not message.strip():
            return "", chatbot, ""

        message = message.strip()

        vectordb = ChatBot.load_vectordb(
            chatbot=chatbot,
            message=message,
            data_type=data_type,
            selected_kb=selected_kb
        )

        if vectordb is None:
            return "", chatbot, ""

        llm = ChatOllama(
            model=APPCFG.llm_engine,
            temperature=temperature
        )

        retriever = LocalRetriever(
            vectordb=vectordb,
            model_name=APPCFG.llm_engine,
            temperature=0.0,
            k=getattr(APPCFG, "retriever_k", 10),
            fetch_k=getattr(APPCFG, "retriever_fetch_k", 40),
            lambda_mult=getattr(APPCFG, "retriever_lambda_mult", 0.45),
            enable_llm_filter=getattr(APPCFG, "enable_llm_filter", True),
            min_docs=getattr(APPCFG, "min_docs", 2)
        )

        docs, rewritten_query = retriever.retrieve(message)

        docs = ChatBot.limit_docs_by_answer_mode(
            docs=docs,
            answer_mode=answer_mode
        )

        if not docs:
            answer = "资料中没有找到相关内容。"
            chatbot.append((message, answer))
            return "", chatbot, "未检索到可用参考来源。"

        retrieved_context = ChatBot.build_context(docs)

        references_markdown = ChatBot.clean_references(
            documents=docs,
            rewritten_query=rewritten_query
        )

        chat_history = ChatBot.format_chat_history(chatbot)

        prompt = ChatBot.build_answer_prompt(
            answer_mode=answer_mode,
            chat_history=chat_history,
            message=message,
            rewritten_query=rewritten_query,
            retrieved_context=retrieved_context
        )

        response = llm.invoke([
            ("system", APPCFG.llm_system_role),
            ("human", prompt)
        ])

        chatbot.append((message, response.content))

        return "", chatbot, references_markdown

    @staticmethod
    def limit_docs_by_answer_mode(docs: List, answer_mode: str) -> List:
        """
        根据回答模式限制进入 LLM 的资料片段数量。
        避免 Qwen2.5:7B 因上下文过多而重复、跑题或格式失控。
        """

        if not docs:
            return docs

        mode_doc_limits = {
            "标准回答": 4,
            "详细讲解": 8,
            "考试复习": 5
        }

        max_docs = mode_doc_limits.get(answer_mode, 4)

        return docs[:max_docs]

    @staticmethod
    def get_answer_mode_instruction(answer_mode: str) -> str:
        mode_map = {
            "标准回答": """
【标准回答模式】

你的目标是：让学生快速理解问题的核心答案。

回答要求：
1. 先用 1~2 句话直接回答用户问题。
2. 再用 3~5 个要点解释关键概念。
3. 只保留最必要的补充，不展开长篇背景。
4. 不主动生成考试题。
5. 不写“易考点”“易错点”。
6. 字数建议控制在 300 字以内。
7. 如果资料依据不足，明确说明“根据资料只能得出……”。

输出结构必须严格如下：

### 直接回答

### 关键要点

### 必要补充
""",
            "详细讲解": """
【详细讲解模式】

你的目标是：像课程助教一样，把概念讲清楚、讲完整。

回答要求：
1. 先给出定义或总体结论。
2. 解释该概念出现的背景、作用或应用场景。
3. 分层说明核心组成、工作过程或关键机制。
4. 如果课程资料中出现典型模型、算法、例子或对比，请展开说明。
5. 可以适当使用“首先、其次、最后”组织逻辑。
6. 不生成考试题。
7. 必须严格基于课程资料，不要脱离资料编造课外内容。

输出结构必须严格如下：

### 概念定义

### 背景与作用

### 核心组成或工作原理

### 课程资料中的重点说明

### 小结
""",
            "考试复习": """
【考试复习模式】

你的目标是：帮助学生准备期末考试或课程测验。

重要限制：
1. 不要写成普通长篇解释。
2. 必须写成考试复习提纲。
3. 只能生成 1 道选择题。
4. 只能生成 1 道简答题。
5. 不得生成第二道选择题或第二道简答题。
6. 题目必须基于课程资料，不得编造资料外知识。
7. 如果课程资料不足以支撑题目，请写“资料不足，暂不生成该题型”。

输出结构必须严格如下：

### 一、考试定义

用 1~2 句话给出适合考试作答的定义。

### 二、核心考点

- 考点1
- 考点2
- 考点3

### 三、高频考点

- 高频考点1
- 高频考点2

### 四、易错点

- 易错点1
- 易错点2

### 五、记忆提示

用一句话给出记忆关键词或口诀。

### 六、选择题

题目：

A. 
B. 
C. 
D. 

答案：

解析：

### 七、简答题

题目：

参考答案：
"""
        }

        return mode_map.get(answer_mode, mode_map["标准回答"])

    @staticmethod
    def build_answer_prompt(
        answer_mode: str,
        chat_history: str,
        message: str,
        rewritten_query: str,
        retrieved_context: str
    ) -> str:
        mode_instruction = ChatBot.get_answer_mode_instruction(answer_mode)

        common_rules = """
你是一个“课程知识库智能学习助手”。

通用回答规则：
1. 必须严格根据【课程资料】回答。
2. 课程资料是唯一可信来源。
3. 如果课程资料中有相关内容，请直接回答，并结合资料解释。
4. 如果课程资料只提供部分依据，请说明“根据资料可知”，不要过度扩展。
5. 如果资料中没有出现某个知识点，不允许使用外部知识补充。
6. 只有在课程资料完全没有相关内容时，才回答“资料中没有找到相关内容”。
7. 不要编造课程资料中不存在的概念、年份、模型结构、实验结果或结论。
8. 用中文回答。
9. 优先使用标记为“直接相关”的资料片段。
10. 标记为“扩展相关”的片段只能作为补充。
11. 不要在答案末尾机械重复“以上就是……”之类空话。
"""

        prompt = f"""
{common_rules}

当前回答模式：
{answer_mode}

模式专属要求：
{mode_instruction}

历史对话：
{chat_history}

用户原始问题：
{message}

检索改写查询：
{rewritten_query}

课程资料：
{retrieved_context}

请严格按照“当前回答模式”的输出结构生成答案。
"""

        return prompt

    @staticmethod
    def load_vectordb(
        chatbot: List,
        message: str,
        data_type: str,
        selected_kb: str = None
    ):
        if data_type == "Preprocessed doc":
            if os.path.exists(APPCFG.persist_directory):
                return Chroma(
                    persist_directory=APPCFG.persist_directory,
                    embedding_function=APPCFG.embedding_model
                )

            chatbot.append((message, "预处理知识库不存在，请先运行 upload_data_manually.py。"))
            return None

        if not os.path.exists(APPCFG.custom_persist_directory):
            chatbot.append((message, "未找到上传知识库，请先上传 PDF。"))
            return None

        subdirs = [
            d for d in os.listdir(APPCFG.custom_persist_directory)
            if os.path.isdir(os.path.join(APPCFG.custom_persist_directory, d))
        ]

        if not subdirs:
            chatbot.append((message, "暂无可用知识库，请先上传 PDF。"))
            return None

        if selected_kb:
            kb_dir_name = selected_kb.split(" | ")[0]
            persist_dir = os.path.join(APPCFG.custom_persist_directory, kb_dir_name)
        else:
            subdirs.sort(
                key=lambda d: os.path.getmtime(
                    os.path.join(APPCFG.custom_persist_directory, d)
                ),
                reverse=True
            )
            persist_dir = os.path.join(APPCFG.custom_persist_directory, subdirs[0])

        if not os.path.exists(persist_dir):
            chatbot.append((message, "选择的知识库不存在，请重新选择。"))
            return None

        return Chroma(
            persist_directory=persist_dir,
            embedding_function=APPCFG.embedding_model
        )

    @staticmethod
    def format_chat_history(chatbot: List) -> str:
        history_items = chatbot[-APPCFG.number_of_q_a_pairs:]

        if not history_items:
            return "无"

        formatted = []

        for user_msg, bot_msg in history_items:
            formatted.append(f"用户：{user_msg}\n助手：{bot_msg}")

        return "\n\n".join(formatted)

    @staticmethod
    def build_context(documents: List) -> str:
        context_parts = []

        for idx, doc in enumerate(documents, start=1):
            content = html.unescape(doc.page_content)
            content = re.sub(r"\s+", " ", content).strip()

            source = os.path.basename(doc.metadata.get("source", "未知文件"))
            page = doc.metadata.get("page", "未知页码")
            chunk_index = doc.metadata.get("chunk_index", "未知片段")
            relevance_label = doc.metadata.get("relevance_label", "已命中")
            section = doc.metadata.get("section", "未识别")

            context_parts.append(
                f"【片段 {idx}】\n"
                f"相关度：{relevance_label}\n"
                f"来源文件：{source}\n"
                f"页码：{page}\n"
                f"章节标题：{section}\n"
                f"片段编号：{chunk_index}\n"
                f"内容：{content}"
            )

        return "\n\n".join(context_parts)

    @staticmethod
    def _build_pdf_url(source: str, page) -> str:
        server_url = "http://localhost:8000"
        source = source or "unknown.pdf"

        try:
            if os.path.isabs(source):
                rel_path = os.path.relpath(source, APPCFG.custom_persist_directory)

                if rel_path.startswith(".."):
                    rel_path = os.path.basename(source)
            else:
                rel_path = source
        except Exception:
            rel_path = os.path.basename(source)

        rel_path = rel_path.replace(os.sep, "/")
        encoded_path = quote(rel_path)

        try:
            page_num = int(page) + 1
        except Exception:
            page_num = page

        return f"{server_url}/{encoded_path}#page={page_num}"

    @staticmethod
    def clean_references(documents: List, rewritten_query: str = "") -> str:
        markdown_documents = ""

        if rewritten_query:
            markdown_documents += (
                f"### 🔎 检索信息\n\n"
                f"**改写后的检索查询：** {html.escape(rewritten_query)}\n\n"
                f"---\n\n"
            )

        for counter, doc in enumerate(documents, start=1):
            raw_content = html.unescape(doc.page_content)
            content = re.sub(r"\s+", " ", raw_content).strip()

            source = doc.metadata.get("source", "unknown.pdf")
            source_basename = os.path.basename(source)

            page = doc.metadata.get("page", "unknown")
            chunk_index = doc.metadata.get("chunk_index", counter)
            total_chunks = doc.metadata.get("total_chunks", "unknown")
            section = doc.metadata.get("section", "未识别")
            relevance_label = doc.metadata.get("relevance_label", "已命中")

            preview = content[:180] + ("..." if len(content) > 180 else "")
            pdf_url = ChatBot._build_pdf_url(source, page)

            safe_preview = html.escape(preview)
            safe_content = html.escape(content)
            safe_source = html.escape(source_basename)
            safe_section = html.escape(str(section))
            safe_relevance_label = html.escape(str(relevance_label))

            try:
                display_page = int(page) + 1
            except Exception:
                display_page = page

            markdown_documents += f"""
### 📌 参考来源 {counter}

**来源文件：** {safe_source}  
**页码：** {display_page}  
**章节标题：** {safe_section}  
**片段编号：** {chunk_index} / {total_chunks}  
**相关度：** {safe_relevance_label}  

**片段预览：**  
{safe_preview}

<details>
<summary>展开查看完整片段</summary>

{safe_content}

</details>

[查看 PDF 对应页]({pdf_url})

---
"""

        return markdown_documents