import gradio as gr
import os
import json
import shutil

from utils.upload_file import UploadFile
from utils.chatbot import ChatBot
from utils.load_config import LoadConfig
from utils.summarizer import Summarizer

APPCFG = LoadConfig()


def _kb_dir_from_selected(selected_kb: str):
    """从下拉框显示文本中解析知识库目录名。"""
    if not selected_kb:
        return None
    return selected_kb.split(" | ")[0]


def get_uploaded_documents():
    """读取已上传知识库列表，用于 Gradio 下拉框。"""
    os.makedirs(APPCFG.custom_persist_directory, exist_ok=True)

    docs = []

    for d in os.listdir(APPCFG.custom_persist_directory):
        full_path = os.path.join(APPCFG.custom_persist_directory, d)

        if not os.path.isdir(full_path):
            continue

        metadata_path = os.path.join(full_path, "metadata.json")

        if os.path.exists(metadata_path):
            try:
                with open(metadata_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)

                file_name = meta.get("file_name", d)
                created_at = meta.get("created_at", "")
                chunk_count = meta.get("total_chunks", "?")
                docs.append((d, f"{d} | {file_name} | {created_at} | chunks={chunk_count}"))
            except Exception:
                docs.append((d, d))
        else:
            docs.append((d, d))

    docs.sort(
        key=lambda x: os.path.getmtime(
            os.path.join(APPCFG.custom_persist_directory, x[0])
        ),
        reverse=True
    )

    return [x[1] for x in docs]


def refresh_dropdown():
    choices = get_uploaded_documents()

    return gr.update(
        choices=choices,
        value=choices[0] if choices else None
    )


def get_kb_metadata(selected_kb):
    """在界面中展示当前知识库 metadata 信息。"""
    if not selected_kb:
        return "暂无选中的知识库。"

    kb_dir_name = _kb_dir_from_selected(selected_kb)
    persist_dir = os.path.join(APPCFG.custom_persist_directory, kb_dir_name)
    metadata_path = os.path.join(persist_dir, "metadata.json")

    if not os.path.exists(metadata_path):
        return "该知识库暂无 metadata.json。"

    try:
        with open(metadata_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except Exception as e:
        return f"metadata.json 读取失败：{e}"

    return f"""
### 📚 当前知识库信息

| 字段 | 内容 |
|---|---|
| 知识库名称 | `{meta.get('kb_name', kb_dir_name)}` |
| 原始 PDF | `{meta.get('file_name', '未知')}` |
| 创建时间 | `{meta.get('created_at', '未知')}` |
| Embedding 模型 | `{meta.get('embedding_model', '未知')}` |
| chunk_size | `{meta.get('chunk_size', '未知')}` |
| chunk_overlap | `{meta.get('chunk_overlap', '未知')}` |
| 总页数 | `{meta.get('total_pages', '未知')}` |
| 总 chunk 数 | `{meta.get('total_chunks', '未知')}` |
"""


def delete_selected_kb(selected_kb, chatbot):
    """删除当前选中的知识库目录。"""
    if not selected_kb:
        return chatbot, refresh_dropdown(), "请先选择要删除的知识库。", "暂无选中的知识库。", "参考内容将在这里显示。"

    kb_dir_name = _kb_dir_from_selected(selected_kb)
    persist_dir = os.path.join(APPCFG.custom_persist_directory, kb_dir_name)

    if not os.path.exists(persist_dir):
        return chatbot, refresh_dropdown(), "选择的知识库不存在，列表已刷新。", "暂无选中的知识库。", "参考内容将在这里显示。"

    try:
        shutil.rmtree(persist_dir)
        chatbot.append(("系统", f"已删除知识库：{kb_dir_name}"))
        status = f"已删除知识库：{kb_dir_name}"
    except Exception as e:
        status = f"删除失败：{e}"

    new_dropdown = refresh_dropdown()
    return chatbot, new_dropdown, status, "请重新选择知识库。", "参考内容将在这里显示。"


def upload_files(files, chatbot):
    if not files:
        chatbot.append(("系统", "请先选择 PDF 文件。"))
        return chatbot, refresh_dropdown(), "未选择文件。", "暂无选中的知识库。"

    _, chatbot = UploadFile.process_uploaded_files(
        files,
        chatbot,
        "Upload doc: Process for RAG"
    )

    dropdown_update = refresh_dropdown()
    return chatbot, dropdown_update, "上传完成，知识库已刷新。", "请在下拉框中选择知识库查看 metadata。"


def ask_question(message, chatbot, selected_kb, answer_mode, temperature):
    if not selected_kb:
        chatbot.append((message, "请先上传并选择一个知识库。"))
        return "", chatbot, ""

    return ChatBot.respond(
        chatbot=chatbot,
        message=message,
        data_type="Upload doc: Process for RAG",
        temperature=temperature,
        selected_kb=selected_kb,
        answer_mode=answer_mode
    )


def generate_summary(selected_kb):
    if not selected_kb:
        return "请先选择一个知识库。"

    kb_dir_name = _kb_dir_from_selected(selected_kb)
    persist_dir = os.path.join(APPCFG.custom_persist_directory, kb_dir_name)
    metadata_path = os.path.join(persist_dir, "metadata.json")

    if not os.path.exists(metadata_path):
        return "未找到该知识库的 metadata.json。"

    with open(metadata_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    pdf_path = meta.get("original_pdf")

    if not pdf_path or not os.path.exists(pdf_path):
        return "未找到原始 PDF 文件，无法生成摘要。"

    summary = Summarizer.summarize_the_pdf(
        file_dir=pdf_path,
        max_final_token=APPCFG.max_final_token,
        token_threshold=APPCFG.token_threshold,
        gpt_model=APPCFG.llm_engine,
        temperature=APPCFG.temperature,
        summarizer_llm_system_role=APPCFG.summarizer_llm_system_role,
        final_summarizer_llm_system_role=APPCFG.final_summarizer_llm_system_role,
        character_overlap=APPCFG.character_overlap
    )

    return summary


custom_css = """
#main-title {
    text-align: center;
    margin-bottom: 10px;
}

#subtitle {
    text-align: center;
    color: #666;
    margin-bottom: 20px;
}

.control-panel {
    border: 1px solid #e5e7eb;
    border-radius: 14px;
    padding: 16px;
    background: #fafafa;
}

.gradio-container {
    max-width: 1280px !important;
    margin: auto !important;
}

#chatbot {
    border-radius: 14px;
}
"""


initial_documents = get_uploaded_documents()
initial_metadata = get_kb_metadata(initial_documents[0]) if initial_documents else "暂无选中的知识库。"


with gr.Blocks(css=custom_css, title="课程知识库智能学习助手") as demo:
    gr.Markdown(
        """
        <h1 id="main-title">📚 课程知识库智能学习助手</h1>
        <p id="subtitle">本地大模型 + 本地向量库 + PDF 课程资料问答系统</p>
        """
    )

    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(
                [],
                elem_id="chatbot",
                height=560,
                label="智能问答"
            )

            input_txt = gr.Textbox(
                label="请输入你的问题",
                placeholder="例如：什么是卷积神经网络？这章的重点是什么？请解释数据库事务的 ACID 特性。",
                lines=3
            )

            with gr.Row():
                submit_btn = gr.Button("🚀 提交问题", variant="primary")
                clear_btn = gr.Button("🧹 清空对话")

        with gr.Column(scale=1, elem_classes="control-panel"):
            gr.Markdown("### ⚙️ 操作面板")

            upload_btn = gr.UploadButton(
                "📁 上传 PDF 并建立知识库",
                file_types=[".pdf"],
                file_count="multiple"
            )

            upload_status = gr.Markdown("尚未上传文件。")

            knowledge_dropdown = gr.Dropdown(
                label="选择知识库",
                choices=initial_documents,
                value=initial_documents[0] if initial_documents else None,
                interactive=True
            )

            with gr.Row():
                refresh_btn = gr.Button("🔄 刷新")
                delete_btn = gr.Button("🗑️ 删除", variant="stop")

            answer_mode = gr.Radio(
                label="回答模式",
                choices=["标准回答", "详细讲解", "考试复习"],
                value="标准回答",
                interactive=True
            )

            temperature_bar = gr.Slider(
                minimum=0,
                maximum=1,
                value=0,
                step=0.1,
                label="回答创造性",
                info="课程问答建议保持 0，答案更稳定。"
            )

            with gr.Accordion("📚 知识库信息", open=True):
                kb_info = gr.Markdown(initial_metadata)

            summary_btn = gr.Button("📝 生成当前文档摘要")

            with gr.Accordion("📌 参考来源 / 文档摘要", open=False):
                ref_output = gr.Markdown("参考内容将在这里显示。")

    upload_btn.upload(
        fn=upload_files,
        inputs=[upload_btn, chatbot],
        outputs=[chatbot, knowledge_dropdown, upload_status, kb_info],
        queue=False
    )

    refresh_btn.click(
        fn=refresh_dropdown,
        inputs=None,
        outputs=knowledge_dropdown,
        queue=False
    ).then(
        fn=get_kb_metadata,
        inputs=knowledge_dropdown,
        outputs=kb_info,
        queue=False
    )

    knowledge_dropdown.change(
        fn=get_kb_metadata,
        inputs=knowledge_dropdown,
        outputs=kb_info,
        queue=False
    )

    delete_btn.click(
        fn=delete_selected_kb,
        inputs=[knowledge_dropdown, chatbot],
        outputs=[chatbot, knowledge_dropdown, upload_status, kb_info, ref_output],
        queue=False
    )

    input_txt.submit(
        fn=ask_question,
        inputs=[input_txt, chatbot, knowledge_dropdown, answer_mode, temperature_bar],
        outputs=[input_txt, chatbot, ref_output],
        queue=False
    )

    submit_btn.click(
        fn=ask_question,
        inputs=[input_txt, chatbot, knowledge_dropdown, answer_mode, temperature_bar],
        outputs=[input_txt, chatbot, ref_output],
        queue=False
    )

    clear_btn.click(
        fn=lambda: ([], "", "参考内容将在这里显示。"),
        inputs=None,
        outputs=[chatbot, input_txt, ref_output],
        queue=False
    )

    summary_btn.click(
        fn=generate_summary,
        inputs=knowledge_dropdown,
        outputs=ref_output,
        queue=False
    )


if __name__ == "__main__":
    demo.launch(share=False)
