import os
import shutil
import gradio as gr
from src.data_loader import load_local_course_docs
from src.chunking import chunk_documents
from src.retriever import DenseFaissRetriever
from src.generator import RAGGenerator
from src.build_course_dataset import create_course_materials_and_50_qa

DOCS_DIR = "data/course_docs"

if not os.path.exists(DOCS_DIR) or len(os.listdir(DOCS_DIR)) == 0:
    create_course_materials_and_50_qa(docs_dir=DOCS_DIR)

documents = load_local_course_docs(DOCS_DIR)
chunks = chunk_documents(documents, chunk_size=512, chunk_overlap=128)

retriever = DenseFaissRetriever(
    chunks=chunks,
    embed_model_name="BAAI/bge-large-en-v1.5",
    reranker_model_name="BAAI/bge-reranker-large",
    use_reranker=True
)
generator = RAGGenerator(model_name="Qwen/Qwen2.5-7B-Instruct", use_4bit=True)


def rebuild_index_with_uploaded_files(files):
    global documents, chunks, retriever
    if not files:
        return "No files uploaded."

    saved_names = []
    for file_obj in files:
        dest_path = os.path.join(DOCS_DIR, os.path.basename(file_obj.name))
        shutil.copy(file_obj.name, dest_path)
        saved_names.append(os.path.basename(file_obj.name))

    documents = load_local_course_docs(DOCS_DIR)
    chunks = chunk_documents(documents, chunk_size=512, chunk_overlap=128)
    retriever = DenseFaissRetriever(
        chunks=chunks,
        embed_model_name="BAAI/bge-large-en-v1.5",
        reranker_model_name="BAAI/bge-reranker-large",
        use_reranker=True
    )
    return f"Successfully indexed {len(saved_names)} new file(s): {', '.join(saved_names)}. Total chunks: {len(chunks)}."


def format_sources_markdown(retrieved_chunks):
    if not retrieved_chunks:
        return "No sources retrieved."
    md_blocks = []
    for idx, c in enumerate(retrieved_chunks, start=1):
        md_blocks.append(
            f"### [Source {idx}] `{c['title']}` (Rerank Score: `{c['score']:.4f}`)\n"
            f"> {c['text']}\n"
        )
    return "\n---\n".join(md_blocks)


def answer_question(message, history, top_k):
    if not message.strip():
        return "", history, "Please enter a question."

    retrieved = retriever.retrieve(message, top_k=int(top_k))
    result = generator.generate(message, retrieved)
    answer = result["answer"]
    sources_md = format_sources_markdown(retrieved)

    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": answer}
    ]
    return "", history, sources_md


with gr.Blocks(title="Course RAG QA Chatbot") as demo:
    gr.Markdown(
        "# Retrieval-Augmented QA Chatbot over Course Documents\n"
        "Ask questions about the indexed course lectures. Answers are grounded in retrieved passages with inline `[Source X]` citations."
    )

    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(label="Course Assistant Chat", height=480)
            with gr.Row():
                msg_input = gr.Textbox(
                    placeholder="Ask a question about the course documents...",
                    label="Your Question",
                    scale=4
                )
                top_k_slider = gr.Slider(
                    minimum=1, maximum=8, value=5, step=1,
                    label="Top-K Chunks", scale=1
                )
            with gr.Row():
                submit_btn = gr.Button("Send Question", variant="primary")
                clear_btn = gr.Button("Clear Chat")

            with gr.Accordion("Upload Additional Course Materials (PDF / TXT)", open=False):
                file_uploader = gr.File(file_count="multiple", file_types=[".pdf", ".txt", ".md"])
                upload_btn = gr.Button("Add & Re-index Documents")
                upload_status = gr.Textbox(label="Index Status", interactive=False)

        with gr.Column(scale=2):
            gr.Markdown("## Retrieved Sources & Citations")
            sources_display = gr.Markdown(
                value="Retrieved passages corresponding to `[Source 1]`, `[Source 2]`, etc. will appear here after you ask a question."
            )

    submit_btn.click(
        fn=answer_question,
        inputs=[msg_input, chatbot, top_k_slider],
        outputs=[msg_input, chatbot, sources_display]
    )
    msg_input.submit(
        fn=answer_question,
        inputs=[msg_input, chatbot, top_k_slider],
        outputs=[msg_input, chatbot, sources_display]
    )
    clear_btn.click(lambda: ("", [], "Chat cleared."), outputs=[msg_input, chatbot, sources_display])
    upload_btn.click(
        fn=rebuild_index_with_uploaded_files,
        inputs=[file_uploader],
        outputs=[upload_status]
    )

if __name__ == "__main__":
    demo.launch(share=True, theme=gr.themes.Soft(), debug=True)
