import os
import json
from typing import List, Dict, Tuple
from datasets import load_dataset
from pypdf import PdfReader


def load_qasper_split(split: str = "test", max_papers: int = 30) -> Tuple[List[Dict], List[Dict]]:
    """
    Loads the Parquet version of allenai/qasper directly to ensure compatibility
    with modern Hugging Face datasets versions (without legacy loading scripts).
    """
    dataset = load_dataset(
        "allenai/qasper",
        revision="refs/convert/parquet",
        split=split
    )
    documents = []
    qa_pairs = []

    for idx, item in enumerate(dataset):
        if max_papers and idx >= max_papers:
            break

        doc_id = item["id"]
        title = item["title"]
        sections = item["full_text"]["section_name"]
        paragraphs = item["full_text"]["paragraphs"]
        full_text_parts = [f"Title: {title}\n"]
        
        for sec_name, paras in zip(sections, paragraphs):
            if sec_name:
                full_text_parts.append(f"\n## {sec_name}\n")
            full_text_parts.extend([p for p in paras if p.strip()])
            
        full_text = "\n".join(full_text_parts)
        documents.append({
            "doc_id": doc_id,
            "title": title,
            "text": full_text
        })

        qas = item["qas"]
        for q_id, question, ans_list in zip(qas["question_id"], qas["question"], qas["answers"]):
            valid_answers = []
            valid_evidence = []
            
            for ans_group in ans_list["answer"]:
                if ans_group["unanswerable"]:
                    continue
                if ans_group["free_form_answer"].strip():
                    valid_answers.append(ans_group["free_form_answer"].strip())
                elif ans_group["extractive_spans"]:
                    valid_answers.append(" ".join(ans_group["extractive_spans"]).strip())
                
                if ans_group["evidence"]:
                    valid_evidence.extend([e.strip() for e in ans_group["evidence"] if e.strip()])

            if valid_answers and valid_evidence:
                qa_pairs.append({
                    "question_id": q_id,
                    "doc_id": doc_id,
                    "question": question.strip(),
                    "answers": list(set(valid_answers)),
                    "evidence": list(set(valid_evidence))
                })

    return documents, qa_pairs


def load_local_course_docs(docs_dir: str = "data/course_docs") -> List[Dict]:
    documents = []
    if not os.path.exists(docs_dir):
        os.makedirs(docs_dir, exist_ok=True)
        return documents

    for filename in sorted(os.listdir(docs_dir)):
        filepath = os.path.join(docs_dir, filename)
        text = ""
        if filename.lower().endswith(".pdf"):
            reader = PdfReader(filepath)
            pages = []
            for page_num, page in enumerate(reader.pages):
                page_text = page.extract_text()
                if page_text:
                    pages.append(f"[Page {page_num + 1}]\n{page_text}")
            text = "\n".join(pages)
        elif filename.lower().endswith(".txt") or filename.lower().endswith(".md"):
            with open(filepath, "r", encoding="utf-8") as f:
                text = f.read()

        if text.strip():
            documents.append({
                "doc_id": filename,
                "title": os.path.splitext(filename)[0],
                "text": text
            })

    return documents


def load_custom_qa(qa_path: str = "data/custom_50_qa.json") -> List[Dict]:
    if not os.path.exists(qa_path):
        raise FileNotFoundError(f"Custom QA file not found at {qa_path}")
    with open(qa_path, "r", encoding="utf-8") as f:
        return json.load(f)
