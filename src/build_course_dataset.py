import os
import json
from src.data_loader import load_qasper_split


def create_course_materials_and_50_qa(
    docs_dir: str = "data/course_docs",
    qa_output_path: str = "data/custom_50_qa.json"
):
    os.makedirs(docs_dir, exist_ok=True)
    os.makedirs(os.path.dirname(qa_output_path), exist_ok=True)

    documents, qa_pairs = load_qasper_split(split="test", max_papers=100)

    selected_docs = []
    curated_50_qa = []

    for doc in documents:
        doc_qas = [q for q in qa_pairs if q["doc_id"] == doc["doc_id"]]
        if len(doc_qas) >= 4 and len(selected_docs) < 12:
            selected_docs.append(doc)
            safe_filename = f"Lecture_{len(selected_docs):02d}_{doc['doc_id']}.txt"
            filepath = os.path.join(docs_dir, safe_filename)
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(f"COURSE READING MATERIAL - LECTURE {len(selected_docs)}\n")
                f.write(f"Topic: {doc['title']}\n")
                f.write("=" * 60 + "\n\n")
                f.write(doc["text"])

            for q in doc_qas:
                if len(curated_50_qa) < 50:
                    curated_50_qa.append({
                        "question_id": f"custom_qa_{len(curated_50_qa) + 1:02d}",
                        "course_file": safe_filename,
                        "doc_id": doc["doc_id"],
                        "question": q["question"],
                        "answers": q["answers"],
                        "evidence": q["evidence"]
                    })

        if len(curated_50_qa) >= 50:
            break

    with open(qa_output_path, "w", encoding="utf-8") as f:
        json.dump(curated_50_qa, f, indent=2, ensure_ascii=False)

    print(f"Created {len(selected_docs)} course documents in '{docs_dir}'.")
    print(f"Saved {len(curated_50_qa)} curated QA pairs to '{qa_output_path}'.")


if __name__ == "__main__":
    create_course_materials_and_50_qa()
