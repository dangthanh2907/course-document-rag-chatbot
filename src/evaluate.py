import re
import json
import string
from collections import Counter
from typing import List, Dict
from tqdm import tqdm


def normalize_answer(s: str) -> str:
    s = re.sub(r'\[Source[^\]]*\]', '', s)

    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def compute_exact_match(prediction: str, ground_truths: List[str]) -> float:
    norm_pred = normalize_answer(prediction)
    return max(float(norm_pred == normalize_answer(gt)) for gt in ground_truths)


def compute_f1(prediction: str, ground_truths: List[str]) -> float:
    norm_pred = normalize_answer(prediction)
    pred_tokens = norm_pred.split()

    best_f1 = 0.0
    for gt in ground_truths:
        gt_tokens = normalize_answer(gt).split()
        if len(pred_tokens) == 0 or len(gt_tokens) == 0:
            f1 = float(pred_tokens == gt_tokens)
        else:
            common = Counter(pred_tokens) & Counter(gt_tokens)
            num_same = sum(common.values())
            if num_same == 0:
                f1 = 0.0
            else:
                precision = num_same / len(pred_tokens)
                recall = num_same / len(gt_tokens)
                f1 = (2 * precision * recall) / (precision + recall)
        best_f1 = max(best_f1, f1)
    return best_f1


def compute_recall_at_k(
    retrieved_chunks: List[Dict],
    ground_truth_evidence: List[str],
    k: int = 5
) -> float:
    top_k_texts = [normalize_answer(c["text"]) for c in retrieved_chunks[:k]]
    if not ground_truth_evidence:
        return 0.0

    for ev in ground_truth_evidence:
        norm_ev = normalize_answer(ev)
        ev_tokens = set(norm_ev.split())
        if not ev_tokens:
            continue

        for chunk_text in top_k_texts:
            if norm_ev in chunk_text or chunk_text in norm_ev:
                return 1.0
            chunk_tokens = set(chunk_text.split())
            overlap_ratio = len(ev_tokens & chunk_tokens) / len(ev_tokens)
            if overlap_ratio >= 0.6:
                return 1.0
    return 0.0


def evaluate_pipeline(
    qa_pairs: List[Dict],
    retriever,
    generator,
    k_values: List[int] = [1, 3, 5],
    save_errors_path: str = None
) -> Dict:
    max_k = max(k_values)
    recall_scores = {k: [] for k in k_values}
    em_scores = []
    f1_scores = []
    detailed_logs = []

    for item in tqdm(qa_pairs, desc="Evaluating RAG Pipeline"):
        question = item["question"]
        ground_truths = item["answers"]
        evidence = item.get("evidence", [])

        retrieved = retriever.retrieve(question, top_k=max_k)
        gen_output = generator.generate(question, retrieved)
        prediction = gen_output["answer"]

        for k in k_values:
            r_k = compute_recall_at_k(retrieved, evidence, k=k)
            recall_scores[k].append(r_k)

        em = compute_exact_match(prediction, ground_truths)
        f1 = compute_f1(prediction, ground_truths)
        em_scores.append(em)
        f1_scores.append(f1)

        detailed_logs.append({
            "question_id": item.get("question_id", ""),
            "question": question,
            "ground_truths": ground_truths,
            "prediction": prediction,
            "em": em,
            "f1": f1,
            f"recall@{max_k}": recall_scores[max_k][-1],
            "top_retrieved_source": retrieved[0]["text"][:300] if retrieved else ""
        })

    summary = {
        "num_samples": len(qa_pairs),
        "Exact_Match": round(sum(em_scores) / len(em_scores) * 100, 2),
        "F1_Score": round(sum(f1_scores) / len(f1_scores) * 100, 2),
    }
    for k in k_values:
        summary[f"Recall@{k}"] = round(sum(recall_scores[k]) / len(recall_scores[k]) * 100, 2)

    if save_errors_path:
        sorted_logs = sorted(detailed_logs, key=lambda x: (x[f"recall@{max_k}"], x["f1"]))
        with open(save_errors_path, "w", encoding="utf-8") as f:
            json.dump(sorted_logs, f, indent=2, ensure_ascii=False)

    return summary
