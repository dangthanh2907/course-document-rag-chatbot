import os
import gc
import json
import torch
from src.data_loader import load_qasper_split, load_local_course_docs, load_custom_qa
from src.chunking import chunk_documents
from src.retriever import BM25Retriever, DenseFaissRetriever
from src.generator import RAGGenerator
from src.evaluate import evaluate_pipeline
from src.build_course_dataset import create_course_materials_and_50_qa


def clear_gpu_memory(*objs):
    for obj in objs:
        del obj
    gc.collect()
    torch.cuda.empty_cache()


def main():
    os.makedirs("results", exist_ok=True)

    if not os.path.exists("data/custom_50_qa.json"):
        create_course_materials_and_50_qa()

    print("Loading QASPER dataset splits...")
    train_docs, train_qas = load_qasper_split(split="train", max_papers=30)
    val_docs, val_qas = load_qasper_split(split="validation", max_papers=20)
    test_docs, test_qas = load_qasper_split(split="test", max_papers=40)

    print(f"Dataset Stats -> Train QAs: {len(train_qas)} | Val QAs: {len(val_qas)} | Test QAs: {len(test_qas)}")

    # Use 4-bit quantization so Qwen2.5-7B uses ~5.5GB VRAM, leaving plenty of room for BGE & Reranker
    generator = RAGGenerator(model_name="Qwen/Qwen2.5-7B-Instruct", use_4bit=True)

    print("\n--- Validation Set Tuning (Chunk Size) ---")
    val_results = {}
    for c_size in [512, 1024]:
        val_chunks = chunk_documents(val_docs, chunk_size=c_size, chunk_overlap=128)
        val_retriever = DenseFaissRetriever(val_chunks, use_reranker=True)
        res = evaluate_pipeline(val_qas[:40], val_retriever, generator, k_values=[1, 3, 5])
        val_results[f"chunk_size_{c_size}"] = res
        print(f"Val (chunk_size={c_size}): {res}")
        clear_gpu_memory(val_retriever)

    best_chunk_size = 512 if val_results["chunk_size_512"]["F1_Score"] >= val_results["chunk_size_1024"]["F1_Score"] else 1024
    print(f"Selected optimal chunk_size = {best_chunk_size} based on validation F1.")

    print("\n--- Evaluating on Public QASPER Test Split ---")
    test_chunks = chunk_documents(test_docs, chunk_size=best_chunk_size, chunk_overlap=128)
    test_qas_subset = test_qas[:80]

    bm25_test_retriever = BM25Retriever(test_chunks)
    baseline_test_metrics = evaluate_pipeline(test_qas_subset, bm25_test_retriever, generator)

    main_test_retriever = DenseFaissRetriever(test_chunks, use_reranker=True)
    main_test_metrics = evaluate_pipeline(test_qas_subset, main_test_retriever, generator)
    clear_gpu_memory(main_test_retriever)

    print("\n--- Evaluating on 50 Hand-Made Course QA Pairs ---")
    course_docs = load_local_course_docs("data/course_docs")
    custom_50_qas = load_custom_qa("data/custom_50_qa.json")
    course_chunks = chunk_documents(course_docs, chunk_size=best_chunk_size, chunk_overlap=128)

    bm25_course_retriever = BM25Retriever(course_chunks)
    baseline_50qa_metrics = evaluate_pipeline(custom_50_qas, bm25_course_retriever, generator)

    main_course_retriever = DenseFaissRetriever(course_chunks, use_reranker=True)
    main_50qa_metrics = evaluate_pipeline(
        custom_50_qas,
        main_course_retriever,
        generator,
        save_errors_path="results/error_analysis_50qa.json"
    )
    clear_gpu_memory(main_course_retriever)

    all_results = {
        "validation_tuning": val_results,
        "public_test_split": {
            "Baseline_BM25": baseline_test_metrics,
            "Main_FAISS_BGE_Rerank": main_test_metrics
        },
        "custom_50_course_qa": {
            "Baseline_BM25": baseline_50qa_metrics,
            "Main_FAISS_BGE_Rerank": main_50qa_metrics
        }
    }

    with open("results/results_summary.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print("\n=== FINAL EXPERIMENT SUMMARY ===")
    print(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    main()
