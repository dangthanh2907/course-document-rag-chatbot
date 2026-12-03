import torch
from typing import List, Dict
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig


class RAGGenerator:
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        use_4bit: bool = False,
        device: str = "cuda"
    ):
        self.model_name = model_name
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        if use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=bnb_config,
                device_map="auto"
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.bfloat16,
                device_map="auto"
            )
        self.model.eval()

    def _format_context(self, retrieved_chunks: List[Dict]) -> str:
        context_blocks = []
        for idx, chunk in enumerate(retrieved_chunks, start=1):
            block = (
                f"[Source {idx}] (Document: {chunk['title']} | ID: {chunk['chunk_id']})\n"
                f"{chunk['text']}"
            )
            context_blocks.append(block)
        return "\n\n".join(context_blocks)

    def generate(
        self,
        question: str,
        retrieved_chunks: List[Dict],
        max_new_tokens: int = 256
    ) -> Dict:
        context_str = self._format_context(retrieved_chunks)

        system_prompt = (
            "You are an academic teaching assistant for an Advanced Artificial Intelligence course. "
            "Answer the student's question strictly using ONLY the provided context sources. "
            "Rules:\n"
            "1. Every factual claim must include an inline citation like [Source 1] or [Source 2].\n"
            "2. Keep the answer concise, accurate, and directly aligned with the source wording.\n"
            "3. If the answer cannot be found in the provided sources, reply exactly: "
            "'I cannot find the answer in the provided course documents.'"
        )

        user_prompt = (
            f"Context Sources:\n{context_str}\n\n"
            f"Question: {question}\n\n"
            f"Answer (with inline citations):"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        text_input = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        model_inputs = self.tokenizer([text_input], return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            generated_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id
            )

        generated_ids = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        answer = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

        return {
            "question": question,
            "answer": answer,
            "sources": retrieved_chunks
        }
