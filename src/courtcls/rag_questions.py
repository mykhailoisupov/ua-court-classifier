"""Write the retrieval evaluation set: one question per ruling of the corpus, with the ruling's id
as the relevant document and a reference answer (what the court decided).

    uv run --group rag python -m courtcls.rag_questions     # writes data/eval/rag_questions.jsonl

The questions are written by an LLM (config.RagConfig.generator, a stronger model than the one
that answers) from prompts/rag_question.txt, and must be read by a person before use. A question
that copies five words in a row from its ruling is dropped and the next ruling is used: copied
words make retrieval a string match and the metrics saturate.
"""

import json
import re
from pathlib import Path

from courtcls.config import RagConfig
from courtcls.llm import LLM, file_sha256, parse_json, render, usage_metrics
from courtcls.rag import corpus

COPY_WORDS = 5


def copied(question: str, body: str, n: int = COPY_WORDS) -> list[str]:
    """The n-word sequences of the question that also occur in the ruling."""
    words = re.findall(r"\w+", question.lower())
    doc = " " + " ".join(re.findall(r"\w+", body.lower())) + " "
    grams = {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}
    return sorted(g for g in grams if f" {g} " in doc)


def main() -> None:
    cfg = RagConfig()
    docs, data_version = corpus(cfg.retrieval)
    docs = docs.sample(frac=1, random_state=cfg.retrieval.seed).reset_index(drop=True)
    llm = LLM(cfg.generator)
    kept, dropped, calls = [], [], []
    for start in range(0, len(docs), cfg.n_questions):
        if len(kept) >= cfg.n_questions:
            break
        batch = docs.iloc[start:start + cfg.n_questions]
        prompts = [render(cfg.question_prompt, text=body[:cfg.question_doc_chars])
                   for body in batch.text]
        replies = llm.map(prompts, cfg.question_max_tokens, json_mode=True)
        calls += replies
        for (doc_id, body), reply in zip(zip(batch.doc_id, batch.text, strict=True), replies,
                                         strict=True):
            item = parse_json(reply.text)
            question, answer = item.get("question", ""), item.get("answer", "")
            overlap = copied(question, body)
            if not question or not answer or overlap:
                dropped.append({"doc_id": doc_id, "question": question, "copied": overlap})
            elif len(kept) < cfg.n_questions:
                kept.append({"qid": f"q{len(kept) + 1:02d}", "doc_id": doc_id,
                             "question": question, "reference": answer})

    out = Path(cfg.questions)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"generator": cfg.generator.model,
            "prompt_sha256": file_sha256(cfg.question_prompt), "data_version": data_version}
    out.write_text("".join(json.dumps({**q, **meta}, ensure_ascii=False) + "\n" for q in kept))
    for q in kept:
        print(f"{q['qid']} [{q['doc_id']}] {q['question']}\n    -> {q['reference']}")
    for d in dropped:
        print(f"dropped [{d['doc_id']}] copied {d['copied'][:2]}: {d['question'][:120]}")
    usage = usage_metrics(calls, cfg.generator)
    print(f"{len(kept)} questions written to {out}, {len(dropped)} dropped; "
          f"cost ${usage['cost_usd']:.3f}")


if __name__ == "__main__":
    main()
