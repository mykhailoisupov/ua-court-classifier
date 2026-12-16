"""Evaluate retrieval and answers on the evaluation set, logged as one MLflow run.

    make rag-eval                           # = uv run --group rag python -m courtcls.llm.rag_eval
    make rag-eval ARGS="--chunk-size 400"   # needs `make index ARGS="--chunk-size 400"` first

For each question: embed it, retrieve the top-k chunks from pgvector, answer from them with
prompts/rag_answer.txt, and grade the answer against the reference with prompts/rag_judge.txt.
Retrieval metrics: hit rate at k and MRR, the relevant document being the ruling the question
was written from. Answer metric: the judge's mean score (0-2) divided by 2. Many rulings end
the same way, so the judge also rewards a right-sounding answer taken from the wrong ruling;
grounded_answer_score counts the score only when the answer cites the relevant ruling. Also
logged: how often the answer cites the relevant ruling, how often it cites a ruling that was
not retrieved, and tokens, cost and p50/p95 latency of every stage.
"""

import argparse
import json
import re
import time
from dataclasses import asdict
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from courtcls.config import RAG_EXPERIMENT, RagConfig
from courtcls.data import pipeline
from courtcls.llm.client import LLM, file_sha256, parse_json, render, usage_metrics
from courtcls.llm.rag import (
    Embedder,
    add_overrides,
    apply_overrides,
    connect,
    index_info,
    index_key,
    retrieve,
)
from courtcls.training.train import flatten, git_commit

CITATION = re.compile(r"\[(\d{5,})\]")
NOT_FOUND = "не знайдено"


def first_rank(relevant: str, chunks: list[dict]) -> int | None:
    """1-based position of the first retrieved chunk of the relevant ruling."""
    return next((i + 1 for i, c in enumerate(chunks) if c["doc_id"] == relevant), None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_overrides(ap)
    ap.add_argument("--limit", type=int, default=0, help="only the first n questions")
    args = ap.parse_args()
    cfg = RagConfig()
    rcfg = apply_overrides(cfg.retrieval, args)
    questions = pd.read_json(cfg.questions, lines=True, dtype={"doc_id": str})
    if args.limit:
        questions = questions.head(args.limit)

    # 1. The index these settings describe must exist (`make index` builds it).
    data_version = pipeline.data_version(Path.cwd())
    key = index_key(rcfg, data_version)
    con = connect()
    info = index_info(con, key)
    if info is None:
        raise SystemExit(f"no index {key} for these settings and data {data_version}: "
                         "run make index with the same settings")

    # 2. Retrieval, timed per question (embedding + search).
    embedder = Embedder(rcfg)
    retrieved, retrieval_s = [], []
    for question in questions.question:
        start = time.perf_counter()
        retrieved.append(retrieve(con, key, embedder.queries([question])[0], rcfg.top_k))
        retrieval_s.append(time.perf_counter() - start)
    con.close()
    ranks = [first_rank(d, r) for d, r in zip(questions.doc_id, retrieved, strict=True)]

    # 3. Answers from the retrieved chunks, then the judge.
    answer_prompts = [render(cfg.answer_prompt, question=q, context="\n\n".join(
        f"[{c['doc_id']}] {c['content']}" for c in chunks))
        for q, chunks in zip(questions.question, retrieved, strict=True)]
    answers = LLM(cfg.llm).map(answer_prompts, cfg.answer_max_tokens)
    judge_prompts = [render(cfg.judge_prompt, question=q, reference=ref, answer=a.text)
                     for q, ref, a in zip(questions.question, questions.reference, answers,
                                          strict=True)]
    verdicts = LLM(cfg.judge).map(judge_prompts, cfg.judge_max_tokens, json_mode=True)
    scores = [parse_json(v.text).get("score") for v in verdicts]
    scores = [s if s in (0, 1, 2) else None for s in scores]

    # 4. Metrics.
    cited = [set(CITATION.findall(a.text)) for a in answers]
    retrieved_docs = [{c["doc_id"] for c in chunks} for chunks in retrieved]
    metrics = {f"hit_rate_at_{k}": float(np.mean([r is not None and r <= k for r in ranks]))
               for k in sorted({1, 3, rcfg.top_k}) if k <= rcfg.top_k}
    metrics["mrr"] = float(np.mean([1 / r if r else 0.0 for r in ranks]))
    graded = [s for s in scores if s is not None]
    metrics["answer_score"] = float(np.mean(graded) / 2) if graded else float("nan")
    metrics["grounded_answer_score"] = float(np.mean(
        [(s or 0) / 2 if d in c else 0.0
         for s, d, c in zip(scores, questions.doc_id, cited, strict=True)]))
    metrics["judge_invalid"] = float(len(scores) - len(graded))
    metrics["cites_relevant_rate"] = float(np.mean(
        [d in c for d, c in zip(questions.doc_id, cited, strict=True)]))
    metrics["cites_unretrieved_rate"] = float(np.mean(
        [bool(c - r) for c, r in zip(cited, retrieved_docs, strict=True)]))
    metrics["not_found_rate"] = float(np.mean([NOT_FOUND in a.text.lower() for a in answers]))
    metrics["retrieval_latency_p50_s"] = float(np.percentile(retrieval_s, 50))
    metrics["retrieval_latency_p95_s"] = float(np.percentile(retrieval_s, 95))
    metrics.update(usage_metrics(answers, cfg.llm, "answer_"))
    metrics.update(usage_metrics(verdicts, cfg.judge, "judge_"))
    metrics["cost_usd"] = metrics["answer_cost_usd"] + metrics["judge_cost_usd"]

    commit, dirty = git_commit()
    mlflow.set_experiment(RAG_EXPERIMENT)
    name = f"rag-chunk{rcfg.chunk_size}-overlap{rcfg.overlap}-k{rcfg.top_k}"
    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags({"data_version": data_version, "git_commit": commit,
                         "git_dirty": str(dirty).lower(), "component": "rag",
                         "index_key": key})
        mlflow.log_params({**flatten(asdict(cfg)), "index_docs": info["docs"],
                           "index_chunks": info["chunks"], "n_questions": len(questions),
                           "questions_sha256": file_sha256(cfg.questions),
                           "answer_prompt_sha256": file_sha256(cfg.answer_prompt),
                           "judge_prompt_sha256": file_sha256(cfg.judge_prompt),
                           "question_prompt_sha256": file_sha256(cfg.question_prompt)})
        for path in (cfg.answer_prompt, cfg.judge_prompt, cfg.question_prompt, cfg.questions):
            mlflow.log_artifact(path, "prompts" if path.startswith("prompts") else "eval")
        mlflow.log_metrics(metrics)
        mlflow.log_table(pd.DataFrame({
            "qid": questions.qid, "doc_id": questions.doc_id, "question": questions.question,
            "reference": questions.reference, "rank": [r or 0 for r in ranks],
            "retrieved": [",".join(c["doc_id"] for c in chunks) for chunks in retrieved],
            "answer": [a.text for a in answers], "score": scores,
            "judge": [v.text for v in verdicts],
            "answer_latency_s": [a.latency_s for a in answers]}), "results.json")

    for k in sorted(metrics):
        print(f"{k:28s} {metrics[k]:.4f}")
    print(json.dumps({"run_id": run.info.run_id, "index_key": key, "git_commit": commit}))


if __name__ == "__main__":
    main()
