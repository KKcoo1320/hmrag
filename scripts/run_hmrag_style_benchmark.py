from __future__ import annotations

import argparse
import json
import math
import pickle
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, TypedDict

from langgraph.graph import END, StateGraph

from wtb.sdk import WTBTestBench, WorkflowProject


ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = ROOT / "med_qa_dataset" / "data_clean"
QUESTION_PATH = DATASET_ROOT / "questions" / "US" / "4_options" / "phrases_no_exclude_test.jsonl"
TEXTBOOK_DIR = DATASET_ROOT / "textbooks" / "en"
OUTPUT_DIR = ROOT / "benchmark_outputs" / "hmrag_style_medqa"
CACHE_PATH = OUTPUT_DIR / "corpus_cache.pkl"
TOKEN_RE = re.compile(r"[a-z0-9]+")


class QAState(TypedDict, total=False):
    question: str
    options: Dict[str, str]
    answer_idx: str
    answer: str
    meta_info: str
    metamap_phrases: List[str]
    query_tokens: List[str]
    sub_queries: List[Dict[str, Any]]
    retrieved_chunks: List[Dict[str, Any]]
    retrieval_trace: List[Dict[str, Any]]
    selected_contexts: List[Dict[str, Any]]
    predicted_idx: str
    predicted_answer: str
    confidence_margin: float
    correct: bool
    accuracy: float
    overall_score: float
    top_contexts: List[str]


@dataclass
class CorpusChunk:
    chunk_id: str
    source: str
    text: str
    token_counts: Counter
    norm: float


@dataclass
class CorpusIndex:
    chunks: List[CorpusChunk]
    idf: Dict[str, float]
    source_token_counts: Dict[str, Counter]
    source_norms: Dict[str, float]


_CORPUS_INDEX: CorpusIndex | None = None


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


def tfidf_counts(tokens: List[str], idf: Dict[str, float]) -> Counter:
    counts = Counter(tokens)
    return Counter({token: count * idf.get(token, 1.0) for token, count in counts.items()})


def cosine_similarity(left: Counter, right: Counter, right_norm: float) -> float:
    if not left or not right:
        return 0.0
    left_norm = math.sqrt(sum(v * v for v in left.values())) or 1.0
    dot = 0.0
    for token, value in left.items():
        dot += value * right.get(token, 0.0)
    return dot / (left_norm * right_norm)


def build_corpus_index(force_rebuild: bool = False) -> CorpusIndex:
    if not force_rebuild and CACHE_PATH.exists():
        with CACHE_PATH.open("rb") as fh:
            return pickle.load(fh)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    chunks: List[CorpusChunk] = []
    source_token_buckets: Dict[str, Counter] = defaultdict(Counter)
    docs = sorted(TEXTBOOK_DIR.glob("*.txt"))
    for doc in docs:
        text = doc.read_text(encoding="utf-8", errors="ignore")
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        chunk_index = 0
        for paragraph in paragraphs:
            tokens = tokenize(paragraph)
            if len(tokens) < 20:
                continue
            window = 140
            stride = 110
            for start in range(0, len(tokens), stride):
                token_slice = tokens[start:start + window]
                if len(token_slice) < 20:
                    continue
                chunk_text = " ".join(token_slice)
                counts = Counter(token_slice)
                norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
                chunks.append(
                    CorpusChunk(
                        chunk_id=f"{doc.stem}:{chunk_index}",
                        source=doc.name,
                        text=chunk_text,
                        token_counts=counts,
                        norm=norm,
                    )
                )
                source_token_buckets[doc.name].update(token_slice)
                chunk_index += 1
                if start + window >= len(tokens):
                    break

    df = Counter()
    for chunk in chunks:
        df.update(chunk.token_counts.keys())

    total_docs = max(len(chunks), 1)
    idf = {
        token: math.log((1 + total_docs) / (1 + freq)) + 1.0
        for token, freq in df.items()
    }
    source_norms = {
        source: math.sqrt(sum(v * v for v in counts.values())) or 1.0
        for source, counts in source_token_buckets.items()
    }

    index = CorpusIndex(
        chunks=chunks,
        idf=idf,
        source_token_counts=dict(source_token_buckets),
        source_norms=source_norms,
    )
    with CACHE_PATH.open("wb") as fh:
        pickle.dump(index, fh)
    return index


def get_corpus_index() -> CorpusIndex:
    global _CORPUS_INDEX
    if _CORPUS_INDEX is None:
        _CORPUS_INDEX = build_corpus_index()
    return _CORPUS_INDEX


def create_graph():
    graph = StateGraph(QAState)
    graph.add_node("decompose_query", decompose_query)
    graph.add_node("retrieve_candidates", retrieve_candidates)
    graph.add_node("route_and_select", route_and_select)
    graph.add_node("evaluate_prediction", evaluate_prediction)
    graph.set_entry_point("decompose_query")
    graph.add_edge("decompose_query", "retrieve_candidates")
    graph.add_edge("retrieve_candidates", "route_and_select")
    graph.add_edge("route_and_select", "evaluate_prediction")
    graph.add_edge("evaluate_prediction", END)
    return graph


def build_sub_queries(state: QAState, strategy: str) -> List[Dict[str, Any]]:
    question_tokens = tokenize(state["question"])
    sub_queries: List[Dict[str, Any]] = [
        {"kind": "question", "tokens": question_tokens},
    ]

    if strategy in {"hierarchical", "hybrid_router"}:
        for phrase in state.get("metamap_phrases", [])[:8]:
            phrase_tokens = tokenize(phrase)
            if len(phrase_tokens) >= 2:
                sub_queries.append({"kind": "phrase", "tokens": phrase_tokens})

    if strategy in {"option_conditioned", "hybrid_router"}:
        for key, option_text in state["options"].items():
            sub_queries.append(
                {
                    "kind": "option",
                    "option": key,
                    "tokens": question_tokens + tokenize(option_text),
                }
            )

    return sub_queries


def decompose_query(state: QAState) -> Dict[str, Any]:
    variant = state.get("_variant_config", {})
    strategy = variant.get("strategy", "hierarchical")
    query_tokens = tokenize(state["question"])
    return {
        "query_tokens": query_tokens,
        "sub_queries": build_sub_queries(state, strategy),
    }


def retrieve_candidates(state: QAState) -> Dict[str, Any]:
    index = get_corpus_index()
    variant = state.get("_variant_config", {})
    strategy = variant.get("strategy", "hierarchical")
    top_k = int(variant.get("top_k", 10))
    source_boost = float(variant.get("source_boost", 0.35))

    retrieved_by_chunk: Dict[str, Dict[str, Any]] = {}
    retrieval_trace: List[Dict[str, Any]] = []

    for sub_query in state.get("sub_queries", []):
        query_vector = tfidf_counts(sub_query["tokens"], index.idf)
        for chunk in index.chunks:
            chunk_score = cosine_similarity(query_vector, chunk.token_counts, chunk.norm)
            if chunk_score <= 0:
                continue

            source_score = 0.0
            if strategy in {"hierarchical", "hybrid_router"}:
                source_counts = index.source_token_counts.get(chunk.source, Counter())
                source_norm = index.source_norms.get(chunk.source, 1.0)
                source_score = cosine_similarity(query_vector, source_counts, source_norm)

            combined = chunk_score + source_boost * source_score
            existing = retrieved_by_chunk.get(chunk.chunk_id)
            if existing is None or combined > existing["score"]:
                retrieved_by_chunk[chunk.chunk_id] = {
                    "chunk_id": chunk.chunk_id,
                    "source": chunk.source,
                    "text": chunk.text,
                    "score": combined,
                    "chunk_score": chunk_score,
                    "source_score": source_score,
                    "matched_by": sub_query["kind"],
                }
            retrieval_trace.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "matched_by": sub_query["kind"],
                    "score": combined,
                }
            )

    retrieved = sorted(
        retrieved_by_chunk.values(),
        key=lambda item: item["score"],
        reverse=True,
    )[:top_k]

    return {
        "retrieved_chunks": retrieved,
        "retrieval_trace": retrieval_trace[: top_k * 6],
        "top_contexts": [item["text"] for item in retrieved[:3]],
    }


def route_and_select(state: QAState) -> Dict[str, Any]:
    index = get_corpus_index()
    variant = state.get("_variant_config", {})
    strategy = variant.get("strategy", "hierarchical")
    contexts = state.get("retrieved_chunks", [])
    question_tokens = state.get("query_tokens", [])

    if not contexts:
        first_key = sorted(state["options"].keys())[0]
        return {
            "selected_contexts": [],
            "predicted_idx": first_key,
            "predicted_answer": state["options"][first_key],
            "confidence_margin": 0.0,
        }

    aggregated_context = Counter()
    source_votes = Counter()
    for ctx in contexts:
        for token in tokenize(ctx["text"]):
            aggregated_context[token] += ctx["score"]
        source_votes[ctx["source"]] += ctx["score"]

    option_rankings: List[tuple[float, str, str]] = []
    for key, option_text in state["options"].items():
        option_tokens = tokenize(option_text)
        option_vector = tfidf_counts(question_tokens + option_tokens, index.idf)

        lexical_score = sum(aggregated_context.get(token, 0.0) for token in option_tokens)
        best_context_alignment = 0.0
        supporting_sources = 0.0
        for ctx in contexts:
            ctx_counts = Counter(tokenize(ctx["text"]))
            ctx_norm = math.sqrt(sum(v * v for v in ctx_counts.values())) or 1.0
            alignment = cosine_similarity(option_vector, ctx_counts, ctx_norm)
            best_context_alignment = max(best_context_alignment, alignment)
            if any(token in ctx_counts for token in option_tokens):
                supporting_sources += source_votes[ctx["source"]]

        if strategy == "hierarchical":
            final_score = lexical_score + 0.45 * best_context_alignment + 0.10 * supporting_sources
        elif strategy == "option_conditioned":
            final_score = 0.65 * lexical_score + 0.80 * best_context_alignment
        else:
            final_score = 0.75 * lexical_score + 0.60 * best_context_alignment + 0.08 * supporting_sources

        option_rankings.append((final_score, key, option_text))

    option_rankings.sort(key=lambda item: item[0], reverse=True)
    best = option_rankings[0]
    runner_up = option_rankings[1][0] if len(option_rankings) > 1 else 0.0

    selected_contexts = sorted(contexts, key=lambda item: item["score"], reverse=True)[:4]
    return {
        "selected_contexts": selected_contexts,
        "predicted_idx": best[1],
        "predicted_answer": best[2],
        "confidence_margin": best[0] - runner_up,
    }


def evaluate_prediction(state: QAState) -> Dict[str, Any]:
    correct = state.get("predicted_idx") == state.get("answer_idx")
    score = 1.0 if correct else 0.0
    return {
        "correct": correct,
        "accuracy": score,
        "overall_score": score,
    }


def load_questions(sample_size: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with QUESTION_PATH.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            rows.append(row)
            if len(rows) >= sample_size:
                break
    return rows


def run_benchmark(sample_size: int, force_rebuild: bool = False) -> Dict[str, Any]:
    if force_rebuild and CACHE_PATH.exists():
        CACHE_PATH.unlink()

    start_time = time.time()
    corpus = get_corpus_index()
    questions = load_questions(sample_size)

    bench = WTBTestBench.create(mode="development", data_dir=str(OUTPUT_DIR / "wtb_data"))
    project = WorkflowProject(
        name=f"hmrag_style_benchmark_{int(time.time())}",
        graph_factory=create_graph,
        description="HM-RAG style decomposition/retrieval/decision benchmark on MedQA",
    )
    bench.register_project(project)

    variants = [
        {"name": "hierarchical", "config": {"strategy": "hierarchical", "top_k": 10, "source_boost": 0.35}},
        {"name": "option_conditioned", "config": {"strategy": "option_conditioned", "top_k": 8, "source_boost": 0.10}},
        {"name": "hybrid_router", "config": {"strategy": "hybrid_router", "top_k": 10, "source_boost": 0.25}},
    ]

    results: Dict[str, Any] = {
        "sample_size": sample_size,
        "corpus_chunks": len(corpus.chunks),
        "textbook_files": len(list(TEXTBOOK_DIR.glob("*.txt"))),
        "variants": {},
        "duration_seconds": 0.0,
        "implementation_note": (
            "This is a WTB-native HM-RAG style adaptation based on the public hierarchical "
            "decomposition/retrieval/decision design, not a direct execution of the upstream repository."
        ),
    }

    for variant in variants:
        name = variant["name"]
        variant_failures: List[Dict[str, Any]] = []
        correct = 0

        for idx, row in enumerate(questions):
            execution = bench.run(
                project=project.name,
                initial_state=row,
                variant_config=variant["config"],
            )
            final_state = bench.get_state(execution.id).workflow_variables
            is_correct = bool(final_state.get("correct"))
            correct += int(is_correct)

            if not is_correct:
                variant_failures.append(
                    {
                        "question_number": idx + 1,
                        "question": row["question"],
                        "gold_idx": row["answer_idx"],
                        "gold_answer": row["answer"],
                        "predicted_idx": final_state.get("predicted_idx"),
                        "predicted_answer": final_state.get("predicted_answer"),
                        "confidence_margin": final_state.get("confidence_margin"),
                        "meta_info": row.get("meta_info"),
                        "top_contexts": final_state.get("top_contexts", []),
                        "selected_contexts": final_state.get("selected_contexts", []),
                        "options": row["options"],
                    }
                )

        accuracy = correct / len(questions) if questions else 0.0
        results["variants"][name] = {
            "accuracy": accuracy,
            "correct": correct,
            "incorrect": len(questions) - correct,
            "failures": variant_failures,
        }

    results["duration_seconds"] = time.time() - start_time
    return results


def write_reports(results: Dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = OUTPUT_DIR / "summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = [
        "# HM-RAG Style MedQA Benchmark",
        "",
        results["implementation_note"],
        "",
        f"- Sample size: {results['sample_size']}",
        f"- Textbook files: {results['textbook_files']}",
        f"- Corpus chunks: {results['corpus_chunks']}",
        f"- Duration (s): {results['duration_seconds']:.2f}",
        "",
        "## Variant Results",
        "",
    ]

    for name, info in results["variants"].items():
        lines.append(f"### {name}")
        lines.append(f"- Accuracy: {info['accuracy']:.3f} ({info['correct']}/{results['sample_size']})")
        lines.append(f"- Failure count: {info['incorrect']}")
        lines.append("")
        lines.append("#### Example Failure Cases")
        lines.append("")
        for failure in info["failures"][:5]:
            lines.append(f"- Q{failure['question_number']}: predicted `{failure['predicted_idx']}` but gold was `{failure['gold_idx']}`")
            lines.append(f"  Question: {failure['question']}")
            lines.append(f"  Gold: {failure['gold_answer']}")
            lines.append(f"  Predicted: {failure['predicted_answer']}")
        lines.append("")

        failure_path = OUTPUT_DIR / f"failures_{name}.json"
        failure_path.write_text(json.dumps(info["failures"], indent=2), encoding="utf-8")

    (OUTPUT_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an HM-RAG style MedQA benchmark with WTB.")
    parser.add_argument("--sample-size", type=int, default=50, help="Number of test examples to run.")
    parser.add_argument("--force-rebuild", action="store_true", help="Rebuild the textbook corpus cache.")
    args = parser.parse_args()

    results = run_benchmark(sample_size=args.sample_size, force_rebuild=args.force_rebuild)
    write_reports(results)

    print(json.dumps({
        "sample_size": results["sample_size"],
        "duration_seconds": round(results["duration_seconds"], 2),
        "variants": {
            name: {
                "accuracy": round(info["accuracy"], 4),
                "incorrect": info["incorrect"],
            }
            for name, info in results["variants"].items()
        },
        "output_dir": str(OUTPUT_DIR),
    }, indent=2))


if __name__ == "__main__":
    main()
