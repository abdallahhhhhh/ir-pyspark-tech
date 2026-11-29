import os
import math


def load_documents(dataset_dir="data/tech"):
    docs = {}
    if os.path.isdir(dataset_dir):
        for filename in sorted(os.listdir(dataset_dir)):
            if filename.endswith(".txt"):
                doc_id = filename[:-4]
                filepath = os.path.join(dataset_dir, filename)
                with open(filepath, "r", encoding="utf-8") as f:
                    docs[doc_id] = " ".join(f.read().strip().lower().split())

    if not docs:
        docs = {
            "d1": "machine learning",
            "d2": "machine learning improves data processing",
            "d3": "data science tools support analysis",
            "d4": "artificial intelligence powers smart systems",
            "d5": "machine learning machine models support data science and machine learning",
            "d6": "cloud computing supports data storage",
            "d7": "artificial intelligence uses machine learning models",
            "d8": "data science explores data analytics through research computing systems",
            "d9": "cloud computing cloud storage supports data systems",
            "d10": "machine learning models improve machine learning applications research data systems",
        }
    return docs


def build_positional_index(docs, doc_ids):
    pos_index = {}
    for d in doc_ids:
        tokens = docs[d].split()
        for pos, token in enumerate(tokens, 1):
            pos_index.setdefault(token, {}).setdefault(d, []).append(pos)
    return dict(sorted(pos_index.items()))


def build_vsm(pos_index, doc_ids):
    terms = list(pos_index.keys())
    n_docs = len(doc_ids)

    raw_tf = {t: {d: len(pos_index[t].get(d, [])) for d in doc_ids} for t in terms}
    df = {t: len(pos_index[t]) for t in terms}
    idf = {t: math.log10(n_docs / df[t]) if df[t] > 0 else 0.0 for t in terms}
    weighted_tf = {
        t: {
            d: (1.0 + math.log10(raw_tf[t][d])) if raw_tf[t][d] > 0 else 0.0
            for d in doc_ids
        }
        for t in terms
    }
    tfidf = {t: {d: weighted_tf[t][d] * idf[t] for d in doc_ids} for t in terms}
    doc_lengths = {
        d: math.sqrt(sum(tfidf[t][d] ** 2 for t in terms)) for d in doc_ids
    }
    norm_tfidf = {
        t: {
            d: (tfidf[t][d] / doc_lengths[d]) if doc_lengths[d] > 0 else 0.0
            for d in doc_ids
        }
        for t in terms
    }
    return raw_tf, df, idf, weighted_tf, tfidf, doc_lengths, norm_tfidf


def find_phrase_matches(phrase, pos_index, doc_ids):
    q_terms = phrase.strip().lower().split()
    matches = []
    for d in doc_ids:
        if all(t in pos_index and d in pos_index[t] for t in q_terms):
            pos_lists = [pos_index[t][d] for t in q_terms]
            start_positions = []
            for start_pos in pos_lists[0]:
                if all((start_pos + i) in pos_lists[i] for i in range(1, len(q_terms))):
                    start_positions.append(start_pos)
            if start_positions:
                ranges = [f"{sp}-{sp + len(q_terms) - 1}" for sp in start_positions]
                matches.append((d, start_positions, ranges))
    return matches, q_terms


def score_documents(q_terms, candidate_docs, idf, norm_tfidf):
    if not q_terms or not candidate_docs:
        return {}, 0.0, {}

    unique_terms = sorted(set(q_terms))
    q_raw = {t: q_terms.count(t) for t in unique_terms}
    q_wtf = {t: 1.0 + math.log10(q_raw[t]) for t in unique_terms}
    q_tfidf = {t: q_wtf[t] * idf.get(t, 0.0) for t in unique_terms}
    q_len = math.sqrt(sum(val ** 2 for val in q_tfidf.values()))
    q_norm = {t: (val / q_len) if q_len > 0 else 0.0 for t, val in q_tfidf.items()}

    scores = {}
    for d in candidate_docs:
        scores[d] = sum(
            q_norm[t] * norm_tfidf.get(t, {}).get(d, 0.0) for t in unique_terms
        )

    ranked = dict(sorted(scores.items(), key=lambda item: item[1], reverse=True))
    return ranked, q_len, q_norm


def print_phrase_step(step_num, phrase, pos_index, doc_ids, idf, norm_tfidf):
    matches, q_terms = find_phrase_matches(phrase, pos_index, doc_ids)
    matched_ids = [m[0] for m in matches]
    ranked, q_len, _ = score_documents(q_terms, matched_ids, idf, norm_tfidf)

    print(f"=== Step {step_num}: Phrase Query '{phrase}' ===")
    for d, starts, ranges in matches:
        s_str = ", ".join(map(str, starts))
        r_str = ", ".join(ranges)
        print(f"  {d} | starting positions: {s_str} | ranges: {r_str}")
    print(f"  Matched documents: {matched_ids}")
    print(f"  Query vector length: {q_len:.6f}")
    for d, score in ranked.items():
        print(f"  Similarity {d}: {score:.4f}")
    rank_label = " > ".join(ranked.keys()) if ranked else "None"
    print(f"  Ranking: {rank_label}\n")
    return matched_ids, q_terms


def main():
    docs = load_documents()
    doc_ids = sorted(
        docs.keys(),
        key=lambda x: int(x[1:]) if len(x) > 1 and x[1:].isdigit() else x,
    )
    pos_index = build_positional_index(docs, doc_ids)
    _, _, idf, _, _, _, norm_tfidf = build_vsm(pos_index, doc_ids)

    print("============================================================")
    print("   TECHNOLOGY VERSION — PART B (STEPS 6 TO 10) EXECUTION   ")
    print("============================================================\n")

    p1_docs, p1_terms = print_phrase_step(
        "6 & 7a", "machine learning", pos_index, doc_ids, idf, norm_tfidf
    )
    p2_docs, p2_terms = print_phrase_step(
        "6 & 7b", "data science", pos_index, doc_ids, idf, norm_tfidf
    )

    and_docs = [d for d in doc_ids if d in p1_docs and d in p2_docs]
    and_ranked, and_q_len, _ = score_documents(
        p1_terms + p2_terms, and_docs, idf, norm_tfidf
    )
    print("=== Step 8 & 10: Boolean AND ('machine learning AND data science') ===")
    print(f"  Matched documents: {and_docs}")
    print(f"  Query vector length: {and_q_len:.6f}")
    for d, score in and_ranked.items():
        print(f"  Similarity {d}: {score:.4f}")
    and_rank_label = " > ".join(and_ranked.keys()) if and_ranked else "None"
    print(f"  Ranking: {and_rank_label}\n")

    and_not_docs = [d for d in doc_ids if d in p1_docs and d not in p2_docs]
    and_not_ranked, and_not_q_len, _ = score_documents(
        p1_terms, and_not_docs, idf, norm_tfidf
    )
    print(
        "=== Step 9 & 10: Boolean AND NOT ('machine learning AND NOT data science') ==="
    )
    print(f"  Matched documents: {and_not_docs}")
    print(f"  Query vector length: {and_not_q_len:.6f}")
    for d, score in and_not_ranked.items():
        print(f"  Similarity {d}: {score:.4f}")
    and_not_rank_label = " > ".join(and_not_ranked.keys()) if and_not_ranked else "None"
    print(f"  Ranking: {and_not_rank_label}\n")


if __name__ == "__main__":
    main()