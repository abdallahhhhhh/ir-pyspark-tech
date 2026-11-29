import glob
import math
import os
from pyspark.sql import SparkSession
from step2_positional_index import build_positional_index, doc_sort_key


def get_doc_ids(folder_path: str):
    pattern = os.path.join(folder_path, "*.txt")
    file_paths = sorted(glob.glob(pattern))
    doc_ids = [
        os.path.splitext(os.path.basename(p))[0] for p in file_paths
    ]
    return sorted(set(doc_ids), key=doc_sort_key)


def compute_ir_matrices(folder_path: str):
    pos_index = build_positional_index(folder_path)
    doc_ids = get_doc_ids(folder_path)
    n_docs = len(doc_ids)

    if n_docs == 0:
        raise ValueError(f"No documents found in {folder_path}")

    spark = (
        SparkSession.builder.appName("IR_Tech_Step3_TFIDF_Engine")
        .master("local[*]")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    index_items = list(pos_index.items())
    index_rdd = spark.sparkContext.parallelize(index_items)

    def compute_term_stats(item):
        term, docs_map = item
        df = len(docs_map)
        idf = math.log10(n_docs / df) if df > 0 else 0.0

        raw_tf_row = {}
        weighted_tf_row = {}
        tfidf_row = {}

        for d_id in doc_ids:
            positions = docs_map.get(d_id, [])
            raw_tf = float(len(positions))
            weighted_tf = (1.0 + math.log10(raw_tf)) if raw_tf > 0 else 0.0
            tfidf = weighted_tf * idf

            raw_tf_row[d_id] = raw_tf
            weighted_tf_row[d_id] = weighted_tf
            tfidf_row[d_id] = tfidf

        return (term, (df, idf, raw_tf_row, weighted_tf_row, tfidf_row))

    stats_rdd = index_rdd.map(compute_term_stats).sortByKey()
    stats_list = stats_rdd.collect()

    doc_sq_sums = {d_id: 0.0 for d_id in doc_ids}
    for _, (_, _, _, _, tfidf_row) in stats_list:
        for d_id in doc_ids:
            val = tfidf_row[d_id]
            doc_sq_sums[d_id] += val * val

    doc_lengths = {
        d_id: math.sqrt(doc_sq_sums[d_id]) for d_id in doc_ids
    }

    bc_lengths = spark.sparkContext.broadcast(doc_lengths)
    norm_rdd = (
        spark.sparkContext.parallelize(stats_list)
        .map(
            lambda row: (
                row[0],
                {
                    d_id: (
                        row[1][4][d_id] / bc_lengths.value[d_id]
                        if bc_lengths.value[d_id] > 0
                        else 0.0
                    )
                    for d_id in doc_ids
                },
            )
        )
        .sortByKey()
    )

    norm_list = norm_rdd.collect()
    spark.stop()

    raw_tf_matrix = {}
    weighted_tf_matrix = {}
    df_idf_table = {}
    tfidf_matrix = {}
    norm_tfidf_matrix = {}

    for term, (df, idf, r_row, w_row, t_row) in stats_list:
        df_idf_table[term] = {"df": df, "idf": idf}
        raw_tf_matrix[term] = r_row
        weighted_tf_matrix[term] = w_row
        tfidf_matrix[term] = t_row

    for term, n_row in norm_list:
        norm_tfidf_matrix[term] = n_row

    return {
        "doc_ids": doc_ids,
        "pos_index": pos_index,
        "raw_tf": raw_tf_matrix,
        "weighted_tf": weighted_tf_matrix,
        "df_idf": df_idf_table,
        "tfidf": tfidf_matrix,
        "doc_lengths": doc_lengths,
        "norm_tfidf": norm_tfidf_matrix,
    }


def print_matrix(title: str, matrix: dict, doc_ids: list, is_int: bool = False):
    print(f"\n=== {title} ===")
    header = f"{'Term':15s} | " + " | ".join(f"{d:8s}" for d in doc_ids)
    print(header)
    print("-" * len(header))
    for term, row in matrix.items():
        if is_int:
            vals = " | ".join(f"{int(row[d]):8d}" for d in doc_ids)
        else:
            vals = " | ".join(
                "0" if abs(row[d]) == 0.0 else f"{row[d]:8.4f}" for d in doc_ids
            )
        print(f"{term:15s} | {vals}")


if __name__ == "__main__":
    data_folder = os.path.join("data", "tech")
    data = compute_ir_matrices(data_folder)
    docs = data["doc_ids"]

    print_matrix("Raw TF Matrix", data["raw_tf"], docs, is_int=True)
    print_matrix("Weighted TF Matrix: 1 + log10(TF)", data["weighted_tf"], docs)

    print("\n=== DF and IDF ===")
    print(f"{'Term':15s} | {'DF':4s} | {'IDF':8s}")
    print("-" * 33)
    for term, info in data["df_idf"].items():
        print(f"{term:15s} | {info['df']:4d} | {info['idf']:8.4f}")

    print_matrix("TF-IDF Matrix", data["tfidf"], docs)

    print("\n=== Document Vector Lengths ===")
    for d_id in docs:
        print(f"{d_id:4s}: {data['doc_lengths'][d_id]:.4f}")

    print_matrix("Normalized TF-IDF Matrix", data["norm_tfidf"], docs)