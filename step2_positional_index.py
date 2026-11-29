import glob
import os
import re
from pyspark.sql import SparkSession


def doc_sort_key(doc_id: str):
    match = re.match(r"^([a-zA-Z]+)(\d+)$", doc_id)
    if match:
        return (match.group(1), int(match.group(2)))
    return (doc_id, 0)


def build_positional_index(folder_path: str):
    spark = (
        SparkSession.builder.appName("IR_Tech_Step2_Positional_Index")
        .master("local[*]")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    pattern = os.path.join(folder_path, "*.txt")
    file_paths = sorted(glob.glob(pattern))

    if not file_paths:
        spark.stop()
        raise FileNotFoundError(f"No .txt files found in: {folder_path}")

    paths_rdd = spark.sparkContext.parallelize(file_paths)

    def parse_doc(file_path: str):
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        filename = os.path.basename(file_path)
        doc_id = os.path.splitext(filename)[0]
        tokens = content.strip().lower().split()

        return [(doc_id, pos, token) for pos, token in enumerate(tokens, start=1)]

    tokens_rdd = paths_rdd.flatMap(parse_doc)

    term_doc_pos_rdd = (
        tokens_rdd.map(lambda row: ((row[2], row[0]), [row[1]]))
        .reduceByKey(lambda a, b: sorted(a + b))
    )

    pos_index_rdd = (
        term_doc_pos_rdd.map(lambda item: (item[0][0], {item[0][1]: item[1]}))
        .reduceByKey(lambda d1, d2: {**d1, **d2})
        .sortByKey()
    )

    raw_index = pos_index_rdd.collect()
    spark.stop()

    positional_index = {}
    for term, docs_map in raw_index:
        sorted_docs = {
            doc_id: docs_map[doc_id]
            for doc_id in sorted(docs_map.keys(), key=doc_sort_key)
        }
        positional_index[term] = sorted_docs

    return positional_index


if __name__ == "__main__":
    data_folder = os.path.join("data", "tech")
    pos_index = build_positional_index(data_folder)

    print(f"Total unique terms: {len(pos_index)}\n")
    for term, docs_map in pos_index.items():
        formatted_docs = "; ".join(
            f"{doc_id}: {', '.join(str(p) for p in positions)}"
            for doc_id, positions in docs_map.items()
        )
        print(f"{term:15s} -> {formatted_docs}")