import glob
import os
from pyspark.sql import SparkSession


def preprocess_documents(folder_path: str):
    spark = (
        SparkSession.builder.appName("IR_Tech_Step1_Preprocessing")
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
    results = tokens_rdd.collect()

    spark.stop()
    return results


if __name__ == "__main__":
    data_folder = os.path.join("data", "tech")
    rows = preprocess_documents(data_folder)

    print(f"Total tokens extracted: {len(rows)}\n")
    for doc_id, pos, term in rows[:25]:
        print(f"Doc: {doc_id:3s} | Pos: {pos:2d} | Term: {term}")