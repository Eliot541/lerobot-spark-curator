"""Compare five storage formats on the same cleaned LeRobot frames and query."""

from __future__ import annotations

import json
import math
import tempfile
import time
from pathlib import Path

from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, StringType, StructField, StructType

from src.benchmarks.common import (
    aggregate_by_task, parser, positive_int, save_results, silver_sample, start_spark, trials,
)

FORMATS = {
    "csv": ("csv", None),
    "jsonl": ("json", None),
    "parquet_uncompressed": ("parquet", "uncompressed"),
    "parquet_snappy": ("parquet", "snappy"),
    "parquet_zstd": ("parquet", "zstd"),
}


def open_layout(spark, path: Path, name: str, schema):
    fmt, _ = FORMATS[name]
    arrays = [field for field in schema if isinstance(field.dataType, ArrayType)]
    if fmt != "csv":
        return spark.read.format(fmt).schema(schema).load(str(path))
    csv_schema = StructType([
        StructField(column.name, StringType(), column.nullable) if column in arrays else column
        for column in schema
    ])
    out = (spark.read.schema(csv_schema).option("header", True).option("multiLine", True)
           .option("mode", "FAILFAST").csv(str(path)))
    for column in arrays:
        out = out.withColumn(column.name, F.from_json(column.name, column.dataType, {"mode": "FAILFAST"}))
    return out


def check_results(expected, actual):
    if len(expected) != len(actual):
        raise RuntimeError("Aggregation returned different group counts across storage formats")
    for left, right in zip(expected, actual):
        for a, b in zip(left, right):
            if isinstance(a, float) and isinstance(b, float):
                equal = math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
            else:
                equal = a == b
            if not equal:
                raise RuntimeError(f"Storage formats returned different values: {left} != {right}")


def run(spark, args, work: Path) -> None:
    source, manifest = silver_sample(spark, args, work / "input")
    (args.output_dir / "storage_samples.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    frame = source.repartition(args.write_partitions, "dataset_name", "episode_index").sortWithinPartitions(
        "dataset_name", "episode_index", "frame_index"
    )
    reference = sorted(aggregate_by_task(source).collect())
    measures = {}
    for name, (fmt, codec) in FORMATS.items():
        layout = work / name
        writer_frame = frame
        if fmt == "csv":
            for field in frame.schema:
                if isinstance(field.dataType, ArrayType):
                    writer_frame = writer_frame.withColumn(field.name, F.to_json(field.name))
        writer = writer_frame.write.format(fmt)
        if fmt == "csv":
            writer = writer.option("header", True)
        if codec:
            writer = writer.option("compression", codec)
        writer.save(str(layout))
        files = list(layout.glob("part-*"))
        measures[name] = (sum(path.stat().st_size for path in files), len(files))
        check_results(reference, sorted(aggregate_by_task(open_layout(spark, layout, name, source.schema)).collect()))

    rows = []
    for repeat, name in trials(FORMATS, args.repeats, args.seed):
        label = f"Storage {name}, trial {repeat}"
        spark.sparkContext.setJobGroup(label, label)
        start = time.perf_counter()
        query = aggregate_by_task(open_layout(spark, work / name, name, source.schema))
        result = query.collect()
        elapsed = time.perf_counter() - start
        if sum(row.rows for row in result) != args.frames:
            raise RuntimeError(f"{name} did not read all {args.frames} frames")
        check_results(reference, sorted(result))
        size, files = measures[name]
        rows.append({"format": name, "trial": repeat, "frames": args.frames,
                     "bytes": size, "size_mib": size / 2**20, "files": files,
                     "compression_ratio_vs_csv": measures["csv"][0] / size, "query_s": elapsed})
        save_results(args.output_dir, "storage_format", rows, ("format",),
                     ("size_mib", "bytes", "files", "compression_ratio_vs_csv", "query_s"))


def main():
    cli = parser(__doc__)
    cli.add_argument("--frames", type=positive_int, default=1_000_000)
    cli.add_argument("--write-partitions", type=positive_int, default=16)
    args = cli.parse_args()
    spark = start_spark(args, "storage_format", adaptive=False)
    try:
        with tempfile.TemporaryDirectory(prefix="storage-", dir=args.work_dir) as work:
            run(spark, args, Path(work))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
