"""Export TFF Stack Overflow users from local SQLite to portable Parquet files.

Supports original TFF SQLite and Google's compact FedJAX mirror of the same data.
Neither TensorFlow nor JAX is required. Raw downloads are supplied explicitly.
"""

import argparse
import json
from pathlib import Path
import random
import shutil
import sqlite3
import tempfile
import zlib

from fltest.data.stackoverflow import file_sha256


def _tokens_from_fedjax(blob):
    import msgpack

    def extension(code, payload):
        if code == 4:  # FedJAX's documented bytes-array MessagePack representation.
            shape, values = msgpack.unpackb(payload, raw=False)
            if len(shape) != 1 or shape[0] != len(values):
                raise ValueError("Expected a one-dimensional token array")
            return values
        return msgpack.ExtType(code, payload)

    record = msgpack.unpackb(zlib.decompress(blob), raw=False, ext_hook=extension)
    return [value.decode("utf-8") for value in record["tokens"]]


def _tff_example_class():
    # Define the small, wire-compatible string subset of tf.train.Example. Other
    # feature types are unknown fields and are safely ignored by protobuf.
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

    file = descriptor_pb2.FileDescriptorProto(name="fltest_tff.proto", package="fltest_tff", syntax="proto3")
    for name in ("BytesList", "Feature", "Features", "Example"):
        file.message_type.add(name=name)
    strings, feature, features, example = file.message_type
    strings.field.add(name="value", number=1, type=12, label=3)
    feature.field.add(name="bytes_list", number=1, type=11, type_name=".fltest_tff.BytesList", label=1)
    entry = features.nested_type.add(name="Entry")
    entry.options.map_entry = True
    entry.field.add(name="key", number=1, type=9, label=1)
    entry.field.add(name="value", number=2, type=11, type_name=".fltest_tff.Feature", label=1)
    features.field.add(name="feature", number=1, type=11, type_name=".fltest_tff.Features.Entry", label=3)
    example.field.add(name="features", number=1, type=11, type_name=".fltest_tff.Features", label=1)
    pool = descriptor_pool.DescriptorPool()
    pool.Add(file)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName("fltest_tff.Example"))


def export_users(train_sqlite, heldout_sqlite, output_dir, *, source_format="fedjax",
                 train_users=1000, heldout_users=200, max_sentences=1000, seed=786):
    import pyarrow as pa
    import pyarrow.parquet as pq

    if min(train_users, heldout_users, max_sentences) < 1:
        raise ValueError("Export user and sentence limits must be positive")
    if source_format not in ("fedjax", "tff"):
        raise ValueError("source_format must be fedjax or tff")
    destination = Path(output_dir).expanduser()
    if destination.exists():
        raise FileExistsError(f"Export destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".partial-stackoverflow-", dir=destination.parent))
    example_class = _tff_example_class() if source_format == "tff" else None
    user_sets, counts, source_hashes = {}, {}, {}
    try:
        for split, path, count in (("train", train_sqlite, train_users),
                                   ("heldout", heldout_sqlite, heldout_users)):
            path = Path(path).expanduser().resolve()
            connection = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
            try:
                if source_format == "fedjax":
                    available = [row[0] for row in connection.execute(
                        "SELECT client_id FROM federated_data ORDER BY client_id")]
                else:
                    available = [row[0] for row in connection.execute(
                        "SELECT client_id FROM client_metadata WHERE split_name=? ORDER BY client_id", (split,))]
                if len(available) < count:
                    raise ValueError(f"Requested {count} {split} users; only {len(available)} available")
                selected = sorted(random.Random(seed + (split == "heldout")).sample(available, count))
                user_sets[split] = [uid.decode() if isinstance(uid, bytes) else str(uid) for uid in selected]
                if split == "heldout" and set(user_sets["train"]) & set(user_sets[split]):
                    raise ValueError("Source training and held-out users overlap")
                schema = pa.schema([("user_id", pa.string()), ("text", pa.string())], metadata={
                    b"source": b"TensorFlow Federated Stack Overflow", b"split": split.encode(),
                    b"license": b"CC BY-SA 3.0; https://creativecommons.org/licenses/by-sa/3.0/",
                })
                total = 0
                with pq.ParquetWriter(temporary / f"{split}.parquet", schema, compression="zstd") as writer:
                    for uid, identifier in zip(selected, user_sets[split]):
                        if source_format == "fedjax":
                            blob, = connection.execute(
                                "SELECT data FROM federated_data WHERE client_id=?", (uid,)).fetchone()
                            sentences = _tokens_from_fedjax(blob)
                        else:
                            records = connection.execute(
                                "SELECT serialized_example_proto FROM examples WHERE split_name=? "
                                "AND client_id=? ORDER BY rowid LIMIT ?", (split, uid, max_sentences))
                            sentences = []
                            for blob, in records:
                                values = example_class.FromString(blob).features.feature["tokens"].bytes_list.value
                                if len(values) != 1:
                                    raise ValueError("Expected one text value in TFF tokens feature")
                                sentences.append(values[0].decode("utf-8"))
                        sentences = [text for text in sentences if text.strip()][:max_sentences]
                        if not sentences:
                            raise ValueError(f"Source user {identifier} has no usable sentences")
                        writer.write_table(pa.Table.from_pydict({
                            "user_id": [identifier] * len(sentences), "text": sentences,
                        }, schema=schema))
                        total += len(sentences)
                counts[split] = total
                source_hashes[split] = file_sha256(path)
            finally:
                connection.close()
        manifest = {
            "dataset": "TensorFlow Federated Stack Overflow", "source_format": source_format,
            "source_sha256": source_hashes, "seed": seed, "max_sentences_per_user": max_sentences,
            "users": user_sets, "rows": counts,
            "files_sha256": {split: file_sha256(temporary / f"{split}.parquet") for split in counts},
            "source_documentation": "https://www.tensorflow.org/federated/api_docs/python/tff/simulation/datasets/stackoverflow/load_data",
            "mirror_documentation": "https://github.com/google/fedjax/blob/main/fedjax/datasets/stackoverflow.py",
            "license": "https://creativecommons.org/licenses/by-sa/3.0/",
        }
        (temporary / "export_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        temporary.rename(destination)
        return manifest
    except BaseException:
        shutil.rmtree(temporary)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-sqlite", required=True)
    parser.add_argument("--heldout-sqlite", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--source-format", choices=("fedjax", "tff"), default="fedjax")
    parser.add_argument("--train-users", type=int, default=1000)
    parser.add_argument("--heldout-users", type=int, default=200)
    parser.add_argument("--max-sentences", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=786)
    result = export_users(**vars(parser.parse_args()))
    print(json.dumps({"rows": result["rows"], "users": {k: len(v) for k, v in result["users"].items()}}, indent=2))


if __name__ == "__main__":
    main()
