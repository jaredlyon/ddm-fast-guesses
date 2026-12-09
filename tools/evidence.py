"""Verify the evidence store and restore study records or an original snapshot."""

import argparse
import csv
import gzip
from hashlib import file_digest
from os import link
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile


REPO = Path(__file__).resolve().parents[1]
INVENTORY = REPO / "docs/inventory"


def rows(name):
    with gzip.open(INVENTORY / f"{name}.tsv.gz", "rt", newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_file(path, digest, size):
    if path.stat().st_size != size or checksum(path) != digest:
        raise ValueError(f"Evidence hash or size mismatch at {path}")


def copy_record(store, row, root, relative, checked):
    target = root / relative
    if not target.resolve().is_relative_to(root):
        raise ValueError(f"Destination is outside the selected directory: {target}")
    digest = row["sha256"]
    size = int(row["bytes"])
    source = store / digest
    if digest not in checked:
        verify_file(source, digest, size)
        checked.add(digest)
    if target.exists():
        verify_file(target, digest, size)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=target.parent, delete_on_close=False) as temporary:
            with source.open("rb") as stream:
                copyfileobj(stream, temporary)
            temporary.flush()
            try:
                link(temporary.name, target)
            except FileExistsError:
                verify_file(target, digest, size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", required=True, type=Path, help="Directory containing SHA-256-named files")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="Verify every distinct original file in the inventory")
    restore = commands.add_parser("restore", help="Populate archive/records under the repository")
    restore.add_argument("prefix", nargs="?", default="", help="Restore only this study or path prefix")
    original = commands.add_parser("original", help="Restore one inventoried source with its original paths")
    original.add_argument("source", help="Source label from sources.tsv.gz")
    original.add_argument("directory", type=Path)
    original.add_argument("--prefix", default="", help="Restore only the original paths with this prefix")
    args = parser.parse_args()
    checked = set()
    count = 0
    if args.command == "verify":
        total = 0
        for row in rows("sources"):
            digest = row["sha256"]
            if digest in checked:
                continue
            size = int(row["bytes"])
            verify_file(args.store / digest, digest, size)
            checked.add(digest)
            total += size
        print(f"Verified {len(checked)} distinct files ({total:,} bytes)")
        return
    if args.command == "restore":
        prefix = "archive/records/" + args.prefix
        records = ((r, r["path"]) for r in rows("locations") if r["path"].startswith(prefix))
        destination = REPO
    else:
        records = ((r, r["original_path"]) for r in rows("sources")
                   if r["source"] == args.source and r["original_path"].startswith(args.prefix))
        destination = args.directory.resolve()
    for row, relative in records:
        copy_record(args.store, row, destination, relative, checked)
        count += 1
    if not count:
        parser.error("No files matched the requested source or prefix")
    print(f"Verified and restored {count} paths ({len(checked)} distinct files) under {destination}")


if __name__ == "__main__":
    main()
