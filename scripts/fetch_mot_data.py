"""Download selected monthly files from the DVSA anonymised MOT open data.

The yearly archives are 4-5 GB each, but the CSVs inside are stored without
compression, so a single month can be pulled with an HTTP range request.

Source: https://open.data.dvsa.gov.uk/mot-anonymised/index.html (OGL v3.0)

Usage:
    python scripts/fetch_mot_data.py --year 2025 --results 04 10 --items 04
"""

import argparse
import io
import struct
import sys
import urllib.request
import zipfile
from pathlib import Path

BASE_URL = "https://edh-dvsa-data-gov-uk-files-prod.s3.eu-west-1.amazonaws.com/"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
CHUNK = 8 * 1024 * 1024


def _get(url, start=None, end=None):
    headers = {"User-Agent": "mot-advisor/1.0"}
    if start is not None:
        headers["Range"] = f"bytes={start}-{end}"
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120)


class RemoteFile(io.RawIOBase):
    """Seekable read-only view of a remote file, backed by range requests."""

    def __init__(self, url):
        self.url = url
        self.pos = 0
        with _get(url, 0, 0) as resp:
            self.size = int(resp.headers["Content-Range"].split("/")[-1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        else:
            self.pos = self.size + offset
        return self.pos

    def readinto(self, buffer):
        if self.pos >= self.size or len(buffer) == 0:
            return 0
        end = min(self.pos + len(buffer), self.size) - 1
        with _get(self.url, self.pos, end) as resp:
            data = resp.read()
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


def fetch_stored_member(url, info, target):
    """Stream one uncompressed archive member straight to disk."""
    if info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"{info.filename} is compressed; download the whole archive instead")

    with _get(url, info.header_offset, info.header_offset + 29) as resp:
        header = resp.read()
    name_len, extra_len = struct.unpack("<HH", header[26:30])
    start = info.header_offset + 30 + name_len + extra_len
    end = start + info.file_size - 1

    if target.exists() and target.stat().st_size == info.file_size:
        print(f"  already present: {target.name}")
        return

    partial = target.with_suffix(target.suffix + ".part")
    done = 0
    with _get(url, start, end) as resp, open(partial, "wb") as out:
        while True:
            block = resp.read(CHUNK)
            if not block:
                break
            out.write(block)
            done += len(block)
            print(f"\r  {target.name}: {done / 1e6:,.0f} / {info.file_size / 1e6:,.0f} MB", end="")
    print()
    if done != info.file_size:
        raise IOError(f"{target.name}: expected {info.file_size} bytes, received {done}")
    partial.replace(target)


def fetch_months(archive, months, year):
    if not months:
        return
    url = BASE_URL + archive
    remote = zipfile.ZipFile(io.BufferedReader(RemoteFile(url), buffer_size=1 << 18))
    members = {info.filename.rsplit("/", 1)[-1]: info for info in remote.infolist() if info.file_size}
    for month in months:
        wanted = [name for name in members if name.endswith(f"_{year}{month}.csv")]
        if not wanted:
            raise SystemExit(f"No file for {year}-{month} in {archive}")
        fetch_stored_member(url, members[wanted[0]], RAW_DIR / wanted[0])


def fetch_lookups():
    target_dir = RAW_DIR / "lookup"
    target_dir.mkdir(parents=True, exist_ok=True)
    with _get(BASE_URL + "lookup.zip") as resp:
        archive = zipfile.ZipFile(io.BytesIO(resp.read()))
    for info in archive.infolist():
        if info.file_size and info.filename.endswith(".csv"):
            name = info.filename.rsplit("/", 1)[-1]
            (target_dir / name).write_bytes(archive.read(info))
            print(f"  lookup/{name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--year", default="2025")
    parser.add_argument("--results", nargs="*", default=[], help="months of test results, e.g. 04 10")
    parser.add_argument("--items", nargs="*", default=[], help="months of failure items, e.g. 04")
    parser.add_argument("--skip-lookups", action="store_true")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    fetch_months(f"dft_test_result_extracts_{args.year}.zip", args.results, args.year)
    fetch_months(f"dft_test_item_extracts_{args.year}.zip", args.items, args.year)
    if not args.skip_lookups:
        fetch_lookups()


if __name__ == "__main__":
    sys.exit(main())
