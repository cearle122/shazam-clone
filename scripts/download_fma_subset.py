"""Download a small number of tracks from the official FMA Small ZIP.

The script uses HTTP byte ranges, so it reads the ZIP directory and selected
MP3 entries without downloading the full 7.2 GiB archive. Audio is saved under
data/fma_small/ (which should stay out of Git).

Example from the repository root::

    python scripts/download_fma_subset.py --count 10
"""

import argparse
import random
import re
import shutil
import zipfile
from collections import OrderedDict
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

FMA_SMALL_URL = "https://os.unil.cloud.switch.ch/fma/fma_small.zip"
DEFAULT_OUTPUT_DIR = Path("data/fma_small")
RANGE_BLOCK_SIZE = 1024 * 1024
MAX_CACHED_BLOCKS = 8
MAX_UNSIZED_READ = 16 * 1024 * 1024


class HTTPRangeReader:
    """Small seekable file-like wrapper backed by HTTP Range requests."""

    def __init__(self, url):
        self.url = url
        self.position = 0
        self.closed = False
        self.cache = OrderedDict()

        request = Request(url, headers={"Range": "bytes=0-0"})
        with urlopen(request, timeout=60) as response:
            content_range = response.headers.get("Content-Range", "")
            match = re.fullmatch(r"bytes 0-0/(\d+)", content_range)
            if response.status != 206 or match is None:
                raise RuntimeError(
                    "FMA host did not return a valid partial-content response"
                )
            self.size = int(match.group(1))

    def readable(self):
        return True

    def seekable(self):
        return True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        if whence == 0:
            new_position = offset
        elif whence == 1:
            new_position = self.position + offset
        elif whence == 2:
            new_position = self.size + offset
        else:
            raise ValueError("invalid whence")

        if new_position < 0:
            raise ValueError("negative seek position")
        self.position = new_position
        return self.position

    def _get_block(self, block_index):
        if block_index in self.cache:
            self.cache.move_to_end(block_index)
            return self.cache[block_index]

        start = block_index * RANGE_BLOCK_SIZE
        end = min(start + RANGE_BLOCK_SIZE, self.size) - 1
        request = Request(
            self.url,
            headers={"Range": f"bytes={start}-{end}"},
        )
        with urlopen(request, timeout=60) as response:
            expected_range = f"bytes {start}-{end}/{self.size}"
            if response.status != 206 or response.headers.get("Content-Range") != expected_range:
                raise RuntimeError(f"Unexpected response for byte range {expected_range}")
            data = response.read()

        self.cache[block_index] = data
        self.cache.move_to_end(block_index)
        while len(self.cache) > MAX_CACHED_BLOCKS:
            self.cache.popitem(last=False)
        return data

    def read(self, size=-1):
        if self.closed:
            raise ValueError("I/O operation on closed file")
        if size is None or size < 0:
            size = self.size - self.position
            if size > MAX_UNSIZED_READ:
                raise RuntimeError(
                    "Refusing a large unbounded read; expected ZIP access to use ranges"
                )
        size = min(size, max(0, self.size - self.position))
        chunks = []
        remaining = size

        while remaining:
            block_index = self.position // RANGE_BLOCK_SIZE
            block_offset = self.position % RANGE_BLOCK_SIZE
            block = self._get_block(block_index)
            count = min(remaining, len(block) - block_offset)
            if count <= 0:
                break
            chunks.append(block[block_offset:block_offset + count])
            self.position += count
            remaining -= count

        return b"".join(chunks)

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)

    def close(self):
        self.closed = True
        self.cache.clear()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=10,
                        help="Number of tracks to download (default: 10).")
    parser.add_argument("--seed", type=int, default=0,
                        help="Seed for reproducible track selection (default: 0).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="Destination folder (default: data/fma_small).")
    parser.add_argument("--url", default=FMA_SMALL_URL,
                        help=argparse.SUPPRESS)
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace tracks that already exist locally.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.count < 1:
        raise SystemExit("--count must be at least 1")

    output_dir = args.output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        with HTTPRangeReader(args.url) as range_reader:
            with zipfile.ZipFile(range_reader) as archive:
                track_infos = sorted(
                    (
                        info for info in archive.infolist()
                        if not info.is_dir()
                        and PurePosixPath(info.filename).suffix.lower() == ".mp3"
                        and PurePosixPath(info.filename).parts[0] == "fma_small"
                    ),
                    key=lambda info: info.filename,
                )
                if len(track_infos) < args.count:
                    raise RuntimeError(
                        f"Requested {args.count} tracks, found {len(track_infos)}"
                    )
                selected = random.Random(args.seed).sample(track_infos, args.count)
                selected.sort(key=lambda info: info.filename)

                print(
                    f"Found {len(track_infos)} FMA Small tracks; "
                    f"downloading {len(selected)} tracks (seed {args.seed})."
                )
                for info in selected:
                    archive_path = PurePosixPath(info.filename)
                    relative_path = Path(*archive_path.parts[1:])
                    destination = output_dir / relative_path
                    destination.parent.mkdir(parents=True, exist_ok=True)

                    if destination.exists() and not args.overwrite:
                        print(f"Skipping existing {destination}")
                        continue

                    temporary_path = destination.with_suffix(
                        destination.suffix + ".part"
                    )
                    with archive.open(info) as source, temporary_path.open("wb") as target:
                        shutil.copyfileobj(source, target, length=128 * 1024)
                    temporary_path.replace(destination)
                    print(f"Saved {destination} ({info.file_size:,} bytes)")

                manifest = output_dir / "subset_manifest.txt"
                manifest.write_text(
                    "Source: " + args.url + "\n"
                    + f"Selection seed: {args.seed}\n"
                    + "Tracks:\n"
                    + "".join(f"- {info.filename}\n" for info in selected),
                    encoding="utf-8",
                )
                print(f"Wrote track list to {manifest}")

    except (HTTPError, URLError, zipfile.BadZipFile) as error:
        raise SystemExit(f"Could not read FMA Small archive: {error}") from error

    print("Audio tracks have individual licenses; check each track's terms before reuse.")
    print("The downloaded audio is ignored by Git and should not be committed.")


if __name__ == "__main__":
    main()
