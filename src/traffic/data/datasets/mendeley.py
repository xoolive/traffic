from __future__ import annotations

import hashlib
import json
import struct
import zlib
from pathlib import Path
from typing import NamedTuple, TypedDict

import httpx
from tqdm.rich import tqdm

from ... import cache_path

client = httpx.Client(follow_redirects=True)


class ContentDetails(TypedDict):
    id: str
    sha256_hash: str
    content_type: str
    size: int
    created_date: str
    download_url: str
    view_url: str
    download_expiry_time: str


class MendeleyEntry(TypedDict):
    filename: str
    id: str
    content_details: ContentDetails
    size: int
    last_modified_date: str
    status: str


class ZipMember(NamedTuple):
    """A file in a remote zip archive."""

    name: str
    method: int  # 0: stored, 8: deflated
    compressed_size: int
    size: int
    offset: int  # offset of the local file header


def _range(url: str, start: int, stop: int) -> bytes:
    """Returns the bytes from start (included) to stop (excluded)."""
    response = client.get(url, headers={"Range": f"bytes={start}-{stop - 1}"})
    response.raise_for_status()
    if response.status_code != 206:
        raise ValueError("The server does not support range requests")
    return response.content


def _zip_members(url: str) -> list[ZipMember]:
    """Reads the central directory of a remote zip archive.

    Only the end of the archive is downloaded.
    """
    response = client.get(url, headers={"Range": "bytes=0-0"})
    response.raise_for_status()
    total = int(response.headers["Content-Range"].split("/")[1])

    tail = _range(url, max(0, total - 65_536 - 22), total)
    i = tail.rfind(b"PK\x05\x06")  # end of central directory record
    if i < 0:
        raise ValueError("Not a zip archive")
    *_, n_entries, cd_size, cd_offset, _ = struct.unpack(
        "<4sHHHHIIH", tail[i : i + 22]
    )
    if (j := tail.rfind(b"PK\x06\x06")) >= 0:  # zip64 record
        *_, n_entries, cd_size, cd_offset = struct.unpack(
            "<4sQHHIIQQQQ", tail[j : j + 56]
        )

    directory = _range(url, cd_offset, cd_offset + cd_size)
    members = []
    pos = 0
    for _ in range(n_entries):
        fields = struct.unpack("<4sHHHHHHIIIHHHHHII", directory[pos : pos + 46])
        method, csize, size = fields[4], fields[8], fields[9]
        name_len, extra_len, comment_len, offset = (
            fields[10],
            fields[11],
            fields[12],
            fields[16],
        )
        name = directory[pos + 46 : pos + 46 + name_len].decode()
        extra = directory[pos + 46 + name_len : pos + 46 + name_len + extra_len]
        k = 0
        while k + 4 <= len(extra):  # zip64 extended information
            header_id, length = struct.unpack("<HH", extra[k : k + 4])
            if header_id == 1:
                values = list(
                    struct.unpack(
                        f"<{length // 8}Q", extra[k + 4 : k + 4 + length]
                    )
                )
                if size == 0xFFFFFFFF:
                    size = values.pop(0)
                if csize == 0xFFFFFFFF:
                    csize = values.pop(0)
                if offset == 0xFFFFFFFF:
                    offset = values.pop(0)
            k += 4 + length
        members.append(ZipMember(name, method, csize, size, offset))
        pos += 46 + name_len + extra_len + comment_len
    return members


class Mendeley:
    """Access to the files of a public Mendeley Data dataset.

    Single files of a dataset are only served after a browser challenge.
    The zip archive of the whole dataset is available through the public
    API: only the bytes of the requested file are downloaded from this
    archive, and the file is checked against its SHA256 hash.
    """

    BASE_URL = "https://data.mendeley.com/public-api/datasets/{ident}/files"
    ZIP_URL = (
        "https://data.mendeley.com/public-api/zip/{ident}/download/{version}"
    )

    def __init__(self, ident: str, version: int = 1) -> None:
        cache = cache_path / "datasets" / "mendeley"
        if not cache.exists():
            cache.mkdir(parents=True)
        if not (spec_file := (cache / ident).with_suffix(".json")).exists():
            request = httpx.Request(
                "GET",
                self.BASE_URL.format(ident=ident),
                params={"folder_id": "root", "version": version},
            )
            response = client.send(request)
            response.raise_for_status()
            spec = response.json()
            # not a list of files (an error message, a rate limit): not
            # written to the cache, so that the next call asks again
            if not isinstance(spec, list):
                raise RuntimeError(
                    f"Unexpected answer of Mendeley for {ident}: {spec!r:.200}"
                )
            spec_file.write_text(json.dumps(spec, indent=2))

        self.ident = ident
        self.version = version
        self.cache = cache
        self.spec: list[MendeleyEntry] = json.loads(spec_file.read_text())

    def archive_url(self) -> str:
        """The (temporary) URL of the zip archive of the whole dataset."""
        url = self.ZIP_URL.format(ident=self.ident, version=self.version)
        response = client.get(url, follow_redirects=False)
        if response.is_redirect:
            return response.headers["Location"]
        response.raise_for_status()
        return url

    def get_data(self, key: str) -> Path:
        if not (dirname := self.cache / self.ident).exists():
            dirname.mkdir(parents=True)

        if (filename := dirname / key).exists():
            return filename

        entry = next(e for e in self.spec if e["filename"] == key)
        url = self.archive_url()
        member = next(
            (m for m in _zip_members(url) if m.name.split("/")[-1] == key),
            None,
        )
        if member is None:
            raise FileNotFoundError(f"{key} not found in the dataset archive")
        if member.size != entry["size"]:
            raise ValueError("Mismatch in expected file size")
        if member.method not in (0, 8):
            raise ValueError(f"Unsupported compression method {member.method}")

        # the data starts after the local file header
        header = _range(url, member.offset, member.offset + 30)
        name_len, extra_len = struct.unpack("<HH", header[26:30])
        start = member.offset + 30 + name_len + extra_len

        sha256_hash = hashlib.sha256()
        decompressor = zlib.decompressobj(-zlib.MAX_WBITS)
        # download to a temporary file: a failed download must not leave a
        # partial file in the cache
        partial = filename.with_suffix(filename.suffix + ".part")
        stop = start + member.compressed_size - 1

        with partial.open("wb") as file_handle:
            with client.stream(
                "GET",
                url,
                headers={"Range": f"bytes={start}-{stop}"},
            ) as response:
                response.raise_for_status()
                with tqdm(
                    total=member.compressed_size,
                    unit_scale=True,
                    unit_divisor=1024,
                    unit="B",
                    desc=key,
                ) as progress:
                    n_bytes = response.num_bytes_downloaded
                    for chunk in response.iter_bytes():
                        if member.method == 8:
                            chunk = decompressor.decompress(chunk)
                        file_handle.write(chunk)
                        sha256_hash.update(chunk)
                        progress.update(response.num_bytes_downloaded - n_bytes)
                        n_bytes = response.num_bytes_downloaded
                    if member.method == 8:
                        chunk = decompressor.flush()
                        file_handle.write(chunk)
                        sha256_hash.update(chunk)

        digest = sha256_hash.hexdigest()
        if digest != entry["content_details"]["sha256_hash"]:
            partial.unlink()
            msg = (
                "Mismatch in SHA256 hash expected:"
                f"{entry['content_details']['sha256_hash']} got: {digest}"
            )
            raise ValueError(msg)
        partial.rename(filename)

        return filename
