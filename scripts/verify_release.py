"""Check the release manifest, file formats, local documentation links, and release boundaries."""

import ast
import csv
import gzip
import hashlib
import json
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "SHA256SUMS"
LINK = re.compile(r"!?\[[^\]\n]*\]\(([^()\n]+)\)")
PRIVATE_MARKERS = re.compile(
    r"\b(?:code[x]|ag[y]|antigravit[y])\b|\.project[-]local|\.cache[-]ag[y]-review"
    r"|thread[:]//|file[:]//|/hom[e]/[\w.-]+/|[A-Z]:[\\/]User[s][\\/]"
    r"|(?:送[审]|关[卡]|交[接]|工[作]单|放[行]|审[定])",
    flags=re.IGNORECASE,
)
CREDENTIAL_MARKERS = re.compile(
    r"gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{35,}|hf_[A-Za-z0-9]{25,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----|sk-[A-Za-z0-9_-]{28,}|AKIA[A-Z0-9]{16}"
)
DISTRIBUTION_ROOTS = {
    ".gitattributes",
    ".github",
    ".gitignore",
    "CHANGELOG.md",
    "CITATION.cff",
    "CONTRIBUTING.md",
    "LICENSE",
    "NOTICE.md",
    "README.md",
    "README.zh-CN.md",
    "SHA256SUMS",
    "docs",
    "g1",
    "g2",
    "pyproject.toml",
    "requirements",
    "runs",
    "scripts",
    "validation",
}


def check_links(path, content):
    count = 0
    for target in LINK.findall(content):
        uri = urlsplit(target.strip("<>"))
        if uri.scheme or uri.netloc:
            if uri.scheme not in {"https", "mailto"}:
                raise ValueError(f"Unsupported link scheme in {path.relative_to(ROOT)}")
            continue
        candidate = (path.parent / unquote(uri.path)).resolve() if uri.path else path
        if not candidate.is_relative_to(ROOT) or not candidate.exists():
            raise ValueError(f"Broken repository link in {path.relative_to(ROOT)}: {target}")
        count += 1
    return count


def check_format(path, content):
    match path.suffix:
        case ".py":
            ast.parse(content, filename=str(path.relative_to(ROOT)))
        case ".json":
            json.loads(content)
        case ".jsonl" | ".gz":
            for line in content.splitlines():
                json.loads(line)
        case ".csv":
            rows = csv.reader(content.splitlines(keepends=True), strict=True)
            header = next(rows)
            if len(header) != len(set(name.strip() for name in header)):
                raise ValueError(f"Non-unique CSV fields: {path.relative_to(ROOT)}")
            if any(len(row) != len(header) for row in rows):
                raise ValueError(f"Inconsistent CSV row: {path.relative_to(ROOT)}")


def inspect(name, expected):
    relative = Path(name)
    candidate = ROOT / relative
    if (
        relative.is_absolute()
        or relative.parts[0] not in DISTRIBUTION_ROOTS
        or not candidate.resolve().is_relative_to(ROOT)
        or candidate.is_symlink()
    ):
        raise ValueError(f"Unsupported archived path: {name}")
    data = candidate.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {name}")
    if candidate.suffix == ".png":
        if data[:8] != bytes.fromhex("89504e470d0a1a0a"):
            raise ValueError(f"Invalid PNG: {name}")
        return 0
    content = (gzip.decompress(data) if candidate.suffix == ".gz" else data).decode("utf-8")
    if CREDENTIAL_MARKERS.search(content):
        raise ValueError(f"Potential credential in {name}")
    if "LICENSE" not in candidate.name and (
        PRIVATE_MARKERS.search(content) or PRIVATE_MARKERS.search(name)
    ):
        raise ValueError(f"Administrative or host-specific marker in {name}")
    if candidate.suffix in {".md", ".py", ".yml", ".cff", ".toml"} and (
        content.startswith("\ufeff") or "\r" in content or not content.endswith("\n")
    ):
        raise ValueError(f"Expected UTF-8 without BOM and LF text: {name}")
    check_format(candidate, content)
    return check_links(candidate, content) if candidate.suffix == ".md" else 0


def main():
    entries = {}
    links = 0
    for line in (ROOT / MANIFEST).read_text().splitlines():
        expected, name = line.split("  ", maxsplit=1)
        if name in entries or not re.fullmatch(r"[a-f0-9]{64}", expected):
            raise ValueError(f"Invalid or duplicate manifest entry: {name}")
        entries[name] = expected
        links += inspect(name, expected)
    if (ROOT / ".git").exists():
        tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
        if set(tracked.decode("utf-8").split("\0")[:-1]) != {*entries, MANIFEST}:
            raise ValueError("Manifest coverage differs from the Git index")
    print(f"Verified {len(entries)} manifest entries and {links} repository links.")


if __name__ == "__main__":
    main()
