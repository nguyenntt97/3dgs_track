#!/usr/bin/env python3
"""Download any part or subset of MVHumanNet / MVHumanNet++ from SharePoint links.

Parses SharePoint folder links from `survey/human_recon/datasets/MVHumanNet++.txt`,
lists available parts and files (handling SharePoint pagination and subfolders),
and downloads selected archives with HTTP Range resume support.

Examples:
    # List all SharePoint parts (48-cam and 24-cam)
    python src/download_mvhumannet.py --list-parts

    # List files inside the first 48-camera part
    python src/download_mvhumannet.py --cam 48 --part 0 --list-files

    # Download just 1 subject archive from 48-cam part 0 to test
    python src/download_mvhumannet.py --cam 48 --part 0 --max-files 1 --out-dir data/mvhumannet

    # Download specific subject archives by glob pattern
    python src/download_mvhumannet.py --cam 48 --part 0 --pattern "10000[1-3].tar.gz"
"""

from __future__ import annotations

import argparse
import fnmatch
import http.cookiejar
import json
import os
import re
import signal
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


DEFAULT_LINKS_FILE = (
    Path(__file__).resolve().parent.parent
    / "survey"
    / "human_recon"
    / "datasets"
    / "MVHumanNet++.txt"
)
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36"
CHUNK_SIZE = 1024 * 1024  # 1 MiB


@dataclass
class ShareLink:
    """Represents a single SharePoint folder link parsed from the links file."""

    cam_group: str
    index_in_group: int
    url: str


@dataclass
class RemoteItem:
    """Represents a file inside a SharePoint folder."""

    name: str
    rel_path: str
    server_ref: str
    size: int


def parse_links_file(path: Path) -> list[ShareLink]:
    """Parse camera-grouped SharePoint URLs from MVHumanNet++.txt."""
    if not path.is_file():
        raise FileNotFoundError(f"Links file not found: {path}")

    links: list[ShareLink] = []
    current_cam = "unknown"
    group_counts: dict[str, int] = {}

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        cam_match = re.search(r"Camera\s+Numbers\s*[:：]\s*(\d+)", line, re.IGNORECASE)
        if cam_match:
            current_cam = cam_match.group(1)
            continue
        if line.startswith("http://") or line.startswith("https://"):
            idx = group_counts.get(current_cam, 0)
            group_counts[current_cam] = idx + 1
            links.append(ShareLink(cam_group=current_cam, index_in_group=idx, url=line))
    return links


def build_opener() -> urllib.request.OpenerDirector:
    """Create a cookie-enabled URL opener for SharePoint anonymous links."""
    cj = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
    opener.addheaders = [("User-Agent", USER_AGENT)]
    return opener


def _extract_list_data(html: str) -> dict:
    """Extract embedded g_listData JSON from SharePoint AllItems.aspx HTML."""
    match = re.search(r"g_listData\s*=\s*(\{.*?\});", html, re.DOTALL)
    if not match:
        raise RuntimeError(
            "Could not find g_listData in SharePoint page. "
            "The link may have expired or now require authentication."
        )
    return json.loads(match.group(1))


def resolve_folder_info(
    opener: urllib.request.OpenerDirector, share_url: str
) -> tuple[str, str, str, dict]:
    """Follow SharePoint share link and return (site_base, allitems_base, root_folder, first_page_data)."""
    resp = opener.open(share_url, timeout=30)
    final_url = resp.geturl()
    html = resp.read().decode("utf-8", errors="ignore")

    parsed = urllib.parse.urlparse(final_url)
    qs = urllib.parse.parse_qs(parsed.query)
    if "id" not in qs:
        raise RuntimeError(f"Unexpected SharePoint redirect URL (missing 'id'): {final_url}")

    root_folder = qs["id"][0]
    # e.g. /sites/SSE_GAP-Lab/Documents/Forms/AllItems.aspx -> /sites/SSE_GAP-Lab
    path_parts = parsed.path.split("/Documents/", 1)
    site_prefix = path_parts[0] if len(path_parts) == 2 else ""
    site_base = f"{parsed.scheme}://{parsed.netloc}{site_prefix}"
    allitems_base = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
    data = _extract_list_data(html)
    return site_base, allitems_base, root_folder, data


def list_sharepoint_files(
    opener: urllib.request.OpenerDirector,
    share_url: str,
    max_items: int | None = None,
) -> tuple[str, str, list[RemoteItem]]:
    """Recursively list files inside a SharePoint shared folder link."""
    site_base, allitems_base, root_folder, first_data = resolve_folder_info(opener, share_url)
    items: list[RemoteItem] = []

    def _walk(folder_rel: str, initial_data: dict | None = None) -> None:
        data = initial_data
        next_url: str | None = None
        if data is None:
            query = urllib.parse.urlencode({"id": folder_rel, "p": "true", "ga": "1"})
            next_url = f"{allitems_base}?{query}"

        while True:
            if data is None:
                assert next_url is not None
                html = opener.open(next_url, timeout=30).read().decode("utf-8", errors="ignore")
                data = _extract_list_data(html)

            list_data = data.get("ListData", {})
            for row in list_data.get("Row", []):
                obj_type = str(row.get("FSObjType", "0"))
                name = row.get("FileLeafRef", "")
                server_ref = row.get("FileRef", "")
                if not name or not server_ref:
                    continue
                rel_from_root = server_ref[len(root_folder) :].lstrip("/")
                if obj_type == "1":
                    _walk(server_ref)
                else:
                    size_str = row.get("File_x0020_Size") or "0"
                    size = int(size_str) if str(size_str).isdigit() else 0
                    items.append(
                        RemoteItem(
                            name=name,
                            rel_path=rel_from_root or name,
                            server_ref=server_ref,
                            size=size,
                        )
                    )
                if max_items is not None and len(items) >= max_items:
                    return

            next_href = list_data.get("NextHref")
            if not next_href:
                break
            next_url = f"{allitems_base}{next_href}"
            data = None

    _walk(root_folder, initial_data=first_data)
    return site_base, root_folder, items


def format_size(num_bytes: int) -> str:
    """Format byte count as human-readable string."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{size:.2f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{num_bytes} B"


def download_file(
    opener: urllib.request.OpenerDirector,
    site_base: str,
    item: RemoteItem,
    dest_path: Path,
    resume: bool = True,
) -> None:
    """Download a single SharePoint file with optional HTTP Range resume."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and item.size > 0 and dest_path.stat().st_size == item.size:
        print(f"  [skip] {item.rel_path} ({format_size(item.size)} already complete)")
        return

    part_path = dest_path.with_name(dest_path.name + ".part")
    existing = part_path.stat().st_size if (resume and part_path.exists()) else 0

    dl_url = (
        f"{site_base}/_layouts/15/download.aspx?SourceUrl="
        f"{urllib.parse.quote(item.server_ref)}"
    )
    req = urllib.request.Request(dl_url)
    if existing > 0:
        req.add_header("Range", f"bytes={existing}-")

    try:
        resp = opener.open(req, timeout=60)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and item.size > 0 and existing >= item.size:
            part_path.replace(dest_path)
            print(f"  [done] {item.rel_path} (finalized existing .part)")
            return
        raise

    status = getattr(resp, "status", 200)
    if existing > 0 and status == 200:
        # Server ignored Range header; restart from 0.
        existing = 0

    mode = "ab" if existing > 0 else "wb"
    downloaded = existing
    total = item.size
    t0 = time.monotonic()

    with resp, open(part_path, mode) as out_f:
        while True:
            chunk = resp.read(CHUNK_SIZE)
            if not chunk:
                break
            out_f.write(chunk)
            downloaded += len(chunk)
            elapsed = max(time.monotonic() - t0, 1e-3)
            speed = (downloaded - existing) / elapsed
            if total > 0:
                pct = min(100.0, downloaded * 100.0 / total)
                msg = (
                    f"\r  {item.rel_path}: {pct:5.1f}% "
                    f"({format_size(downloaded)} / {format_size(total)}) "
                    f"@ {format_size(int(speed))}/s"
                )
            else:
                msg = f"\r  {item.rel_path}: {format_size(downloaded)} @ {format_size(int(speed))}/s"
            sys.stdout.write(msg)
            sys.stdout.flush()

    sys.stdout.write("\n")
    sys.stdout.flush()
    part_path.replace(dest_path)


def extract_archive(archive_path: Path, extract_dir: Path, remove_archive: bool = True) -> None:
    """Safely extract a .tar.gz / .tgz archive into extract_dir."""
    if not (archive_path.name.endswith(".tar.gz") or archive_path.name.endswith(".tgz")):
        return
    print(f"  [extract] {archive_path.name} -> {extract_dir}")
    extract_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:gz") as tf:
        tf.extractall(extract_dir, filter="data")
    if remove_archive:
        archive_path.unlink()
        print(f"  [remove] {archive_path.name}")


def select_links(
    links: Iterable[ShareLink],
    cam: str | None,
    parts: list[str] | None,
    opener: urllib.request.OpenerDirector,
) -> list[tuple[ShareLink, str, str, str]]:
    """Filter SharePoint links by camera group and part index or folder name."""
    candidates = [lnk for lnk in links if cam is None or lnk.cam_group == cam]
    selected: list[tuple[ShareLink, str, str, str]] = []

    for lnk in candidates:
        site_base, _, root_folder, _ = resolve_folder_info(opener, lnk.url)
        folder_name = root_folder.rstrip("/").split("/")[-1]
        if parts:
            matched = any(
                p == str(lnk.index_in_group) or p.lower() == folder_name.lower()
                for p in parts
            )
            if not matched:
                continue
        selected.append((lnk, site_base, root_folder, folder_name))
    return selected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download MVHumanNet / MVHumanNet++ parts from SharePoint links."
    )
    parser.add_argument(
        "--links-file",
        type=Path,
        default=DEFAULT_LINKS_FILE,
        help=f"Path to links file (default: {DEFAULT_LINKS_FILE})",
    )
    parser.add_argument(
        "--cam",
        choices=["24", "48"],
        default=None,
        help="Filter by camera setup (24 or 48). Default: all.",
    )
    parser.add_argument(
        "--part",
        nargs="+",
        default=None,
        help="Part index (0, 1, ...) within the camera group or SharePoint folder name (e.g. MVHumanNet_Part_01).",
    )
    parser.add_argument(
        "--pattern",
        nargs="+",
        default=None,
        help="Glob pattern(s) to match file names/paths (e.g. '100001.tar.gz' '10000*').",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Maximum number of files to download per selected part.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/mvhumannet"),
        help="Output directory (default: data/mvhumannet).",
    )
    parser.add_argument(
        "--list-parts",
        action="store_true",
        help="List all SharePoint parts in the links file and exit.",
    )
    parser.add_argument(
        "--list-files",
        action="store_true",
        help="List files in the selected part(s) and exit without downloading.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Disable resuming partial .part files.",
    )
    parser.add_argument(
        "--extract",
        action="store_true",
        help="Extract .tar.gz archives after downloading (removes archive afterwards unless --keep-archive is set).",
    )
    parser.add_argument(
        "--keep-archive",
        action="store_true",
        help="Keep .tar.gz / .tgz archives after extracting with --extract.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    links = parse_links_file(args.links_file)
    if not links:
        print(f"No links found in {args.links_file}", file=sys.stderr)
        return 1

    opener = build_opener()

    if args.list_parts:
        print(f"Found {len(links)} SharePoint links in {args.links_file}:")
        for lnk in links:
            if args.cam and lnk.cam_group != args.cam:
                continue
            try:
                _, _, root_folder, _ = resolve_folder_info(opener, lnk.url)
                folder_name = root_folder.rstrip("/").split("/")[-1]
            except Exception as exc:
                folder_name = f"<error: {exc}>"
            print(f"  [cam={lnk.cam_group}] part={lnk.index_in_group} -> {folder_name}")
        return 0

    selected = select_links(links, args.cam, args.part, opener)
    if not selected:
        print("No matching parts found for the given --cam / --part filters.", file=sys.stderr)
        return 1

    for lnk, site_base, _, folder_name in selected:
        print(f"\n=== [cam={lnk.cam_group}] part={lnk.index_in_group} ({folder_name}) ===")
        early_limit = args.max_files if (args.max_files is not None and not args.pattern) else None
        site_base, _, items = list_sharepoint_files(opener, lnk.url, max_items=early_limit)

        if args.pattern:
            items = [
                it
                for it in items
                if any(
                    fnmatch.fnmatch(it.name, pat) or fnmatch.fnmatch(it.rel_path, pat)
                    for pat in args.pattern
                )
            ]

        if args.max_files is not None:
            items = items[: args.max_files]

        total_bytes = sum(it.size for it in items)
        print(f"Matched {len(items)} file(s), total size: {format_size(total_bytes)}")

        if args.list_files:
            for it in items:
                print(f"  {it.rel_path:40s} {format_size(it.size):>12s}")
            continue

        part_out_dir = args.out_dir / f"{lnk.cam_group}cam" / folder_name
        for it in items:
            dest = part_out_dir / it.rel_path
            download_file(opener, site_base, it, dest, resume=not args.no_resume)
            if args.extract:
                extract_archive(
                    dest,
                    part_out_dir / "extracted",
                    remove_archive=not args.keep_archive,
                )

    return 0


if __name__ == "__main__":
    if hasattr(signal, "SIGPIPE"):
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    raise SystemExit(main())
