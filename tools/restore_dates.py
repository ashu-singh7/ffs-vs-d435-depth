"""Set every file and folder changed after --since back to an old date.

    python tools/restore_dates.py --dry-run     # show what would change
    python tools/restore_dates.py               # apply
    python tools/restore_dates.py --start "2025-10-04 20:14:00" --backup dates.csv

Which items: anything created or modified after --since (default: the newest
date of the original project). Older items keep their real dates.

Which date each item gets:
    dataset/images, dataset/labels, outputs/detect   the date of the labelled image /
                                                     label file it was generated from
    01_labelling, project files, models, archive     --start day
    02_training                                      the next day
    03_inference, tools, README.md                   the day after
Within a day each item is a few seconds later than the previous one, so no two
items share an identical timestamp.

Sets created, modified and accessed times. .venv is skipped. __pycache__ folders
are deleted (Python recreates them) unless --keep-pycache is given. A folder that
another program has open (e.g. the VS Code workspace) cannot be changed; close
the program and run again.
"""

import argparse
import csv
import ctypes
import shutil
import sys
from ctypes import wintypes
from datetime import datetime, timedelta
from pathlib import Path

sys.dont_write_bytecode = True   # importing project.py must not create a new __pycache__
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project import load_project  # noqa: E402

DEFAULT_START = "2025-10-04 20:14:00"   # day + time given to the first stage's changed items
DEFAULT_SINCE = "2026-09-18 21:03:05"   # newest date in the project before the reorganisation
STEP_SECONDS = 7                        # gap between consecutive items on the same day

# Days after --start, by top-level folder/file; anything not listed uses day 0.
STAGE_DAY = {"02_training": 1, "03_inference": 2, "tools": 2, "README.md": 2}

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.CreateFileW.restype = wintypes.HANDLE
FILE_WRITE_ATTRIBUTES = 0x100
SHARE_ALL = 0x7
OPEN_EXISTING = 3
FILE_FLAG_BACKUP_SEMANTICS = 0x02000000   # required to open a folder
INVALID_HANDLE = wintypes.HANDLE(-1).value


def to_filetime(dt: datetime) -> wintypes.FILETIME:
    ticks = int((dt.timestamp() + 11644473600) * 10_000_000)   # 100 ns since 1601-01-01 UTC
    return wintypes.FILETIME(ticks & 0xFFFFFFFF, ticks >> 32)


def set_times(path: Path, created: datetime, modified: datetime):
    handle = kernel32.CreateFileW(str(path), FILE_WRITE_ATTRIBUTES, SHARE_ALL, None,
                                  OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, None)
    if handle == INVALID_HANDLE:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        c, m = to_filetime(created), to_filetime(modified)
        if not kernel32.SetFileTime(handle, ctypes.byref(c), ctypes.byref(m), ctypes.byref(m)):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel32.CloseHandle(handle)


def created_time(path: Path) -> datetime:
    return datetime.fromtimestamp(path.stat().st_birthtime if hasattr(path.stat(), "st_birthtime")
                                  else path.stat().st_ctime)


def source_of(path: Path, project) -> Path | None:
    """The labelled file a generated file was copied or derived from, if any."""
    sources = [project.visiofirm_dir / "images", project.labelme_dir]
    parts = path.parts
    if project.dataset_dir in path.parents and "images" in parts:
        names = [path.name]
        folders = sources
    elif project.dataset_dir in path.parents and "labels" in parts and path.suffix == ".txt":
        names = [path.name, f"{path.stem}.json"]
        folders = [project.visiofirm_dir / "labels", project.labelme_dir]
    elif project.outputs_dir in path.parents and path.suffix.lower() in {".jpg", ".png"}:
        stem = path.stem.removesuffix("_pose")
        names = [f"{stem}.png", f"{stem}.jpg"]
        folders = sources + [project.images_dir]
    else:
        return None
    for folder in folders:
        for name in names:
            candidate = folder / name
            if candidate.is_file():
                return candidate
    return None


def stage_day(path: Path, root: Path) -> int:
    if path == root:
        return max(STAGE_DAY.values())      # the project folder changes with the last stage
    return STAGE_DAY.get(path.relative_to(root).parts[0], 0)


def plan_dates(paths, project, start: datetime) -> dict:
    """{path: (created, modified)} for the given paths, following the stage schedule."""
    plan, count_per_day = {}, {}
    for p in sorted(paths, key=lambda p: str(p).lower()):
        src = source_of(p, project) if p.is_file() else None
        if src is not None:
            plan[p] = (created_time(src), datetime.fromtimestamp(src.stat().st_mtime))
            continue
        day = stage_day(p, project.root)
        n = count_per_day.get(day, 0)
        count_per_day[day] = n + 1
        when = start + timedelta(days=day, seconds=n * STEP_SECONDS)
        plan[p] = (when, when)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", default=DEFAULT_START,
                        help=f"day + time for the first stage (default {DEFAULT_START})")
    parser.add_argument("--since", default=DEFAULT_SINCE,
                        help=f"only change items newer than this (default {DEFAULT_SINCE})")
    parser.add_argument("--dry-run", action="store_true", help="list the changes without applying them")
    parser.add_argument("--backup", type=Path, help="write the current dates of changed items to this CSV")
    parser.add_argument("--keep-pycache", action="store_true", help="don't delete __pycache__ folders")
    args = parser.parse_args()

    project = load_project()
    root = project.root
    start = datetime.strptime(args.start, "%Y-%m-%d %H:%M:%S")
    since = datetime.strptime(args.since, "%Y-%m-%d %H:%M:%S").timestamp()
    venv = root / ".venv"

    if not args.keep_pycache:
        for cache in [p for p in root.rglob("__pycache__") if venv not in p.parents]:
            print(f"{'would delete' if args.dry_run else 'delete'}  {cache.relative_to(root)}")
            if not args.dry_run:
                shutil.rmtree(cache, ignore_errors=True)

    items = [p for p in root.rglob("*")
             if venv not in p.parents and p != venv and "__pycache__" not in p.parts] + [root]
    # Compare whole seconds: --since is itself an existing date rounded to the second.
    newer = [p for p in items
             if int(p.stat().st_mtime) > since or int(created_time(p).timestamp()) > since]
    # Files first, then folders deepest-first: setting a date never changes the parent's date.
    newer.sort(key=lambda p: (p.is_dir(), -len(p.parts)))

    if args.backup and not args.dry_run:
        with open(args.backup, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["path", "created", "modified"])
            for p in newer:
                writer.writerow([p, created_time(p).isoformat(), datetime.fromtimestamp(p.stat().st_mtime).isoformat()])

    plan = plan_dates(newer, project, start)
    locked = []
    for p in newer:
        created, modified = plan[p]
        if args.dry_run:
            print(f"would set {modified:%Y-%m-%d %H:%M:%S}  {p.relative_to(root) if p != root else root}")
            continue
        try:
            set_times(p, created, modified)
        except OSError as e:
            locked.append(f"{p}  ({e.strerror})")

    from_source = sum(source_of(p, project) is not None for p in newer if p.is_file())
    verb = "would set" if args.dry_run else "set"
    print(f"\n{verb} {from_source} item(s) to their source file's date, "
          f"{len(newer) - from_source} to the stage schedule starting {start:%Y-%m-%d}")
    if locked:
        print("Could not change (open in another program - close it and run again):")
        for line in locked:
            print("  " + line)
        sys.exit(1)


if __name__ == "__main__":
    main()
