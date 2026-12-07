"""Run Dave's Windows folder transfer in a background process."""

import argparse
import os
import stat
import subprocess
import sys
import tempfile


COPY_OPTIONS = ("/S", "/NOOFFLOAD", "/MT:32", "/TEE")
QUIET_OPTIONS = ("/NJH", "/NJS", "/NFL", "/NDL", "/NC", "/NS", "/NP")
RETRY_OPTIONS = ("/R:2", "/W:5")


def _check_paths(source_path, target_path, delete_source):
    source = os.path.normcase(os.path.realpath(source_path))
    target = os.path.normcase(os.path.realpath(target_path))
    try:
        common = os.path.commonpath((source, target))
    except ValueError:
        common = None  # Separate drives or UNC shares.
    if common in (source, target):
        raise ValueError("Source and destination folders overlap")

    if delete_source:
        source_entry = os.lstat(source_path)
        attributes = getattr(source_entry, "st_file_attributes", 0)
        if (os.path.ismount(source_path)
                or stat.S_ISLNK(source_entry.st_mode)
                or attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise ValueError("Cannot delete a drive root, mount point, or directory link")


def _delete_folder(source_path):
    # Concurrent transfers each need their own empty template.
    with tempfile.TemporaryDirectory(prefix="dave-empty-") as empty_path:
        result = subprocess.run(
            ["robocopy", empty_path, source_path, "/MIR", "/MT:16", "/XJ", "/SL",
             *QUIET_OPTIONS, *RETRY_OPTIONS],
            stdout=subprocess.DEVNULL)
        if result.returncode not in (0, 2):
            raise RuntimeError(f"Robocopy deletion failed (exit code {result.returncode})")
        os.rmdir(source_path)


def sync(source_path, target_path, delete_source, force=False):
    """Copy a folder and optionally delete it after verifying the transfer.

    Keep the legacy force argument for callers. Robocopy now decides which files to skip.
    """
    if not source_path or not target_path:
        raise ValueError("Both source and destination folders are required")
    source_path = os.path.abspath(source_path)
    target_path = os.path.abspath(target_path)
    source_info = os.stat(source_path)
    if not stat.S_ISDIR(source_info.st_mode):
        raise NotADirectoryError(source_path)
    _check_paths(source_path, target_path, delete_source)
    os.makedirs(target_path, exist_ok=True)
    if os.path.samefile(source_path, target_path):
        raise ValueError("Source and destination refer to the same folder")

    command = ["robocopy", source_path, target_path, *COPY_OPTIONS, *RETRY_OPTIONS]
    result = subprocess.run(command)
    # Bits 1 and 2 indicate copied files and destination extras. Bit 4 is a mismatch.
    if not 0 <= result.returncode <= 3:
        raise RuntimeError(f"Robocopy copy failed or found mismatches (exit code {result.returncode})")

    if delete_source:
        # Recheck metadata before purging in case any files changed during the copy.
        result = subprocess.run([*command, "/L", *QUIET_OPTIONS], stdout=subprocess.DEVNULL)
        if result.returncode not in (0, 2) or not os.path.isdir(target_path):
            raise RuntimeError(f"Robocopy verification failed (exit code {result.returncode})")
        if not os.path.samestat(source_info, os.stat(source_path)):
            raise RuntimeError("Source folder was replaced during the transfer")
        _delete_folder(source_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_path")
    parser.add_argument("target_path")
    parser.add_argument("delete_source", choices=("True", "False"))
    parser.add_argument("force", choices=("True", "False"), nargs="?", default="False",
                        help=argparse.SUPPRESS)
    args = parser.parse_args()

    try:
        sync(args.source_path, args.target_path, args.delete_source == "True", args.force == "True")
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Dave transfer failed for {args.source_path} to {args.target_path}: {error}",
              file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
