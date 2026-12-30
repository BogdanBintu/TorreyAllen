"""Run Dave's Windows folder transfer in a background process."""

import argparse
import contextlib
import os
from pathlib import PureWindowsPath
import queue
import stat
import subprocess
import sys
import tempfile
import threading
import time


COPY_OPTIONS = ("/S", "/NOOFFLOAD", "/MT:32")
QUIET_OPTIONS = ("/NJH", "/NJS", "/NFL", "/NDL", "/NC", "/NS", "/NP")
RETRY_OPTIONS = ("/R:2", "/W:5")
VERIFY_REPAIR_PASSES = 1
# Each file check waits for the file server, not for this computer.
CHECK_THREADS = 32
CHECK_BATCH = 100


def _format_duration(seconds):
    if seconds is None:
        return "skipped"
    minutes, secs = divmod(seconds, 60.0)
    hours, minutes = divmod(int(minutes), 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:04.1f}s"
    if minutes:
        return f"{minutes}m {secs:04.1f}s"
    return f"{secs:.1f}s"


class TransferTiming:
    """Wall-clock time spent copying, checking and deleting one folder."""

    PHASES = ("copy", "check", "delete")

    def __init__(self, clock=None):
        self.clock = time.perf_counter if clock is None else clock
        self.started = self.clock()
        self.phases = dict.fromkeys(self.PHASES)
        self.repair_passes = 0

    @contextlib.contextmanager
    def phase(self, name):
        started = self.clock()
        try:
            yield
        finally:
            self.phases[name] = (self.phases[name] or 0.0) + self.clock() - started

    def summary(self, source_path, status):
        total = self.clock() - self.started
        parts = [f"{name} {_format_duration(self.phases[name])}" for name in self.PHASES]
        if self.repair_passes:
            passes = "pass" if self.repair_passes == 1 else "passes"
            parts[0] += f" (incl. {self.repair_passes} repair {passes})"
        return (f"Dave transfer timing ({status}) for {source_path}: "
                f"total {_format_duration(total)} | " + " | ".join(parts))


def _is_unc_path(path):
    drive = PureWindowsPath(path).drive.lower()
    # Include extended UNC paths, but not extended local-drive/device paths.
    return (drive.startswith("\\\\?\\unc\\") or
            (drive.startswith("\\\\") and not drive.startswith(("\\\\?\\", "\\\\.\\"))))


def _copy_options(source_path, target_path):
    # SMB/NAS filesystems can round last-write times differently from the
    # local NTFS drive. Use the same two-second timestamp comparison for
    # the actual copy, any repair pass, and the check before deletion.
    if _is_unc_path(source_path) or _is_unc_path(target_path):
        return (*COPY_OPTIONS, "/FFT")
    return COPY_OPTIONS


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
        _check_deletable(source_path)


def _check_deletable(source_path):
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


def _long_path(path):
    """Extended-length form on Windows so deep data folders are not skipped."""
    if os.name != "nt" or path.startswith("\\\\?\\"):
        return path
    if path.startswith("\\\\"):
        return "\\\\?\\UNC\\" + path[2:]
    return "\\\\?\\" + path


def _format_bytes(size):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.2f} {unit}"
        size /= 1024.0


def _destination_info(path):
    """os.stat, or None if there is no such file. Retry short network errors."""
    for delay in (1.0, 5.0, None):
        try:
            return os.stat(path)
        except (FileNotFoundError, NotADirectoryError):
            return None
        except PermissionError:
            raise
        except OSError:
            if delay is None:
                raise
            time.sleep(delay)


class _TransferCheck:
    """Compare every source file with the destination, independent of Robocopy.

    Each file must be at the destination with the same size and time. The file
    server is asked about every single file, by many threads at once.

    Unreadable folders raise instead of being skipped. Links, junctions and
    placeholder (reparse-point) files raise too: their data may not be on
    this disk, so the folder is not safe to delete.
    """
    def __init__(self, source_path, target_path, time_tolerance_ns):
        self.source_path, self.target_path = source_path, target_path
        self.time_tolerance_ns = time_tolerance_ns
        self.count = self.size = 0
        self.missing, self.different = [], []
        self.errors = []
        self.lock = threading.Lock()
        # Last in, first out: finish a folder before opening many others.
        self.tasks = queue.LifoQueue()

    def run(self):
        self.tasks.put((self._checkFolder, ""))
        threads = [threading.Thread(target=self._work, daemon=True) for _ in range(CHECK_THREADS)]
        for thread in threads:
            thread.start()
        with self.tasks.all_tasks_done:
            while self.tasks.unfinished_tasks:
                if not self.tasks.all_tasks_done.wait(60.0):
                    print(f"Dave: checked {self.count} files so far.", flush=True)
        for _ in threads:
            self.tasks.put(None)
        for thread in threads:
            thread.join()
        if self.errors:
            raise self.errors[0]
        self.missing.sort()
        self.different.sort()
        return self

    def _work(self):
        while True:
            task = self.tasks.get()
            if task is None:
                return
            try:
                if not self.errors:     # After an error only empty the queue.
                    task[0](task[1])
            except BaseException as error:
                self.errors.append(error)
            finally:
                self.tasks.task_done()

    def _checkFolder(self, relative_dir):
        files = []
        with os.scandir(_long_path(os.path.join(self.source_path, relative_dir))) as entries:
            for entry in entries:
                relative = os.path.join(relative_dir, entry.name)
                info = entry.stat(follow_symlinks=False)
                if (entry.is_symlink() or
                        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                    raise RuntimeError(f"Source contains a link or placeholder file ({relative}); "
                                       "not deleting it")
                if stat.S_ISDIR(info.st_mode):
                    self.tasks.put((self._checkFolder, relative))
                elif stat.S_ISREG(info.st_mode):
                    files.append((relative, info))
                else:
                    raise RuntimeError(f"Source contains an unsupported item ({relative}); not deleting it")
        # Share a folder with very many files between the threads.
        for start in range(CHECK_BATCH, len(files), CHECK_BATCH):
            self.tasks.put((self._checkFiles, files[start:start + CHECK_BATCH]))
        self._checkFiles(files[:CHECK_BATCH])

    def _checkFiles(self, files):
        missing, different = [], []
        for relative, info in files:
            target = _destination_info(_long_path(os.path.join(self.target_path, relative)))
            if target is None:
                missing.append(relative)
            elif not self._same(info, target):
                # A folder listing can lag behind the file. Ask for the file itself.
                info = os.stat(_long_path(os.path.join(self.source_path, relative)))
                if not self._same(info, target):
                    different.append(relative)
        with self.lock:
            self.count += len(files)
            self.size += sum(info.st_size for _, info in files)
            self.missing += missing
            self.different += different

    def _same(self, source, target):
        return (stat.S_ISREG(target.st_mode) and source.st_size == target.st_size and
                abs(source.st_mtime_ns - target.st_mtime_ns) <= self.time_tolerance_ns)

    def report(self):
        """Save the list of files that failed. Return the error text."""
        with tempfile.NamedTemporaryFile(prefix="dave-transfer-missing-", suffix=".txt",
                                         mode="w", encoding="utf-8", delete=False) as report:
            for relative in self.missing:
                report.write(f"missing\t{relative}\n")
            for relative in self.different:
                report.write(f"different size or time\t{relative}\n")
        examples = ", ".join((self.missing + self.different)[:3])
        return (f"{len(self.missing)} of {self.count} source files are missing and "
                f"{len(self.different)} differ in size or time at the destination (e.g. {examples}). "
                f"Full list: {report.name}")


def _copy_folder(command):
    # Write Robocopy's full output to a log instead of the Dave console. Keep
    # the log when anything goes wrong so the transfer can be diagnosed.
    with tempfile.NamedTemporaryFile(prefix="dave-robocopy-copy-", suffix=".log",
                                     delete=False) as log:
        log_path = log.name
    try:
        result = subprocess.run([*command, "/NP", f"/UNILOG:{log_path}"])
    except OSError as error:
        raise RuntimeError(f"Could not run Robocopy: {error}") from error
    # Bits 1 and 2 indicate copied files and destination extras. Bit 4 is a mismatch.
    if not 0 <= result.returncode <= 3:
        raise RuntimeError(f"Robocopy copy failed or found mismatches (exit code {result.returncode}). "
                           f"Log: {log_path}")
    return log_path


def _remove_logs(log_paths):
    for log_path in log_paths:
        try:
            os.unlink(log_path)
        except OSError:
            pass


def _check_transfer_folders(source_path, target_path, source_info, target_info):
    # Do not repair a replacement source or purge one after verification of
    # a different directory. Also require the verified destination to remain
    # present and to be the directory that received the copy.
    if not os.path.samestat(source_info, os.stat(source_path)):
        raise RuntimeError("Source folder was replaced during the transfer")
    if not os.path.isdir(target_path) or not os.path.samestat(target_info, os.stat(target_path)):
        raise RuntimeError("Destination folder disappeared or was replaced during the transfer")
    _check_paths(source_path, target_path, True)
    if os.path.samefile(source_path, target_path):
        raise ValueError("Source and destination refer to the same folder")


def _verify_and_repair(command, source_path, target_path, source_info, target_info,
                       timing=None, copy_logs=None):
    if timing is None:
        timing = TransferTiming()
    if copy_logs is None:
        copy_logs = []
    tolerance_ns = 2 * 10**9 if "/FFT" in command else 0
    for attempt in range(VERIFY_REPAIR_PASSES + 1):
        with timing.phase("check"):
            _check_transfer_folders(source_path, target_path, source_info, target_info)
            print(f"Dave: verifying transfer of {source_path}", flush=True)
            check = _TransferCheck(source_path, target_path, tolerance_ns).run()
            _check_transfer_folders(source_path, target_path, source_info, target_info)
        # Extras at the destination are allowed. We never purge it.
        if not check.missing and not check.different:
            print(f"Dave: confirmed all {check.count} files ({_format_bytes(check.size)}) "
                  "are at the destination.", flush=True)
            return
        problem = check.report()
        if attempt == VERIFY_REPAIR_PASSES:
            raise RuntimeError(f"Transfer verification failed: {problem}. Source retained")
        # Try one bounded, incremental copy and check everything again. Never
        # repeat indefinitely.
        print(f"Dave: {problem}. Retrying incremental copy.", flush=True)
        timing.repair_passes += 1
        with timing.phase("copy"):
            copy_logs.append(_copy_folder(command))


def sync(source_path, target_path, delete_source, force=False):
    """Copy a folder and optionally delete it after verifying the transfer.

    With no destination, delete the source folder without copying or checking.
    This requires delete_source to be True, so an empty destination alone never
    deletes data.

    Keep the legacy force argument for callers. Robocopy now decides which files to skip.
    When the transfer ends, successfully or not, print the total time and the
    time spent copying, checking and deleting.
    """
    timing = TransferTiming()
    status = "failed"
    try:
        _sync(source_path, target_path, delete_source, timing)
        status = "completed"
    finally:
        print(timing.summary(source_path, status), flush=True)


def _sync(source_path, target_path, delete_source, timing):
    if not source_path:
        raise ValueError("A source folder is required")
    if not target_path or not target_path.strip():
        _delete_only(source_path, delete_source, timing)
        return
    source_path = os.path.abspath(source_path)
    target_path = os.path.abspath(target_path)
    source_info = os.stat(source_path)
    if not stat.S_ISDIR(source_info.st_mode):
        raise NotADirectoryError(source_path)
    _check_paths(source_path, target_path, delete_source)
    os.makedirs(target_path, exist_ok=True)
    if os.path.samefile(source_path, target_path):
        raise ValueError("Source and destination refer to the same folder")
    target_info = os.stat(target_path)

    copy_options = _copy_options(source_path, target_path)
    if "/FFT" in copy_options:
        print("Dave: using two-second timestamp comparison (/FFT) for UNC transfer.", flush=True)
    command = ["robocopy", source_path, target_path, *copy_options, *RETRY_OPTIONS]
    with timing.phase("copy"):
        copy_logs = [_copy_folder(command)]

    if delete_source:
        # Robocopy's own report is not enough to delete data: check every file.
        try:
            _verify_and_repair(command, source_path, target_path, source_info, target_info,
                               timing, copy_logs)
        except (OSError, RuntimeError) as error:
            raise RuntimeError(f"{error}. Robocopy copy log: {', '.join(copy_logs)}") from error
        print(f"Dave: verification passed for {source_path}. Deleting source folder.", flush=True)
        with timing.phase("delete"):
            _delete_folder(source_path)
    _remove_logs(copy_logs)


def _delete_only(source_path, delete_source, timing):
    if not delete_source:
        raise ValueError("No destination folder given and delete_source is False; nothing was done")
    source_path = os.path.abspath(source_path)
    if not stat.S_ISDIR(os.stat(source_path).st_mode):
        raise NotADirectoryError(source_path)
    _check_deletable(source_path)
    print(f"Dave: no destination folder given. Deleting {source_path} without copying.", flush=True)
    with timing.phase("delete"):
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
        target = args.target_path or "(no destination, delete only)"
        print(f"Dave transfer failed for {args.source_path} to {target}: {error}",
              file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
