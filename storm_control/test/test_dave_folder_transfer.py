"""Exercise Dave's Robocopy verification and deletion guards without running Robocopy."""

import contextlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from storm_control.dave import copyFolders_windows as transfer


class DaveFolderTransferTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "source"
        self.target = self.root / "target"
        self.source.mkdir()
        self.target.mkdir()
        (self.source / "data.bin").write_bytes(b"microscopy data")
        self.log_dir = self.root / "logs"
        self.log_dir.mkdir()
        self.commands = []
        self.raw_commands = []
        self.logs = []
        self.codes = []
        self.before_return = None
        self.copy_logs = []
        self.copy_nothing = False

        self.patch(transfer.tempfile, "tempdir", str(self.log_dir))
        self.patch(transfer.subprocess, "run", self.runRobocopy)
        self.delete = mock.Mock(side_effect=self.recordDeletion)
        self.patch(transfer, "_delete_folder", self.delete)
        self.console = io.StringIO()
        # Keep the worker's progress messages available for assertions.
        self.redirect = contextlib.redirect_stdout(self.console)
        self.redirect.__enter__()
        self.addCleanup(self.redirect.__exit__, None, None, None)

    def patch(self, target, name, value):
        patcher = mock.patch.object(target, name, value)
        patcher.start()
        self.addCleanup(patcher.stop)

    def runRobocopy(self, command, **kwargs):
        self.assertTrue(self.codes, "Unexpected extra Robocopy pass")
        verification = "/L" in command
        self.commands.append("verify" if verification else "copy")
        self.raw_commands.append(command)
        self.assertEqual(command[:3], ["robocopy", str(self.source), str(self.target)])
        for option in transfer.COPY_OPTIONS + transfer.RETRY_OPTIONS:
            self.assertIn(option, command)
        self.assertNotIn("/MIR", command)
        self.assertNotIn("/PURGE", command)
        if verification:
            self.assertIn("/FP", command)
            self.assertIn("/TS", command)
            self.assertIn("/BYTES", command)
            self.assertNotIn("/NFL", command)
            self.assertNotIn("/NDL", command)
            self.assertNotIn("/NJS", command)
            fp = kwargs["stdout"]
            self.assertEqual(kwargs["stderr"], subprocess.STDOUT)
            fp.write(b"Newer  15  source/data.bin\n")
            self.logs.append(Path(fp.name))
        else:
            # Copy passes write their full output to a log, not the Dave console.
            self.assertNotIn("/TEE", command)
            self.assertTrue(any(arg.startswith("/UNILOG:") for arg in command))
            self.copy_logs.append(next(arg[8:] for arg in command if arg.startswith("/UNILOG:")))
        code = self.codes.pop(0)
        if not verification and code & 1 and not self.copy_nothing:
            # Robocopy reported copied files: simulate them arriving.
            shutil.copytree(self.source, self.target, symlinks=True, dirs_exist_ok=True)
        if self.before_return is not None:
            self.before_return(self.commands[-1], code)
        return subprocess.CompletedProcess(command, code)

    def recordDeletion(self, path):
        self.assertEqual(path, str(self.source))
        self.assertFalse(self.codes, "Deletion occurred before all checks")
        self.commands.append("delete")

    def sync(self, codes, delete=True):
        self.codes = list(codes)
        transfer.sync(str(self.source), str(self.target), delete)

    def assertSourceRetained(self):
        self.delete.assert_not_called()
        self.assertTrue((self.source / "data.bin").exists())

    def test_clean_verification_deletes_without_recopying(self):
        self.sync([1, 0])
        self.assertEqual(self.commands, ["copy", "verify", "delete"])
        self.delete.assert_called_once()
        self.assertFalse(self.logs[0].exists())

    def test_network_timestamp_precision_options(self):
        local = r"D:\data"
        for unc in (r"\\allen\programs\data",
                    r"\\?\UNC\allen\programs\data",
                    "//allen/programs/data"):
            with self.subTest(path=unc):
                self.assertIn("/FFT", transfer._copy_options(local, unc))
                self.assertIn("/FFT", transfer._copy_options(unc, local))
        for path in (r"C:\data", r"\\?\C:\data", r"\\.\C:\data"):
            with self.subTest(path=path):
                self.assertNotIn("/FFT", transfer._copy_options(local, path))

    def test_matching_local_paths_keep_exact_timestamp_comparison(self):
        self.sync([1, 0])
        self.assertTrue(all("/FFT" not in command for command in self.raw_commands))

    def test_unc_copy_repair_and_verification_use_same_timestamp_precision(self):
        # Exercise the full worker with temporary local folders while
        # simulating a UNC destination; no real Windows share is required.
        self.patch(transfer, "_is_unc_path", lambda path: path == str(self.target))
        self.sync([1, 1, 1, 0])
        self.assertEqual(self.commands, ["copy", "verify", "copy", "verify", "delete"])
        self.assertTrue(all("/FFT" in command for command in self.raw_commands))
        self.assertIn("two-second timestamp comparison", self.console.getvalue())

    def test_unc_persistent_difference_still_prevents_deletion(self):
        self.patch(transfer, "_is_unc_path", lambda path: path == str(self.target))
        with self.assertRaisesRegex(RuntimeError, "verification failed"):
            self.sync([1, 1, 1, 1])
        self.assertTrue(all("/FFT" in command for command in self.raw_commands))
        self.assertSourceRetained()

    def test_destination_extras_are_allowed_without_purging_destination(self):
        self.sync([3, 2])
        self.assertEqual(self.commands, ["copy", "verify", "delete"])

    def test_verification_code_one_triggers_incremental_copy_then_reverification(self):
        self.sync([1, 1, 1, 0])
        self.assertEqual(self.commands, ["copy", "verify", "copy", "verify", "delete"])
        self.assertIn("Retrying incremental copy", self.console.getvalue())
        self.assertIn(str(self.logs[0]), self.console.getvalue())
        self.assertEqual(self.logs[0].read_bytes(), b"Newer  15  source/data.bin\n")
        self.assertFalse(self.logs[1].exists())

    def test_verification_code_three_also_retries(self):
        self.sync([3, 3, 3, 2])
        self.assertEqual(self.commands, ["copy", "verify", "copy", "verify", "delete"])

    def test_persistent_difference_stops_after_one_retry_and_preserves_logs(self):
        with self.assertRaisesRegex(RuntimeError, r"verification failed \(exit code 1\).*Source retained") as error:
            self.sync([1, 1, 1, 1])
        self.assertEqual(self.commands, ["copy", "verify", "copy", "verify"])
        self.assertSourceRetained()
        self.assertTrue(all(log.exists() for log in self.logs))
        self.assertIn(str(self.logs[-1]), str(error.exception))

    def test_verification_mismatch_or_copy_error_does_not_retry_or_delete(self):
        for code in (4, 5, 6, 7, 8, 16):
            with self.subTest(code=code):
                self.commands.clear()
                with self.assertRaisesRegex(RuntimeError, "verification failed"):
                    self.sync([1, code])
                self.assertEqual(self.commands, ["copy", "verify"])
                self.assertSourceRetained()
                self.assertTrue(self.logs[-1].exists())

    def test_initial_failed_copy_never_verifies_or_deletes(self):
        with self.assertRaisesRegex(RuntimeError, "copy failed"):
            self.sync([8])
        self.assertEqual(self.commands, ["copy"])
        self.assertSourceRetained()

    def test_failed_repair_pass_never_deletes(self):
        with self.assertRaisesRegex(RuntimeError, "copy failed"):
            self.sync([1, 1, 8])
        self.assertEqual(self.commands, ["copy", "verify", "copy"])
        self.assertSourceRetained()
        self.assertTrue(self.logs[0].exists())

    def test_copy_only_does_not_verify_or_delete(self):
        self.sync([1], delete=False)
        self.assertEqual(self.commands, ["copy"])
        self.assertSourceRetained()

    def test_destination_replaced_while_verifying_prevents_deletion(self):
        def replace_destination(phase, code):
            if phase == "verify":
                self.target.rename(self.root / "old-target")
                self.target.mkdir()
        self.before_return = replace_destination
        with self.assertRaisesRegex(RuntimeError, "Destination folder.*replaced"):
            self.sync([1, 0])
        self.assertSourceRetained()
        self.assertTrue(self.logs[0].exists())

    def test_source_replaced_while_verifying_prevents_recopy(self):
        def replace_source(phase, code):
            if phase == "verify":
                self.source.rename(self.root / "old-source")
                self.source.mkdir()
        self.before_return = replace_source
        with self.assertRaisesRegex(RuntimeError, "Source folder was replaced"):
            self.sync([1, 1])
        self.assertEqual(self.commands, ["copy", "verify"])
        self.delete.assert_not_called()
        self.assertTrue((self.root / "old-source" / "data.bin").exists())

    def test_overlapping_folders_fail_before_copy(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            transfer.sync(str(self.source), str(self.source / "nested"), True)
        self.assertEqual(self.commands, [])
        self.assertSourceRetained()


    # Timing summary printed when a transfer ends.
    def useFakeClock(self):
        self.now = 1000.0
        self.patch(transfer.time, "perf_counter", lambda: self.now)
        steps = {"copy": 600.0, "verify": 90.0}

        def advance(phase, code):
            self.now += steps[phase]
        self.before_return = advance

        def delete(path):
            self.recordDeletion(path)
            self.now += 12.0
        self.delete.side_effect = delete

    def timingLine(self):
        lines = [line for line in self.console.getvalue().splitlines()
                 if line.startswith("Dave transfer timing")]
        self.assertEqual(len(lines), 1)
        return lines[0]

    def test_timing_reports_copy_check_and_delete(self):
        self.useFakeClock()
        self.sync([1, 0])
        self.assertEqual(self.timingLine(),
                         f"Dave transfer timing (completed) for {self.source}: total 11m 42.0s"
                         " | copy 10m 00.0s | check 1m 30.0s | delete 12.0s")

    def test_timing_without_delete_skips_check_and_delete(self):
        self.useFakeClock()
        self.sync([1], delete=False)
        self.assertEqual(self.timingLine(),
                         f"Dave transfer timing (completed) for {self.source}: total 10m 00.0s"
                         " | copy 10m 00.0s | check skipped | delete skipped")

    def test_timing_counts_repair_copy_as_copy_time(self):
        self.useFakeClock()
        self.sync([1, 1, 1, 0])
        self.assertEqual(self.timingLine(),
                         f"Dave transfer timing (completed) for {self.source}: total 23m 12.0s"
                         " | copy 20m 00.0s (incl. 1 repair pass) | check 3m 00.0s | delete 12.0s")

    def test_timing_is_reported_when_transfer_fails(self):
        self.useFakeClock()
        with self.assertRaisesRegex(RuntimeError, "verification failed"):
            self.sync([1, 1, 1, 1])
        self.assertSourceRetained()
        self.assertEqual(self.timingLine(),
                         f"Dave transfer timing (failed) for {self.source}: total 23m 00.0s"
                         " | copy 20m 00.0s (incl. 1 repair pass) | check 3m 00.0s | delete skipped")

    def test_duration_format(self):
        self.assertEqual(transfer._format_duration(None), "skipped")
        self.assertEqual(transfer._format_duration(4.25), "4.2s")
        self.assertEqual(transfer._format_duration(65.0), "1m 05.0s")
        self.assertEqual(transfer._format_duration(3 * 3600 + 7 * 60 + 9.5), "3h 07m 09.5s")


    # No destination: delete only, without copy or check.
    def test_empty_destination_deletes_without_copy_or_check(self):
        self.useFakeClock()
        for target in ("", "   "):
            with self.subTest(target=repr(target)):
                self.commands.clear()
                self.console.truncate(0)
                self.console.seek(0)
                transfer.sync(str(self.source), target, True)
                self.assertEqual(self.commands, ["delete"])
                self.assertIn("without copying", self.console.getvalue())
                self.assertEqual(self.timingLine(),
                                 f"Dave transfer timing (completed) for {self.source}: total 12.0s"
                                 " | copy skipped | check skipped | delete 12.0s")

    def test_empty_destination_without_delete_source_does_nothing(self):
        with self.assertRaisesRegex(ValueError, "delete_source is False; nothing was done"):
            transfer.sync(str(self.source), "", False)
        self.assertEqual(self.commands, [])
        self.assertSourceRetained()

    def test_empty_destination_refuses_to_delete_a_link(self):
        link = self.root / "link"
        link.symlink_to(self.source, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "directory link"):
            transfer.sync(str(link), "", True)
        self.assertEqual(self.commands, [])
        self.assertSourceRetained()

    def test_empty_destination_missing_source_fails(self):
        with self.assertRaises(FileNotFoundError):
            transfer.sync(str(self.root / "missing"), "", True)
        self.delete.assert_not_called()


    # Independent file check before deletion (the 2026-12-12 Torrey incident:
    # Robocopy reported nothing to copy and the source was deleted).
    def test_robocopy_reporting_nothing_copied_cannot_delete(self):
        (self.source / "sub").mkdir()
        (self.source / "sub" / "tile_001.zarr").write_bytes(b"x" * 100)
        with self.assertRaisesRegex(RuntimeError, r"2 of 2 source files are missing.*Source retained"):
            self.sync([0, 0])
        self.assertEqual(self.commands, ["copy", "verify"])
        self.assertSourceRetained()
        self.assertTrue((self.source / "sub" / "tile_001.zarr").exists())
        self.assertTrue(Path(self.copy_logs[0]).exists(), "copy log kept for diagnosis")

    def test_robocopy_claiming_copy_without_files_cannot_delete(self):
        self.copy_nothing = True
        with self.assertRaisesRegex(RuntimeError, "1 of 1 source files are missing"):
            self.sync([1, 0])
        self.assertSourceRetained()

    def test_size_mismatch_at_destination_prevents_deletion(self):
        self.copy_nothing = True
        (self.target / "data.bin").write_bytes(b"truncated")
        with self.assertRaisesRegex(RuntimeError, "1 differ in size"):
            self.sync([1, 0])
        self.assertSourceRetained()

    def test_missing_file_report_lists_files(self):
        with self.assertRaisesRegex(RuntimeError, r"Full list: (\S+\.txt)") as error:
            self.sync([0, 0])
        report = error.exception.args[0].split("Full list: ")[1].split(".txt")[0] + ".txt"
        self.assertEqual(Path(report).read_text().splitlines(), ["missing\tdata.bin"])

    def test_confirmed_files_are_reported_and_logs_removed(self):
        (self.source / "sub").mkdir()
        (self.source / "sub" / "b.bin").write_bytes(b"y" * 2048)
        self.sync([1, 0])
        self.assertEqual(self.commands, ["copy", "verify", "delete"])
        self.assertIn("confirmed all 2 files (2.01 KB)", self.console.getvalue())
        self.assertFalse(any(Path(log).exists() for log in self.copy_logs))

    def test_link_inside_source_prevents_deletion(self):
        (self.source / "linked").symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(RuntimeError, "link or placeholder"):
            self.sync([1, 0])
        self.assertSourceRetained()

    def test_unreadable_source_folder_prevents_deletion(self):
        if os.name == "nt" or os.geteuid() == 0:
            self.skipTest("needs a non-root POSIX user to make a folder unreadable")
        locked = self.source / "locked"
        locked.mkdir()
        (locked / "c.bin").write_bytes(b"z")
        locked.chmod(0)
        self.addCleanup(locked.chmod, 0o755)
        with self.assertRaises(RuntimeError):
            self.sync([1, 0])
        self.assertSourceRetained()

    def test_long_path_prefix_on_windows(self):
        with mock.patch.object(transfer.os, "name", "nt"):
            self.assertEqual(transfer._long_path(r"C:\data\run"), r"\\?\C:\data\run")
            self.assertEqual(transfer._long_path(r"\\allen\share\run"), r"\\?\UNC\allen\share\run")
            self.assertEqual(transfer._long_path(r"\\?\C:\x"), r"\\?\C:\x")


if __name__ == "__main__":
    unittest.main()
