"""Exercise Dave's Robocopy verification and deletion guards without running Robocopy."""

import contextlib
import io
from pathlib import Path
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
        code = self.codes.pop(0)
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


if __name__ == "__main__":
    unittest.main()
