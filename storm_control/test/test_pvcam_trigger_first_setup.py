"""Test trigger-first mode selection without loading PVCAM or opening cameras."""
import ctypes
import importlib
import unittest
from unittest import mock

# Support test execution on Linux, where the Windows callback factory does
# not exist. No real DLL or camera calls are made in these tests.
with mock.patch.object(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE, create=True):
    camera_module = importlib.import_module(
        "storm_control.sc_hardware.photometrics.pvcam")
from storm_control.sc_hardware.photometrics import pvcam_constants as pvc


class TriggerFirstTests(unittest.TestCase):
    def setUp(self):
        self.cam = camera_module.PVCAMCamera.__new__(camera_module.PVCAMCamera)
        self.cam.camera_name = "Fake Kinetix"
        self.cam.hcam = pvc.int16(1)
        self.cam.exp_len = 40
        self.cam.triger_mode = 1
        self.modes = {
            "param_exposure_mode": [pvc.EXT_TRIG_INTERNAL, pvc.EXT_TRIG_TRIG_FIRST],
            "param_expose_out_mode": [pvc.EXPOSE_OUT_FIRST_ROW, pvc.EXPOSE_OUT_ANY_ROW],
        }
        self.cam.hasParameter = mock.Mock(side_effect=lambda name: name in self.modes)
        self.cam.getParameterCount = mock.Mock(side_effect=lambda name: len(self.modes[name]))
        self.cam.getParameterEnum = mock.Mock(
            side_effect=lambda name, i: (self.modes[name][i], "mode"))
        self.readbacks = {}
        self.cam.getParameterCurrent = mock.Mock(side_effect=lambda name: self.readbacks[name])
        self.cam.getParameterDefault = mock.Mock(return_value=8192)
        self.cam.setParameter = mock.Mock(side_effect=AssertionError("Direct write not allowed"))
        self.dll = mock.Mock()
        self.dll.pl_exp_setup_seq.side_effect = self.setup_seq
        self.dll.pl_exp_setup_cont.side_effect = self.setup_cont
        self.patch = mock.patch.object(camera_module, "pvcam", self.dll)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def setup_seq(self, handle, count, regions, roi, mode, exposure, frame_size):
        frame_size._obj.value = count.value * 8 * 6 * 2
        self.readbacks = {"param_exposure_mode": mode.value & 0xFF00,
                          "param_expose_out_mode": mode.value & 0xFF}
        return 1

    def setup_cont(self, handle, regions, roi, mode, exposure, frame_size, circular):
        frame_size._obj.value = 8 * 6 * 2
        return 1

    def capture(self):
        self.cam.captureSetup(0, 7, 1, 0, 5, 1, 25)

    def test_extended_constants_match_sdk_header(self):
        self.assertEqual(pvc.EXT_TRIG_INTERNAL, 1792)
        self.assertEqual(pvc.EXT_TRIG_TRIG_FIRST, 2048)
        self.assertEqual(pvc.EXT_TRIG_EDGE_RISING, 2304)

    def test_extended_mode_selects_first_row_without_direct_write(self):
        self.capture()
        args = self.dll.pl_exp_setup_seq.call_args.args
        self.assertEqual(args[4].value, 2048)
        self.assertEqual(args[1].value, 40)
        self.assertEqual(args[5].value, 25)
        self.assertEqual(self.cam.frame_bytes, 8 * 6 * 2)
        self.cam.setParameter.assert_not_called()
        self.dll.pl_set_param.assert_not_called()
        self.cam.getParameterCurrent.assert_any_call("param_exposure_mode")
        self.cam.getParameterCurrent.assert_any_call("param_expose_out_mode")

    def test_legacy_camera_retains_original_trigger_mode(self):
        self.modes["param_exposure_mode"] = [pvc.TIMED_MODE, pvc.TRIGGER_FIRST_MODE]
        with mock.patch("builtins.print") as printed:
            self.capture()
        self.assertEqual(self.dll.pl_exp_setup_seq.call_args.args[4].value, 3)
        self.assertTrue(any("First Row was not selected" in str(c) for c in printed.call_args_list))
        self.cam.getParameterCurrent.assert_not_called()

    def test_unsupported_first_row_rejected(self):
        self.modes["param_expose_out_mode"] = [pvc.EXPOSE_OUT_ANY_ROW]
        with self.assertRaisesRegex(camera_module.PVCAMException, "does not support First Row"):
            self.capture()
        self.dll.pl_exp_setup_seq.assert_not_called()

    def test_extended_trigger_without_expose_out_rejected(self):
        del self.modes["param_expose_out_mode"]
        with self.assertRaisesRegex(camera_module.PVCAMException, "no Expose Out selection"):
            self.capture()
        self.dll.pl_exp_setup_seq.assert_not_called()

    def test_setup_readback_mismatch_is_not_silently_accepted(self):
        self.cam.getParameterCurrent.side_effect = lambda p: (
            pvc.EXT_TRIG_TRIG_FIRST if p == "param_exposure_mode" else pvc.EXPOSE_OUT_ANY_ROW)
        with self.assertRaisesRegex(camera_module.PVCAMException, "readback mismatch"):
            self.capture()

    def test_untriggered_live_mode_unchanged(self):
        self.cam.triger_mode = 0
        self.capture()
        self.assertEqual(self.dll.pl_exp_setup_cont.call_args.args[3].value, pvc.TIMED_MODE)
        self.cam.hasParameter.assert_not_called()
        self.cam.setParameter.assert_not_called()
        self.dll.pl_exp_setup_seq.assert_not_called()


if __name__ == "__main__":
    unittest.main()
