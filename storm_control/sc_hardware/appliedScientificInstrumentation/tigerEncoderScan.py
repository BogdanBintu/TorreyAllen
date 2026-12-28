"""Encoder-clocked, motorized Z scans for ASI Tiger card 2.

The HAL module owns threading and the controller mutex. All methods here
must be called with that mutex held. No serial connection is opened here.
"""

from dataclasses import dataclass
import math
import re
import time
from storm_control.sc_library import acquisitionTiming


class EncoderScanError(RuntimeError):
    pass


@dataclass(frozen=True)
class EncoderScanSettings:
    enabled: bool = False
    step_size_um: float = 0.5
    travel_distance_um: float = 20.0
    fps: float = 40.0
    start_offset_um: float = 3.0
    combine_focus_return_with_xy: bool = False

    def __post_init__(self):
        for name in ("step_size_um", "travel_distance_um", "fps"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise EncoderScanError(name + " must be finite and greater than zero")
        if not isinstance(self.combine_focus_return_with_xy, bool):
            raise EncoderScanError("combine_focus_return_with_xy must be True or False")
        if not math.isfinite(self.start_offset_um):
            raise EncoderScanError("start_offset_um must be finite")

    @property
    def speed_mm_per_s(self):
        return self.step_size_um * self.fps / 1000.0

    @property
    def encoder_divider(self):
        # Match np.round(), including ties to even. Encoder resolution is 10 nm.
        return max(1, int(round(self.step_size_um / 0.01)))


class TigerEncoderScan:
    def __init__(self, controller):
        self.controller = controller
        self.settings = EncoderScanSettings()
        self.units_per_mm = None
        # The pending restore speed is set only while the scan owns Z speed.
        # A motorized stage supplies its configured positioning speed; other
        # installations retain the speed read immediately before each scan.
        self.positioning_speed_mm_per_s = None
        self.original_speed = None
        self.scan_started = False
        self.scan_sent_at = None
        self.scan_ack_at = None
        self.prepared_settings = None

    def command(self, command):
        response = self.controller.commWithResp(command)
        if not response or ":N" in response:
            raise EncoderScanError("ASI command {!r} failed: {!r}".format(command, response))
        return response.strip()

    @staticmethod
    def axis_value(response):
        match = re.search(r"Z\s*=\s*([-+0-9.eE]+)", response)
        if match is None:
            raise EncoderScanError("Cannot parse ASI Z response: " + response)
        value = float(match.group(1))
        if not math.isfinite(value):
            raise EncoderScanError("Non-finite ASI Z response: " + response)
        return value

    def initialize(self):
        if self.units_per_mm is not None:
            return
        self.command("2SCAN Y=0 Z=9 F=0")
        self.command("2SCANV X=0 Y=0 Z=1 F=10 T=0")
        units = self.axis_value(self.command("UM Z?"))
        if units == 0:
            raise EncoderScanError("UM Z? returned zero units per millimeter")
        self.units_per_mm = units

    def apply_settings(self, settings):
        if self.scan_started:
            raise EncoderScanError("Cannot change encoder settings during a scan")
        if settings != self.settings:
            self.prepared_settings = None
        if settings.enabled:
            if self.units_per_mm is None:
                raise EncoderScanError("Encoder scan hardware has not been initialized")
        # Loading a preset must not leave ordinary Z moves at scan speed.
        # Any outstanding restoration from a failed preparation must succeed.
        self.restore_speed()
        self.settings = settings

    def prepare_film(self):
        # Match normal HAL XY behavior while leaving the scanned Z motor on.
        #self.command("J X- Y-")
        #self.command("MC X- Y- Z+")
        pass

    def state(self):
        response = self.command("2SCAN X?")
        # Prefer X=I over the X in ':A X=I'; also accept the bare ':A I' form.
        match = re.search(r"\bX\s*=\s*([A-Za-z])\b", response)
        if match is None:
            match = re.search(r":A\s+([A-Za-z])\s*$", response)
        if match is None:
            raise EncoderScanError("Cannot parse ASI scan state: " + response)
        return match.group(1)

    @acquisitionTiming.timed("ASI encoder scan setup and start",
                             fields=lambda self, reuse_setup=False: dict(
                                 reuse=reuse_setup, fps=self.settings.fps,
                                 travel_um=self.settings.travel_distance_um,
                                 step_um=self.settings.step_size_um,
                                 start_offset_um=self.settings.start_offset_um))
    def start_scan(self, reuse_setup=False):
        """Start a scan, optionally reusing the last absolute SCANR range.

        Reuse skips W Z and SCANR only. It never skips the enabled/idle
        checks. A first scan or changed settings always require preparation.
        The caller must request fresh preparation when the desired Z range
        changes, even if the XY fields are close together.
        """
        if not self.settings.enabled:
            raise EncoderScanError("Encoder scan is disabled")
        if self.scan_started or self.state() != "I":
            raise EncoderScanError("ASI scan is already active; refusing to toggle SCAN")
        # Change speed only after checking that the scan can start. Do it
        # before SCANR in case firmware computes acceleration from SPEED.
        self.restore_speed()
        positioning_speed = self.positioning_speed_mm_per_s
        if positioning_speed is None:
            positioning_speed = self.axis_value(self.command("S Z?"))
        if not math.isfinite(positioning_speed) or positioning_speed <= 0:
            raise EncoderScanError("Invalid Z positioning speed")
        self.original_speed = positioning_speed
        try:
            self.command("S Z={:.6f}".format(self.settings.speed_mm_per_s))
            if not reuse_setup or self.prepared_settings != self.settings:
                # Invalidate first so a failed preparation cannot reuse stale Z.
                self.prepared_settings = None
                response = self.command("W Z")
                if "=" in response:
                    z_units = self.axis_value(response)
                else:
                    try:
                        z_units = float(response.split()[1])
                    except (ValueError, IndexError):
                        raise EncoderScanError("Cannot parse ASI Z position: " + response)
                if not math.isfinite(z_units):
                    raise EncoderScanError("Non-finite ASI Z position")
                z0_mm = z_units / self.units_per_mm
                start_mm = z0_mm + self.settings.start_offset_um / 1000.0
                end_mm = start_mm + self.settings.travel_distance_um / 1000.0
                command = "2SCANR X={:.6f} Y={:.6f} Z={}".format(
                    start_mm, end_mm, self.settings.encoder_divider)
                print("Encoder Z scan:", command)
                self.command(command)
                self.prepared_settings = self.settings
            else:
                print("Encoder Z scan: reusing previous SCANR range")
        except Exception:
            # No SCAN toggle has been sent, so restoring speed is safe.
            # In an unsynchronized serial session this raises and leaves the
            # owed restoration recorded rather than guessing a hardware state.
            self.restore_speed()
            raise
        # Mark before sending: even a missing acknowledgment can mean motion began.
        self.scan_started = True
        # The serial handshake brackets the command, not the first exposure.
        self.scan_ack_at = None
        self.scan_sent_at = time.monotonic()
        self.command("2SCAN")
        self.scan_ack_at = time.monotonic()
        acquisitionTiming.event("ASI encoder start acknowledged")

    @acquisitionTiming.timed("ASI encoder stop and idle wait")
    def stop_scan(self, timeout=5.0):
        if self.scan_started:
            if self.state() != "I":
                # Explicit stop state P=80. Bare SCAN is a toggle and could restart.
                self.command("2SCAN X=80")
                deadline = time.monotonic() + timeout
                while self.state() != "I":
                    if time.monotonic() >= deadline:
                        raise EncoderScanError("ASI scan did not reach idle after stop")
                    time.sleep(0.02)
            self.scan_started = False
        # Keep the normal positioning speed for all subsequent non-scan moves.
        self.restore_speed()

    def restore_speed(self):
        if self.original_speed is not None:
            if self.scan_started:
                raise EncoderScanError("Cannot restore Z positioning speed while a scan may be active")
            self.command("S Z={:.6f}".format(self.original_speed))
            self.original_speed = None
