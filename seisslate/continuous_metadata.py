"""Check StationXML coverage for raw comparisons without correcting waveforms."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
from math import isfinite
from pathlib import Path
import warnings

from obspy import read_inventory
from obspy.core.inventory import Response
from obspy.io.stationxml.core import validate_stationxml


@dataclass(frozen=True)
class Inspection:
    status: str
    epoch: tuple[str, str, int, int | None] | None = None


def _response_status(response: Response | None, rate: float | None) -> str:
    """Screen the declared gain chain. This does not establish calibration."""
    if not response or not response.instrument_sensitivity or not response.response_stages:
        return "Missing response"
    sensitivity = response.instrument_sensitivity
    if (not sensitivity.value or not isfinite(sensitivity.value)
            or sensitivity.frequency is None or not isfinite(sensitivity.frequency)
            or sensitivity.frequency < 0 or not sensitivity.input_units
            or not sensitivity.output_units):
        return "Invalid response"
    units = sensitivity.input_units
    output_rate = None
    for number, stage in enumerate(response.response_stages, 1):
        if (stage.stage_sequence_number != number or not stage.stage_gain
                or not isfinite(stage.stage_gain) or stage.stage_gain_frequency is None
                or not isfinite(stage.stage_gain_frequency) or stage.stage_gain_frequency < 0
                or stage.input_units != units or not stage.output_units):
            return "Invalid response"
        units = stage.output_units
        if stage.decimation_input_sample_rate is not None or stage.decimation_factor is not None:
            source_rate = stage.decimation_input_sample_rate
            factor = stage.decimation_factor
            if (not source_rate or not isfinite(source_rate) or source_rate <= 0
                    or not factor or factor <= 0):
                return "Invalid response"
            if output_rate is not None and output_rate != source_rate:
                return "Rate mismatch"
            output_rate = source_rate / factor
    if output_rate is not None and output_rate != rate:
        return "Rate mismatch"
    if units != sensitivity.output_units:
        return "Invalid response"
    return "Response present"


@dataclass(frozen=True)
class _Epoch:
    start: int | None
    end: int | None
    rate: float | None
    status: str


@dataclass(frozen=True)
class Inventory:
    channels: tuple[str, ...]
    sha256: str
    _epochs: dict[str, list[_Epoch]]

    def inspect(self, channel: str, start_ns: int, stop_ns: int, rate: float) -> Inspection:
        """Require one epoch across the entire half-open window, including partial overlaps."""
        if start_ns >= stop_ns:
            return Inspection("Invalid window")
        if channel not in self._epochs:
            return Inspection("No metadata")
        matches = []
        for epoch in self._epochs[channel]:
            if epoch.start is None:
                return Inspection("Missing epochs")
            if epoch.end is not None and epoch.end <= epoch.start:
                return Inspection("Invalid epoch")
            if epoch.start < stop_ns and (epoch.end is None or epoch.end > start_ns):
                matches.append(epoch)
        if not matches:
            return Inspection("Outside epoch")
        if len(matches) > 1:
            return Inspection("Multiple epochs")
        epoch = matches[0]
        assert epoch.start is not None
        if epoch.start > start_ns or (epoch.end is not None and epoch.end < stop_ns):
            return Inspection("Epoch boundary")
        if not isfinite(rate) or rate <= 0 or epoch.rate != rate:
            return Inspection("Rate mismatch")
        if epoch.status != "Response present":
            return Inspection(epoch.status)
        return Inspection(epoch.status, (self.sha256, channel, epoch.start, epoch.end))


def read_metadata(path: Path) -> Inventory:
    raw = path.read_bytes()
    # ObsPy can otherwise turn a malformed endDate into an open-ended epoch.
    valid, errors = validate_stationxml(io.BytesIO(raw))
    if not valid:
        raise ValueError(f"Invalid StationXML: {errors[0]}")
    # A skipped channel could conceal an overlapping response.
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        try:
            inventory = read_inventory(io.BytesIO(raw), format="STATIONXML")
        except Exception as exc:
            raise ValueError(f"Cannot read StationXML: {exc}") from exc
    epochs: dict[str, list[_Epoch]] = {}
    for network in inventory:
        for station in network:
            for channel in station:
                code = ".".join((network.code, station.code, channel.location_code, channel.code))
                nodes = (network, station, channel)
                start = None
                if channel.start_date is not None:
                    start = max(node.start_date.ns for node in nodes if node.start_date is not None)
                end = min((node.end_date.ns for node in nodes if node.end_date is not None),
                          default=None)
                rate = channel.sample_rate
                status = _response_status(channel.response, rate)
                epochs.setdefault(code, []).append(_Epoch(start, end, rate, status))
    if not epochs:
        raise ValueError("No channels in StationXML")
    return Inventory(tuple(sorted(epochs)), hashlib.sha256(raw).hexdigest(), epochs)
