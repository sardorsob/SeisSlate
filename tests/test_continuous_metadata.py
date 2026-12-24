from copy import deepcopy
import hashlib
from pathlib import Path
import tempfile
import unittest

from obspy import UTCDateTime, read_inventory

from seisslate.continuous_metadata import read_metadata


CHANNEL = "GR.FUR..HHZ"
SECOND = 1_000_000_000


class MetadataTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "stations.xml"
        self.inventory = read_inventory().select(station="FUR", channel="HHZ")
        self.station = self.inventory[0][0]
        self.channel = self.station[0]
        self.channel.start_date = UTCDateTime(0)
        self.channel.end_date = UTCDateTime(10)
        self.channel.response.response_stages[-1].decimation_factor = 2
        self.station.start_date = None

    def load(self):
        self.inventory.write(str(self.path), format="STATIONXML")
        return read_metadata(self.path)

    def test_identity_digest_and_half_open_coverage(self):
        inventory = self.load()
        self.assertEqual(inventory.channels, (CHANNEL,))
        self.assertEqual(inventory.sha256, hashlib.sha256(self.path.read_bytes()).hexdigest())
        key = inventory.inspect(CHANNEL, 0, 10 * SECOND, 100).epoch
        self.assertIsNotNone(key)
        self.assertEqual({inventory.inspect(CHANNEL, i, i + 1, 100).epoch
                          for i in (0, 1, SECOND, 10 * SECOND - 1)}, {key})
        for start, stop in [(-1, 1), (0, 10 * SECOND + 1), (10 * SECOND, 11 * SECOND), (1, 1)]:
            self.assertIsNone(inventory.inspect(CHANNEL, start, stop, 100).epoch)
        self.assertEqual(inventory.inspect("GR.FUR.01.HHZ", 0, 1, 100).status, "No metadata")
        for rate in (0, 99.99, float("nan"), float("inf")):
            self.assertEqual(inventory.inspect(CHANNEL, 0, 1, rate).status, "Rate mismatch")

    def test_changes_and_partial_overlaps_within_a_window(self):
        other = deepcopy(self.channel)
        self.station.channels.append(other)
        other.start_date = UTCDateTime(10)
        other.end_date = None
        inventory = self.load()
        left = inventory.inspect(CHANNEL, 0, 10 * SECOND, 100).epoch
        right = inventory.inspect(CHANNEL, 10 * SECOND, 11 * SECOND, 100).epoch
        self.assertIsNotNone(left)
        self.assertIsNotNone(right)
        self.assertNotEqual(left, right)
        self.assertIsNone(inventory.inspect(CHANNEL, 0, 11 * SECOND, 100).epoch)
        other.start_date = UTCDateTime(9)
        self.assertIsNone(self.load().inspect(CHANNEL, 0, 10 * SECOND, 100).epoch)
        other.start_date = None
        self.assertEqual(self.load().inspect(CHANNEL, 0, SECOND, 100).status, "Missing epochs")

    def test_enclosing_station_bounds_and_unknown_channel_start(self):
        self.station.start_date = UTCDateTime(1)
        self.station.end_date = UTCDateTime(2)
        inventory = self.load()
        self.assertIsNone(inventory.inspect(CHANNEL, 0, 2 * SECOND, 100).epoch)
        self.assertIsNone(inventory.inspect(CHANNEL, SECOND, 3 * SECOND, 100).epoch)
        self.channel.start_date = None
        self.assertIsNone(self.load().inspect(CHANNEL, SECOND, 2 * SECOND, 100).epoch)

    def test_incomplete_or_inconsistent_response(self):
        response = self.channel.response
        stage = response.response_stages[-1]
        for obj, attr, value in [
            (self.channel, "response", None),
            (response, "instrument_sensitivity", None),
            (response, "response_stages", []),
            (response.instrument_sensitivity, "value", 0),
            (stage, "stage_gain", 0),
            (stage, "input_units", "M"),
            (stage, "decimation_factor", 1),
        ]:
            with self.subTest(attr=attr):
                original = getattr(obj, attr)
                setattr(obj, attr, value)
                self.assertIsNone(self.load().inspect(CHANNEL, 0, 1, 100).epoch)
                setattr(obj, attr, original)

    def test_malformed_end_date_cannot_become_an_open_epoch(self):
        self.load()
        raw = self.path.read_bytes()
        self.path.write_bytes(raw.replace(b'endDate="1970-', b'endDate="broken-'))
        with self.assertRaisesRegex(ValueError, "StationXML"):
            read_metadata(self.path)

    def test_wrong_format_rejected(self):
        self.path.write_bytes(b"invalid xml")
        with self.assertRaisesRegex(ValueError, "StationXML"):
            read_metadata(self.path)
