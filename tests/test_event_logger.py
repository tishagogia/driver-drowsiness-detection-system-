import csv
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from event_logger import EventLogger


class EventLoggerTests(unittest.TestCase):
    def test_consecutive_drowsy_frames_are_one_episode(self):
        log = EventLogger()
        for now, drowsy in [(100, False), (101, True), (102, True), (104, False)]:
            log.update(drowsy, now)
        self.assertEqual(log.durations, [3])

    def test_close_finishes_open_episode_once(self):
        log = EventLogger()
        log.update(True, 100)
        log.close(105)
        log.close(110)
        self.assertEqual(log.durations, [5])

    def test_csv_appends_with_single_header(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "events.csv")
            for _ in range(2):
                log = EventLogger(path)
                log.update(True, 100000)
                log.update(False, 100002.5)
            with open(path, newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0][0], "start")
        self.assertEqual(rows[2][2], "2.50")

    def test_summary(self):
        log = EventLogger()
        self.assertIn("No drowsiness", log.summary())
        log.update(True, 100)
        log.update(False, 102)
        self.assertIn("Episodes: 1", log.summary())


if __name__ == "__main__":
    unittest.main()
