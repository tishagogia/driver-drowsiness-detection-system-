"""Records drowsiness episodes during a session and writes them to CSV."""

import csv
import os
from datetime import datetime, timedelta

FIELDS = ["start", "end", "duration_seconds"]


class EventLogger:
    """Turns a per-frame drowsy flag into discrete episodes.

    An episode starts when the alarm triggers and ends when it stops, so
    durations measure alarm time rather than total eye-closure time.
    """

    def __init__(self, csv_path=None):
        self.csv_path = csv_path
        self.durations = []
        self._start = None

    def update(self, is_drowsy, now):
        """Process one frame; `now` is a Unix timestamp."""
        if is_drowsy and self._start is None:
            self._start = now
        elif not is_drowsy and self._start is not None:
            self._finish(now)

    def close(self, now):
        """Finish an episode still in progress when the session ends."""
        if self._start is not None:
            self._finish(now)

    def summary(self):
        if not self.durations:
            return "No drowsiness episodes recorded."
        return (f"Episodes: {len(self.durations)} | "
                f"Total: {sum(self.durations):.1f}s | "
                f"Longest: {max(self.durations):.1f}s")

    def _finish(self, now):
        duration = now - self._start
        started = datetime.fromtimestamp(self._start)
        self._start = None
        self.durations.append(duration)
        if not self.csv_path:
            return
        is_new = not os.path.exists(self.csv_path) or os.path.getsize(self.csv_path) == 0
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if is_new:
                writer.writerow(FIELDS)
            ended = started + timedelta(seconds=duration)
            writer.writerow([started.isoformat(timespec="seconds"),
                             ended.isoformat(timespec="seconds"),
                             f"{duration:.2f}"])
