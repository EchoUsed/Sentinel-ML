import psutil
import time
from datetime import datetime, timezone


class BehaviorCollector:
    def __init__(self, directory, scenarios):
        self.directory = directory
        self.scenarios = scenarios
        self.process = psutil.Process()

    def collect(self, scenario, duration=1.0):
        files_before = set(self.directory.iterdir())
        io_before = self.process.io_counters()
        cpu_before = self.process.cpu_times()
        connections_before = self.scenarios.connections

        start = time.perf_counter()

        self.scenarios.run(scenario)

        remaining = duration - (time.perf_counter() - start)

        if remaining > 0:
            time.sleep(remaining)

        elapsed = time.perf_counter() - start

        cpu_after = self.process.cpu_times()
        io_after = self.process.io_counters()

        files_after = set(self.directory.iterdir())

        cpu_delta = (
            cpu_after.user + cpu_after.system
            - cpu_before.user - cpu_before.system
        )

        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "cpu_percent": round(100 * cpu_delta / elapsed, 4),
            "read_bytes_s": round(
                (io_after.read_bytes - io_before.read_bytes)
                / elapsed, 4
            ),
            "write_bytes_s": round(
                (io_after.write_bytes - io_before.write_bytes)
                / elapsed, 4
            ),
            "created_files_s": round(
                len(files_after - files_before) / elapsed, 4
            ),
            "connections_s": round(
                (self.scenarios.connections - connections_before)
                / elapsed, 4
            )
        }
