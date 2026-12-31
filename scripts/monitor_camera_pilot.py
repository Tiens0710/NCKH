"""Measure two authorized realtime gateway endpoints. See --help."""

import argparse
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import http.client
import json
import math
import os
from queue import Empty, Queue
import re
import signal
import socket
from threading import Event, Thread
import time
from urllib.parse import urlsplit


MAX_BODY = 1024 * 1024
MAX_AGE_MS = 3000


@dataclass(frozen=True)
class Endpoint:
    camera_id: str
    url: str
    token: str = field(repr=False)


@dataclass(frozen=True)
class Sample:
    status: str
    age_ms: int = 0
    frame_key: tuple = ()


def read_sample(endpoint, timeout, connected):
    url = urlsplit(endpoint.url)
    connection_type = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    connection = connection_type(url.hostname, url.port, timeout=timeout)
    try:
        connection.connect()
        if not connected(connection.sock):
            return Sample("timeout")
        connection.request("GET", url.path, headers={
            "Authorization": f"Bearer {endpoint.token}",
            "Accept": "application/json",
            "Cache-Control": "no-cache",
        })
        response = connection.getresponse()
        if response.status != 200:
            return Sample(f"http_{response.status}")
        body = response.read(MAX_BODY + 1)
        if len(body) > MAX_BODY:
            return Sample("oversize")
        data = json.loads(body)
        if not isinstance(data, dict) or data.get("camera_id") != endpoint.camera_id:
            return Sample("invalid_snapshot")
        status = data.get("status")
        frame = data.get("frame")
        if status in ("waiting", "stale") and "frame" in data and frame is None:
            return Sample(status)
        age = data.get("age_ms")
        if status != "ready" or type(age) is not int or age < 0 or not isinstance(frame, dict):
            return Sample("invalid_snapshot")
        sequence = frame.get("sequence")
        received_at = frame.get("received_at")
        if (type(sequence) is not int or sequence < 1
                or type(received_at) not in (int, float) or not math.isfinite(received_at)):
            return Sample("invalid_snapshot")
        if age > MAX_AGE_MS:
            return Sample("stale")
        return Sample("fresh", age, (sequence, received_at))
    except TimeoutError:
        return Sample("timeout")
    except (OSError, http.client.HTTPException):
        return Sample("transport_error")
    except (ValueError, OverflowError, RecursionError):
        return Sample("invalid_snapshot")
    finally:
        connection.close()


class Probe:
    """Give each camera one in-flight GET and discard replies past the poll deadline."""

    def __init__(self, endpoint):
        self.endpoint = endpoint
        self.thread = None
        self.socket = None
        self.cancelled = Event()

    def start(self, timeout):
        if self.thread is not None and self.thread.is_alive():
            return None
        result = Queue(maxsize=1)
        self.socket = None
        self.cancelled.clear()

        def connected(connection_socket):
            self.socket = connection_socket
            return not self.cancelled.is_set()

        def request():
            sample = read_sample(self.endpoint, timeout, connected)
            result.put((time.monotonic(), sample))

        self.thread = Thread(target=request, daemon=True)
        self.thread.start()
        return result

    def collect(self, result, deadline):
        if result is not None:
            try:
                received, sample = result.get(timeout=max(0, deadline - time.monotonic()))
                if received <= deadline:
                    return sample
            except Empty:
                pass
            self.cancelled.set()
            if self.socket is not None:
                try:
                    self.socket.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
        return Sample("timeout")


def percentile(histogram, count, fraction):
    if not count:
        return None
    remaining = math.ceil(count * fraction)
    for age, frequency in sorted(histogram.items()):
        remaining -= frequency
        if remaining <= 0:
            return age


@dataclass
class CameraMetrics:
    counts: Counter = field(default_factory=Counter)
    ages: Counter = field(default_factory=Counter)
    last_frame: tuple = ()
    fresh_frames: int = 0
    outage_start: float | None = None
    outages: list = field(default_factory=list)

    def observe(self, sample, offset):
        self.counts[sample.status] += 1
        if sample.status != "fresh":
            if self.outage_start is None:
                self.outage_start = offset
            return

        self.ages[sample.age_ms] += 1
        if sample.frame_key != self.last_frame:
            self.fresh_frames += 1
            self.last_frame = sample.frame_key
        if self.outage_start is not None:
            self.outages.append((self.outage_start, offset))
            self.outage_start = None

    def summary(self, elapsed, started_at, final):
        def outage(start, recovery):
            end = elapsed if recovery is None else recovery
            return {
                "started_at": (started_at + timedelta(seconds=start)).isoformat(),
                "recovered_at": (
                    (started_at + timedelta(seconds=recovery)).isoformat() if recovery is not None else None
                ),
                "observed_duration_seconds": round(end - start, 3),
            }

        polls = sum(self.counts.values())
        fresh_polls = self.counts["fresh"]
        result = {
            "polls": polls,
            "poll_status_counts": dict(self.counts),
            "availability": round(fresh_polls / polls, 6) if polls else None,
            "fresh_frames": self.fresh_frames,
            "fresh_fps": round(self.fresh_frames / elapsed, 6) if polls and elapsed else None,
            "frame_age_samples": fresh_polls,
            "frame_age_p50_ms": percentile(self.ages, fresh_polls, .50),
            "frame_age_p95_ms": percentile(self.ages, fresh_polls, .95),
            "recovered_outages": len(self.outages),
            "open_outage": outage(self.outage_start, None) if self.outage_start is not None else None,
        }
        if final:
            result["outages"] = [outage(start, recovery) for start, recovery in self.outages]
        return result


def monitor(endpoints, duration, interval, timeout, report_interval, stop):
    probes = [Probe(endpoint) for endpoint in endpoints]
    metrics = [CameraMetrics() for _ in probes]
    started_at = datetime.now(timezone.utc)
    start = time.monotonic()
    end = start + duration

    def report(reason):
        elapsed = min(time.monotonic(), end) - start
        print(json.dumps({
            "status": reason,
            "started_at": started_at.isoformat(),
            "elapsed_seconds": round(elapsed, 3),
            "target_duration_seconds": duration,
            "poll_interval_seconds": interval,
            "cameras": {
                endpoint.camera_id: camera.summary(elapsed, started_at, reason != "running")
                for endpoint, camera in zip(endpoints, metrics)
            },
        }), flush=True)

    next_poll = start
    next_report = start + report_interval
    while not stop.is_set() and time.monotonic() < end:
        now = time.monotonic()
        if now >= next_poll:
            deadline = min(end, now + timeout)
            pending = [probe.start(deadline - now) for probe in probes]
            for probe, camera, result in zip(probes, metrics, pending):
                camera.observe(probe.collect(result, deadline), now - start)
            # Keep the cadence and skip missed ticks instead of issuing catch-up bursts.
            next_poll = start + (int((time.monotonic() - start) / interval) + 1) * interval
        if time.monotonic() >= next_report and time.monotonic() < end:
            report("running")
            next_report = time.monotonic() + report_interval
        stop.wait(max(0, min(next_poll, next_report, end) - time.monotonic()))
    report("interrupted" if stop.is_set() else "completed")


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        # argparse's diagnostics can echo unknown arguments and invalid values.
        self.exit(2, "Invalid arguments. See --help; supply tokens via environment variables.\n")


def parse_endpoint(url, token_env):
    try:
        parts = urlsplit(url)
        match = re.fullmatch(r"/cameras/([A-Za-z0-9_-]{1,80})/latest", parts.path)
        if (not match or not parts.hostname or parts.username is not None or parts.password is not None
                or "?" in url or "#" in url or not url.isascii()
                or any(character.isspace() or ord(character) < 32 for character in url)
                or parts.port == 0):
            return None
        if parts.scheme != "https" and not (
            parts.scheme == "http" and parts.hostname in ("localhost", "127.0.0.1", "::1")
        ):
            return None
        token = os.environ.get(token_env, "")
        if re.fullmatch(r"[A-Za-z0-9._~+/=-]+", token):
            return Endpoint(match[1], url, token)
    except ValueError:
        pass
    return None


def main():
    parser = ArgumentParser(
        description=__doc__,
        epilog=(
            "JSON Lines go to stdout. Availability is the fraction of fresh polls. "
            "Fresh FPS counts newly observed frame identities per elapsed second. "
            "Age percentiles cover fresh polls, including repeated frames. Outages run from "
            "the first failed poll (including startup) to the first fresh poll. The final "
            "record lists recovered outages and any open outage, including after SIGINT or SIGTERM."
        ),
    )
    parser.add_argument("--camera", nargs=2, action="append", required=True, metavar=("URL", "TOKEN_ENV"),
                        help="repeat twice with distinct camera IDs; HTTPS or loopback HTTP")
    parser.add_argument("--duration-seconds", type=float, default=86400, help="run length, at most 86400 (default)")
    parser.add_argument("--interval-seconds", type=float, default=.5, help="poll interval, at least 0.1 (default 0.5)")
    parser.add_argument("--timeout-seconds", type=float, default=2, help="per-poll request budget, up to 10 (default 2)")
    parser.add_argument("--report-seconds", type=float, default=60, help="partial report interval (default 60)")
    args = parser.parse_args()
    if len(args.camera) != 2:
        parser.exit(2, "Provide exactly two --camera URL TOKEN_ENV options.\n")
    endpoints = [parse_endpoint(*camera) for camera in args.camera]
    if any(endpoint is None for endpoint in endpoints):
        parser.exit(2, "Use valid gateway URLs and set both token environment variables.\n")
    if endpoints[0].camera_id == endpoints[1].camera_id:
        parser.exit(2, "The two gateway URLs must have distinct camera IDs.\n")
    if not (0 < args.duration_seconds <= 86400 and .1 <= args.interval_seconds <= 86400
            and 0 < args.timeout_seconds <= 10 and 0 < args.report_seconds <= 86400):
        parser.exit(2, "Timing options are out of range. See --help.\n")

    stop = Event()

    def request_stop(signum, frame):
        stop.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    monitor(endpoints, args.duration_seconds, args.interval_seconds,
            args.timeout_seconds, args.report_seconds, stop)


if __name__ == "__main__":
    main()
