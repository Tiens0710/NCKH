import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from backend.multicam.remote_worker import RemoteWorker, RemoteAPIError


class RemoteAPITests(unittest.TestCase):
    def worker(self, status):
        worker = RemoteWorker("https://example.test", "unit-test-secret", Path(".cache/worker-tests/api"))
        worker.client.close()
        worker.client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(status, json={})))
        self.addCleanup(worker.client.close)
        return worker

    def test_auth_failure_stops_without_leaking_secret(self):
        worker = self.worker(401)
        with patch("backend.multicam.remote_worker.time.sleep") as sleep:
            with self.assertRaises(RemoteAPIError) as caught:
                worker.api("claim")
            self.assertEqual(caught.exception.status_code, 401)
            self.assertNotIn("unit-test-secret", str(caught.exception))
            sleep.assert_not_called()

    def test_storage_failure_has_status_and_bounded_retry(self):
        worker = self.worker(500)
        with patch("backend.multicam.remote_worker.time.sleep") as sleep:
            with self.assertRaises(RemoteAPIError) as caught:
                worker.api("claim")
            self.assertEqual(caught.exception.status_code, 500)
            self.assertEqual(sleep.call_count, 2)
