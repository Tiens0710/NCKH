import asyncio
from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import httpx
import numpy as np
from backend.realtime_gateway import Engine, create_app, load_config


class DetectorDouble:
    metadata = {"name": "test-double", "device": "cpu"}
    def predict(self, image, threshold):
        return [{"xyxy": [2, 3, 50, 70], "score": .9}]


class RealtimeGatewayTests(unittest.TestCase):
    def test_gateway_requires_the_research_checkpoint(self):
        with TemporaryDirectory() as directory:
            config = {"consent": True, "cameras": [{"id": "gate", "video_path": "input.mp4"}]}
            path = Path(directory) / "config.json"
            (path.parent / "input.mp4").touch()
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "People checkpoint"):
                load_config(path)
            (path.parent / "wrong.pth").write_bytes(b"unexpected weights")
            config["checkpoint"] = "wrong.pth"
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_config(path)

    def test_resizes_only_the_selected_frame(self):
        engine = self.engine()
        camera = engine.cameras["gate"]
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        with patch("backend.realtime_gateway.cv2.resize", wraps=cv2.resize) as resize:
            for _ in range(4):
                camera.offer(image)
            resize.assert_not_called()
            self.assertTrue(engine.detect_latest(camera))
            resize.assert_called_once()
        self.assertEqual(engine.snapshot("gate")["frame"]["width"], 960)

    def engine(self):
        return Engine({"cameras": [{"id": "gate", "video_path": "test.mp4"}]}, DetectorDouble())

    def test_latest_frame_replaces_backlog_and_results_match_processed_frame(self):
        engine = self.engine(); camera = engine.cameras['gate']
        for i in range(20):
            camera.offer(np.full((90, 160, 3), i, dtype=np.uint8))
        self.assertTrue(engine.detect_latest(camera))
        result = engine.snapshot('gate')
        self.assertEqual(result['frame']['sequence'], 20)
        self.assertEqual(result['frame']['width'], 160)
        self.assertEqual(result['frame']['detections'][0]['xyxy'], [2, 3, 50, 70])
        self.assertTrue(result['frame']['jpeg'].startswith('/9j/'))
        self.assertTrue(result['simulation'])
        self.assertFalse(engine.detect_latest(camera))
        camera.offer(np.zeros((90, 160, 3), dtype=np.uint8))
        self.assertEqual(engine.snapshot('gate')['frame']['sequence'], 20)

    def test_stale_frames_and_failed_camera_are_not_shown_as_current(self):
        engine = self.engine(); camera = engine.cameras['gate']
        camera.offer(np.zeros((90, 160, 3), dtype=np.uint8))
        camera.frame.received_tick = time.monotonic() - 4
        self.assertFalse(engine.detect_latest(camera))
        camera.offer(np.zeros((90, 160, 3), dtype=np.uint8)); engine.detect_latest(camera)
        camera.result['received_tick'] = time.monotonic() - 4
        self.assertEqual(engine.snapshot('gate')['status'], 'stale')
        self.assertIsNone(engine.snapshot('gate')['frame'])

    def test_capture_outage_goes_stale_and_recovers_while_other_camera_advances(self):
        disconnected = Event()
        images = {
            "fake-gate.mp4": np.zeros((90, 160, 3), dtype=np.uint8),
            "fake-yard.mp4": np.zeros((90, 128, 3), dtype=np.uint8),
        }
        engine = Engine({"target_fps": 10, "cameras": [
            {"id": "gate", "video_path": "fake-gate.mp4"},
            {"id": "yard", "video_path": "fake-yard.mp4"},
        ]}, DetectorDouble())

        @contextmanager
        def open_source(source, *, timeout, options):
            def decode(*, video):
                while not engine.stop.is_set():
                    if source == "fake-gate.mp4" and disconnected.is_set():
                        raise OSError("Simulated camera disconnect")
                    yield SimpleNamespace(to_ndarray=lambda *, format: images[source])

            yield SimpleNamespace(
                streams=SimpleNamespace(video=[SimpleNamespace(average_rate=20)]),
                decode=decode,
            )

        async def run():
            token = "test-token"
            app = create_app(engine, token, [])
            transport = httpx.ASGITransport(app=app)
            async with app.router.lifespan_context(app), httpx.AsyncClient(
                transport=transport,
                base_url="http://gateway.test",
                headers={"Authorization": f"Bearer {token}"},
            ) as client:
                async def latest(camera):
                    response = await client.get(f"/cameras/{camera}/latest")
                    self.assertEqual(response.status_code, 200)
                    return response.json()

                async def wait_for(description, condition, *, check_yard=False):
                    deadline = time.monotonic() + 8
                    while True:
                        gate = await latest("gate")
                        yard = await latest("yard")
                        if check_yard:
                            self.assertEqual(yard["status"], "ready")
                            self.assertEqual(yard["source_status"], "receiving")
                            self.assertEqual(yard["frame"]["width"], 128)
                        if condition(gate, yard):
                            return gate, yard
                        if time.monotonic() >= deadline:
                            self.fail(f"Timed out waiting for {description}. "
                                      f"Gate: {gate['status']}/{gate['source_status']}. "
                                      f"Yard: {yard['status']}/{yard['source_status']}.")
                        await asyncio.sleep(.05)

                gate_before, yard_before = await wait_for(
                    "both cameras to publish",
                    lambda gate, yard: gate["status"] == yard["status"] == "ready",
                )
                disconnected.set()
                stale, yard_during = await wait_for(
                    "gate to become stale",
                    lambda gate, yard: gate["status"] == "stale",
                    check_yard=True,
                )
                self.assertEqual(stale["source_status"], "reconnecting")
                self.assertIsNone(stale["frame"])
                self.assertGreaterEqual(stale["age_ms"], 3000)
                self.assertGreater(yard_during["frame"]["sequence"], yard_before["frame"]["sequence"])

                disconnected.clear()
                recovered, yard_after = await wait_for(
                    "gate to recover and yard to publish again",
                    lambda gate, yard: gate["status"] == "ready"
                    and yard["frame"]["sequence"] > yard_during["frame"]["sequence"],
                    check_yard=True,
                )
                self.assertEqual(recovered["source_status"], "receiving")
                self.assertEqual(recovered["frame"]["width"], 160)
                self.assertGreater(recovered["frame"]["sequence"], gate_before["frame"]["sequence"])
                self.assertGreater(recovered["frame"]["received_at"], gate_before["frame"]["received_at"])

        with patch("av.open", new=open_source):
            try:
                asyncio.run(run())
            finally:
                # Stop the workers even if an assertion interrupts ASGI shutdown.
                engine.stop.set()
                for thread in engine.threads:
                    thread.join(timeout=1)
        self.assertFalse(any(thread.is_alive() for thread in engine.threads))

    def test_http_reads_require_gateway_token_and_reject_wrong_origin(self):
        engine = self.engine(); engine.start = lambda: None
        camera = engine.cameras['gate']; camera.offer(np.zeros((90,160,3),dtype=np.uint8)); engine.detect_latest(camera)
        async def run():
            transport = httpx.ASGITransport(app=create_app(engine, 'a'*43, ['https://campus.example']))
            async with httpx.AsyncClient(transport=transport, base_url='https://gateway.test') as client:
                self.assertEqual((await client.get('/cameras/gate/latest')).status_code, 401)
                self.assertEqual((await client.get('/cameras/other/latest', headers={'Authorization':'Bearer '+'a'*43})).status_code,404)
                response = await client.get('/cameras/gate/latest', headers={'Authorization':'Bearer '+'a'*43, 'Origin':'https://campus.example'})
                self.assertEqual(response.status_code,200)
                self.assertEqual(response.headers['cache-control'],'no-store')
                self.assertEqual(response.headers['access-control-allow-origin'],'https://campus.example')
                self.assertNotIn('a'*43,response.text)
                rejected = await client.options('/cameras/gate/latest',headers={'Origin':'https://wrong.example','Access-Control-Request-Method':'GET','Access-Control-Request-Headers':'Authorization'})
                self.assertEqual(rejected.status_code,400)
        asyncio.run(run())


if __name__ == '__main__':
    unittest.main()
