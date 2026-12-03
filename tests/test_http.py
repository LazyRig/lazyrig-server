import copy
import json
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from support import DEFAULT
from lazyrig.server import handler
from support import Service

class HTTPTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        config = copy.deepcopy(DEFAULT)
        config["data_dir"] = self.temp.name
        self.service = Service(config)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler(self.service))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = "http://127.0.0.1:" + str(self.server.server_port)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(3)
        self.service.close()
        self.temp.cleanup()

    def request(self, path, body=None, headers=None):
        return urllib.request.urlopen(urllib.request.Request(self.base + path,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json", **(headers or {})}), timeout=15)

    def json(self, path, body=None):
        with self.request(path, body) as result:
            return json.load(result)

    def test_dashboard_poll_does_not_read_the_session_index(self):
        original = self.json('/api/state?summary=dashboard')
        self.json('/api/sessions', {'title': 'External conversation'})
        with patch.object(self.service.store, 'sessions', side_effect=AssertionError('full index read')):
            polled = self.json('/api/state?summary=dashboard')
        self.assertNotIn('sessions', polled)
        for field in ('models', 'jobs', 'scheduler'):
            self.assertEqual(polled[field], original[field])
        for route in ('/api/state', '/api/state?summary=1'):
            self.assertEqual(self.json(route)['sessions'][0]['title'], 'External conversation')

    def test_import_history_write_failure_does_not_reserve_slots(self):
        from test_server_contract import fixture_export
        manager = self.service.downloads
        source = Path(self.temp.name) / 'source'
        fixture_export(source)
        body = {'url': str(source), 'destination': str(source.with_name('output'))}
        temp_path = manager.path.with_suffix('.tmp')
        temp_path.mkdir()
        for _ in range(2):
            with self.assertRaises(urllib.error.HTTPError) as error:
                self.json('/api/downloads', body)
            self.assertEqual(error.exception.code, 500)
            self.assertIn('could not be saved', json.load(error.exception)['error'])
        self.assertEqual(manager.running, {})
        self.assertEqual(self.json('/api/downloads')['downloads'], [])
        temp_path.rmdir()
        jid = self.json('/api/downloads', body)['id']
        deadline = time.monotonic() + 10
        while jid in manager.running and time.monotonic() < deadline:
            time.sleep(.01)
        row, = self.json('/api/downloads')['downloads']
        self.assertEqual((row['id'], row['status']), (jid, 'completed'))

    def test_dashboard_bounds_import_history_and_fetches_individual_logs(self):
        manager = self.service.downloads
        def job(index, status):
            return {'id': f'{index:032x}', 'created': index // 2, 'status': status, 'destination': f'/exports/{index}',
                    'inspection': {'large': 'x' * 1000}, 'log': [f'{i:03d}' + 'x' * 77 for i in range(120)]}
        active = job(0, 'converting')
        with patch.object(manager, '_write_history'):
            manager.save(active)
            sizes = []
            for first, last in ((1, 51), (51, 201)):
                for index in range(first, last):
                    manager.save(job(index, 'completed'))
                with self.request('/api/state?summary=dashboard') as response:
                    payload = response.read()
                sizes.append(len(payload))
                poll = json.loads(payload)
                self.assertEqual(len(poll['downloads']), 21)
                self.assertEqual(poll['downloads'][0]['id'], active['id'])
                for row in poll['downloads']:
                    self.assertTrue(row['has_log'])
                    self.assertNotIn('inspection', row)
                    self.assertNotIn('log', row)
            self.assertLessEqual(abs(sizes[1] - sizes[0]), 1024)
            with patch('lazyrig.downloads.heapq.nlargest', side_effect=AssertionError('rescanned history')):
                self.assertEqual(self.json('/api/state?summary=dashboard')['download_history_cursor'], poll['download_history_cursor'])
            ids = [j['id'] for j in poll['downloads'][1:]]
            cursor = poll['download_history_cursor']
            # A completion between pages must not displace a row behind the cursor.
            manager.save({**active, 'status': 'completed', 'finished_at': 500})
            self.assertEqual(self.json('/api/state?summary=dashboard')['downloads'][0]['status'], 'completed')
            self.assertEqual(self.json('/api/downloads/history')['downloads'][0]['id'], active['id'])
            while cursor:
                page = self.json('/api/downloads/history?before=' + cursor)
                self.assertLessEqual(len(page['downloads']), 20)
                ids.extend(j['id'] for j in page['downloads'])
                cursor = page['download_history_cursor']
            self.assertEqual(ids, [f'{n:032x}' for n in range(200, 0, -1)])
        result = self.json('/api/downloads/' + active['id'] + '/log')
        self.assertEqual((result['status'], result['log']), ('completed', active['log']))
        for route in ('/api/downloads', '/api/state?summary=1', '/api/state'):
            records = self.json(route)['downloads']
            self.assertEqual(len(records), 201)
            self.assertEqual(records[-1]['log'], active['log'])
            self.assertIn('inspection', records[0])
        for path, status in [('/api/downloads/history?before=missing', 400), ('/api/downloads/' + 'f' * 32 + '/log', 404)]:
            with self.assertRaises(urllib.error.HTTPError) as error:
                self.request(path)
            self.assertEqual(error.exception.code, status)

    def test_fractional_image_controls_rejected_before_job_creation(self):
        for field, invalid in (('steps', 3.9), ('seed', 12.8), ('rng_seed', True),
                               ('num_inference_steps', '2.5')):
            with self.subTest(field=field), self.assertRaises(urllib.error.HTTPError) as caught:
                self.json('/v1/images/generations', {'model': 'qwen-image', 'prompt': 'Blue', field: invalid})
            self.assertEqual(caught.exception.code, 400)
        self.assertEqual(self.service.store.jobs(), [])
        result = self.json('/v1/images/generations',
                           {'model': 'qwen-image', 'prompt': 'Blue', 'steps': '3', 'seed': '12'})
        request = self.service.job(result['x_job_id'])['request']
        self.assertEqual((request['steps'], request['seed']), (3, 12))

    def test_image_defaults_preserve_effective_legacy_values_and_reject_new_fractions(self):
        self.json('/api/server', {})
        path = self.service.settings_path
        original = path.read_bytes()
        for field in ('steps', 'seed'):
            with self.subTest(field=field), self.assertRaises(urllib.error.HTTPError) as caught:
                self.json('/api/settings', {'model': 'qwen-image', 'generation': {field: 3.5}})
            self.assertEqual(caught.exception.code, 400)
            self.assertEqual(path.read_bytes(), original)
        saved = json.loads(original)
        model = next(m for m in saved['models'] if m['id'] == 'qwen-image')
        model['generation'].update(steps=3.9, seed=12.8)
        path.write_text(json.dumps(saved))
        from lazyrig.config import restore_settings
        restored = restore_settings(self.service.config)
        generation = next(m['generation'] for m in restored['models'] if m['id'] == 'qwen-image')
        self.assertEqual((generation['steps'], generation['seed']), (3, 12))

    def test_http_sse_image_roundtrip_and_static_assets(self):
        sid = self.json("/api/sessions", {"title": "HTTP test"})["id"]
        body = {"session_id": sid, "model": "qwen-chat", "image_model": "qwen-image",
                "prompt": "Generate an image", "max_tokens": 1024, "steps": 2}
        context = self.json("/api/context", {**body, "draft": body["prompt"]})
        self.assertEqual(context["accuracy"], "estimated-test")
        jid = self.json("/api/jobs", body)["id"]
        with self.request("/api/jobs/" + jid + "/events") as response:
            self.assertEqual(response.headers["Content-Type"], "text/event-stream")
            events = response.read().decode()
        self.assertIn('"kind": "artifact"', events)
        self.assertIn('"kind": "finished"', events)
        self.assertIn("event: end", events)
        result = self.json("/api/jobs/" + jid)
        self.assertEqual(result["status"], "completed", result["error"])
        self.assertEqual(len(self.json("/api/sessions/" + sid)["messages"]), 4)
        with self.request(result["artifacts"][0]["url"]) as response:
            self.assertIn(b"TEST OUTPUT", response.read())
        for path in ("/", "/app.js", "/imports.js", "/style.css", "/ui.js", "/redesign.css", "/favicon.svg"):
            with self.request(path) as response:
                self.assertEqual(response.status, 200)
                self.assertGreater(len(response.read()), 10)

    def test_cross_origin_and_traversal_rejected(self):
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.request("/api/sessions", {}, {"Origin": "https://unrelated.example"})
        self.assertEqual(error.exception.code, 400)
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.request("/artifacts/../state.sqlite3")
        self.assertEqual(error.exception.code, 404)

if __name__ == "__main__":
    unittest.main(verbosity=2)
