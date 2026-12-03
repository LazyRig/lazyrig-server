"""Raw MCPB upload/install HTTP contracts and administrative access checks."""
import http.client
import json
import urllib.error
import urllib.parse
import urllib.request
import unittest

import test_mcp_host_http as host_http
from test_mcp_bundle import packed_mcp_fixture, plain_bundle


class MCPBundleHTTPTests(unittest.TestCase):
    setUp = host_http.MCPHostHTTPTests.setUp
    tearDown = host_http.MCPHostHTTPTests.tearDown
    request = host_http.MCPHostHTTPTests.request
    get = host_http.MCPHostHTTPTests.get
    assert_http_error = host_http.MCPHostHTTPTests.assert_http_error

    def upload(self, raw=None, *, filename='fixture.mcpb', credential='owner', content_type='application/octet-stream', headers=None):
        request_headers = {'Content-Type': content_type}
        if credential:
            key = self.service.config['api_key' if credential == 'owner' else 'inference_api_key']
            request_headers['Authorization'] = 'Bearer ' + key
        request_headers.update(headers or {})
        url = self.base + '/api/mcp/bundles/inspect?filename=' + urllib.parse.quote(filename, safe='')
        req = urllib.request.Request(url, data=plain_bundle() if raw is None else raw, headers=request_headers)
        with urllib.request.urlopen(req, timeout=15) as response:
            return response.status, json.load(response)

    def test_upload_and_install_are_owner_only_and_cross_origin_guarded(self):
        for credential, expected in ((None, 401), ('inference', 403)):
            with self.subTest(credential=credential), self.assertRaises(urllib.error.HTTPError) as error:
                self.upload(credential=credential)
            self.assertEqual(error.exception.code, expected)
            error.exception.close()
            self.assert_http_error(expected, '/api/mcp/bundles/install', {'bundle_id': 'a' * 32}, credential=credential)
            self.assert_http_error(expected, '/api/mcp/bundles/' + 'a' * 32 + '/discard', {}, credential=credential)
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.upload(headers={'Origin': 'https://unrelated.example'})
        self.assertEqual(error.exception.code, 400)
        error.exception.close()
        self.assertEqual(self.get('/api/mcp')['servers'], [])

    def test_raw_zip_preview_install_and_retry_do_not_execute_code_or_duplicate(self):
        marker = self.directory / 'bundle-started'
        code, preview = self.upload(packed_mcp_fixture())
        self.assertEqual(code, 200)
        self.assertEqual(preview['signature'], 'not_verified')
        self.assertTrue(preview['can_install'], preview)
        self.assertFalse(marker.exists())
        self.assertEqual(self.get('/api/mcp')['servers'], [])
        body = {'bundle_id': preview['bundle_id'], 'user_config': {
            'state_file': str(self.scene), 'marker_file': str(marker), 'token': 'private-upload-token'}}
        _, installed = self.request('/api/mcp/bundles/install', body)
        self.assertEqual(installed['server']['status'], 'disconnected')
        self.assertFalse(marker.exists())
        self.assertNotIn('private-upload-token', json.dumps(installed))
        self.assertNotIn('private-upload-token', json.dumps(self.get('/api/mcp')))
        try:
            _, repeated = self.request('/api/mcp/bundles/install', body)
        except urllib.error.HTTPError as error:
            self.assertIn(error.code, {404, 409})
            error.close()
        else:
            self.assertEqual(repeated['server']['id'], installed['server']['id'])
        self.assertEqual(len(self.get('/api/mcp')['servers']), 1)

    def test_required_config_error_keeps_stage_available_for_correction(self):
        _, preview = self.upload(packed_mcp_fixture(), content_type='application/zip')
        body = {'bundle_id': preview['bundle_id'], 'user_config': {}}
        self.assert_http_error(400, '/api/mcp/bundles/install', body)
        self.assertEqual(self.get('/api/mcp')['servers'], [])
        body['user_config'] = {'state_file': str(self.scene), 'marker_file': str(self.directory / 'marker')}
        _, installed = self.request('/api/mcp/bundles/install', body)
        self.assertEqual(installed['server']['status'], 'disconnected')

    def test_bad_uploads_and_invalid_install_identifiers_are_rejected(self):
        for raw, filename, content_type in [(b'not a ZIP', 'invalid.mcpb', 'application/octet-stream'),
                                             (b'', 'empty.mcpb', 'application/octet-stream'),
                                             (plain_bundle(), 'invalid.exe', 'application/octet-stream'),
                                             (plain_bundle(), 'fixture.mcpb', 'text/plain')]:
            with self.subTest(filename=filename, content_type=content_type), self.assertRaises(urllib.error.HTTPError) as error:
                self.upload(raw, filename=filename, content_type=content_type)
            self.assertIn(error.exception.code, {400, 413, 415})
            error.exception.close()
        for invalid in ('../outside', 'https://remote.example/bundle', None):
            self.assert_http_error(400, '/api/mcp/bundles/install', {'bundle_id': invalid, 'user_config': {}})
        self.assertEqual(self.get('/api/mcp')['servers'], [])

    def test_upload_length_limit_rejects_before_waiting_for_body(self):
        connection = http.client.HTTPConnection('127.0.0.1', self.http.server_port, timeout=3)
        try:
            connection.putrequest('POST', '/api/mcp/bundles/inspect?filename=oversized.mcpb')
            connection.putheader('Authorization', 'Bearer ' + self.service.config['api_key'])
            connection.putheader('Content-Type', 'application/octet-stream')
            connection.putheader('Content-Length', str(64 * 1024 * 1024 + 1))
            connection.endheaders()
            # Deliberately do not send an oversized body: reject its declared length.
            response = connection.getresponse()
            self.assertEqual(response.status, 413)
            self.assertIn('error', json.loads(response.read()))
        finally:
            connection.close()

    def test_discard_endpoint_removes_stage_without_creating_server(self):
        _, preview = self.upload()
        _, removed = self.request('/api/mcp/bundles/' + preview['bundle_id'] + '/discard', {})
        self.assertTrue(removed['ok'])
        self.assert_http_error(404, '/api/mcp/bundles/install', {'bundle_id': preview['bundle_id'], 'user_config': {}})
        self.assertEqual(self.get('/api/mcp')['servers'], [])


if __name__ == '__main__':
    unittest.main(verbosity=2)
