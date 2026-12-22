"""Windows browser handoff tests. Never submit credentials or send a fixture to a provider."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
import base64
import hashlib
import http.client
import json
import os
import subprocess
import sys
import tempfile
import unittest
import urllib.parse as url
import urllib.request

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'MacScanWorker')]
import windows_access as access

CONFIG = HERE.parent / 'MacScanWorker' / 'desktop-access.json'
CALLBACK = 'http://127.0.0.1:8766/auth/callback'


class ProviderReturn(unittest.TestCase):
    def check_provider(self, provider, domain):
        auth = json.loads(CONFIG.read_text())['auth_url']
        def return_code():
            target = CALLBACK + '?code=synthetic-code'
            if sys.platform == 'win32':
                edge = Path(os.environ['ProgramFiles(x86)']) / 'Microsoft/Edge/Application/msedge.exe'
                with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
                    result = subprocess.run([str(edge), '--headless', '--disable-background-networking',
                                             '--no-first-run', '--no-proxy-server', '--disable-gpu',
                                             '--user-data-dir=' + profile, '--dump-dom', target],
                                            timeout=45, capture_output=True, check=True)
                    self.assertIn(b'Return to PurposeBuilt Scan Tools', result.stdout)
            else:
                with urllib.request.urlopen(target, timeout=10) as response:
                    self.assertIn(b'Return to PurposeBuilt Scan Tools', response.read())

        with ThreadPoolExecutor(max_workers=1) as pool:
            def browser(address):
                nonlocal query, future
                parsed = url.urlsplit(address)
                self.assertEqual(address.split('?')[0], auth + '/authorize')
                query = url.parse_qs(parsed.query)
                self.assertEqual(query['provider'], [provider])
                self.assertEqual(query['redirect_to'], [CALLBACK])
                self.assertEqual(query['code_challenge_method'], ['s256'])
                if os.environ.get('CHECK_PROVIDER_START') == '1':
                    # Check the public first hop only. Do not log the Location or OAuth state.
                    conn = http.client.HTTPSConnection(parsed.hostname, timeout=20)
                    try:
                        conn.request('GET', parsed.path + '?' + parsed.query)
                        response = conn.getresponse()
                        self.assertIn(response.status, (302, 303, 307))
                        dest = url.urlsplit(response.getheader('Location'))
                        self.assertEqual((dest.scheme, dest.hostname), ('https', domain))
                        callback = url.parse_qs(dest.query)['redirect_uri'][0]
                        self.assertEqual(callback, auth + '/callback')
                    finally:
                        conn.close()
                future = pool.submit(return_code)
                return True

            query = future = None
            with patch.object(access.webbrowser, 'open', side_effect=browser), patch.object(
                    access, 'post', return_value={'access_token': 'synthetic-token'}) as exchange:
                self.assertEqual(access.sign_in(provider, CONFIG), 'synthetic-token')
                future.result(timeout=60)
                self.assertEqual(exchange.call_count, 1)
                endpoint, data, _ = exchange.call_args.args
                self.assertEqual(endpoint, auth + '/token?grant_type=pkce')
                self.assertEqual(data['auth_code'], 'synthetic-code')
                challenge = hashlib.sha256(data['code_verifier'].encode()).digest()
                self.assertEqual(query['code_challenge'],
                                 [base64.urlsafe_b64encode(challenge).decode().rstrip('=')])

    def test_google(self):
        self.check_provider('google', 'accounts.google.com')

    def test_apple(self):
        self.check_provider('apple', 'appleid.apple.com')


if __name__ == '__main__':
    unittest.main()
