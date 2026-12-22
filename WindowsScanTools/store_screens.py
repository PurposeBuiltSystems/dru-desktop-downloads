"""Capture real Windows library and viewer screens from the public synthetic room fixture."""
from pathlib import Path
import hashlib
import json
import os
import subprocess as sp
import tempfile
import time
import urllib.request

HERE = Path(__file__).resolve().parent


def main():
    if os.getenv('GITHUB_ACTIONS') != 'true':
        raise RuntimeError('Requires an isolated Windows runner')
    out = HERE / 'screens'
    out.mkdir()
    source = HERE / 'store-input'
    report = json.loads((source / 'verification.json').read_text())
    package, = source.glob('*.msix')
    with package.open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == report['package_sha256'] == 'e8bdb75a3958de22fe3c3c95a6e99288081c27003c990cf87a7ee9af8fbe2df3'
    assert report['installer_sha256'] == '6602673ec8d2d7e27e3bce0d674fa4ec72f03ca04f9eab876354e78816be5fef'
    tools = Path(os.environ['ProgramFiles(x86)'])
    sdk = tools / 'Windows Kits/10/bin'
    pack = max(sdk.glob('10.0.*/x64/makeappx.exe'), key=lambda p: tuple(map(int, p.parents[1].name.split('.'))))
    edge = tools / 'Microsoft/Edge/Application/msedge.exe'
    with tempfile.TemporaryDirectory(dir='C:/', prefix='qa-', ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        app = work / 'app'
        sp.run([pack, 'unpack', '/p', package, '/d', app, '/o'], check=True, timeout=500)
        py = app / 'python/python.exe'
        fixture = work / 'Training room.zip'
        sp.run([py, HERE / 'make_test_capture.py', fixture], check=True)
        scans = work / 'Scans'
        args = [py, '-I', '-B', '-X', 'utf8', app / 'resources/worker/windows_entry.py']
        locations = ['--support-root', work / 'Support', '--scan-root', scans]

        def run(*cmd):
            return sp.check_output(args + list(cmd) + locations, timeout=1000)

        trial = json.loads(run('access', '--action', 'trial'))
        assert trial['kind'] == 'trial' and trial['allowed']
        run('import-scan', '--file', fixture)
        run('worker', '--once')
        result, = (scans / 'Results').glob('*/status.json')
        status = json.loads(result.read_text(encoding='utf8'))
        assert status['state'] == 'done'
        job = status['job_id']
        assert (result.parent / 'model-deliverable.zip').stat().st_size > 0
        print('Reconstruction passed', flush=True)
        server = sp.Popen(args + ['worker'] + locations, stdout=sp.DEVNULL, stderr=sp.DEVNULL)
        try:
            origin = 'http://127.0.0.1:8765/'
            for attempt in range(60):
                try:
                    with urllib.request.urlopen(origin, timeout=5) as response:
                        assert response.status == 200
                    break
                except OSError:
                    time.sleep(1)
            else:
                raise RuntimeError('Library did not start')
            for name, path in [('library', '?product=dru'), ('model', job+'/model.html?product=bridgecheck'),
                               ('repair', job+'/repair.html?product=bridgecheck')]:
                image = out / (name + '.png')
                sp.run([edge, '--headless', '--no-first-run', '--no-proxy-server', '--disable-background-networking',
                        '--user-data-dir='+str(work / name), '--window-size=1600,1000', '--hide-scrollbars',
                        '--enable-unsafe-swiftshader', '--virtual-time-budget=6000', '--screenshot='+str(image),
                        origin + path], check=True, timeout=120, stderr=sp.DEVNULL)
                assert image.stat().st_size > 5000
        finally:
            server.terminate()
            server.wait(timeout=30)


if __name__ == '__main__':
    main()
