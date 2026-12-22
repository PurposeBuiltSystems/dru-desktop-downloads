"""Make an unsigned MSIX from the verified 1.0.1 payload on a clean Windows runner."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from xml.etree import ElementTree as ET
from xml.sax.saxutils import quoteattr

HERE = Path(__file__).resolve().parent
EXE = 'PurposeBuilt-Scan-Tools-Windows-x64.exe'
URL = 'https://github.com/PurposeBuiltSystems/dru-desktop-downloads/releases/download/desktop-v1/' + EXE
EXPECTED = '6602673ec8d2d7e27e3bce0d674fa4ec72f03ca04f9eab876354e78816be5fef'
APP = 'PurposeBuiltScanTools.exe'
VERSION = '1.0.1.0'


def manifest(name='', publisher='', display=''):
    if not any((name, publisher, display)):
        name, publisher, display = 'PurposeBuilt.ScanTools.Validation', 'CN=ScanToolsValidation', 'PurposeBuilt Systems, LLC'
    if not re.fullmatch(r'[A-Za-z0-9.-]{3,50}', name) or not publisher.startswith('CN=') or not display.strip():
        raise ValueError('Supply all three Partner Center identity fields or leave them all blank for validation.')
    return f"""<?xml version="1.0" encoding="utf-8"?>
<Package xmlns="http://schemas.microsoft.com/appx/manifest/foundation/windows10"
 xmlns:uap="http://schemas.microsoft.com/appx/manifest/uap/windows10"
 xmlns:rescap="http://schemas.microsoft.com/appx/manifest/foundation/windows10/restrictedcapabilities"
 IgnorableNamespaces="uap rescap">
 <Identity Name={quoteattr(name)} Publisher={quoteattr(publisher)} Version="{VERSION}" ProcessorArchitecture="x64"/>
 <Properties>
  <DisplayName>PurposeBuilt Scan Tools</DisplayName>
  <PublisherDisplayName>{display.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')}</PublisherDisplayName>
  <Logo>Assets\\StoreLogo.png</Logo>
 </Properties>
 <Dependencies><TargetDeviceFamily Name="Windows.Desktop" MinVersion="10.0.19041.0" MaxVersionTested="10.0.26100.0"/></Dependencies>
 <Resources><Resource Language="en-US"/></Resources>
 <Applications>
  <Application Id="ScanTools" Executable="{APP}" EntryPoint="Windows.FullTrustApplication">
   <uap:VisualElements DisplayName="PurposeBuilt Scan Tools" Description="Process photo scans locally for Digital ROW Utilities and BridgeCheck AR."
    Square150x150Logo="Assets\\Square150x150Logo.png" Square44x44Logo="Assets\\Square44x44Logo.png" BackgroundColor="transparent"/>
  </Application>
 </Applications>
 <Capabilities><rescap:Capability Name="runFullTrust"/></Capabilities>
</Package>"""


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    if sys.platform != 'win32' or os.getenv('GITHUB_ACTIONS') != 'true':
        raise RuntimeError('Run on a clean Windows Actions runner only.')
    identity = [os.getenv(k, '').strip() for k in ('PACKAGE_NAME', 'PUBLISHER', 'PUBLISHER_DISPLAY')]
    xml = manifest(*identity)
    sdk = Path(os.environ['ProgramFiles(x86)']) / 'Windows Kits/10/bin'
    pack = max(sdk.glob('10.0.*/x64/makeappx.exe'), key=lambda p: tuple(map(int, p.parents[1].name.split('.'))))
    output = HERE / 'store-output'
    output.mkdir()
    package = output / ('ScanTools-Store.msix' if identity[0] else 'ScanTools-Validation.msix')
    def run(*args):
        subprocess.run(list(args), check=True, timeout=900)
    with tempfile.TemporaryDirectory(dir='C:/', prefix='pb-') as tmp:
        base = Path(tmp)
        installer, stage, unpacked = base / EXE, base / 'src', base / 'unpacked'
        run('curl.exe', '-fsSL', '--retry', '3', '--proto-redir', '=https', '-o', installer, URL)
        if sha(installer) != EXPECTED:
            raise ValueError('Installer checksum mismatch')
        run(installer, '/VERYSILENT', '/NORESTART', '/SUPPRESSMSGBOXES', '/SP-', '/DIR=' + str(stage))
        for f in stage.glob('unins*'):
            if re.fullmatch(r'unins\d{3}\.(exe|dat|msg)', f.name, re.I):
                f.unlink()
        if any(stage.glob('unins*')) or not (stage / APP).is_file():
            raise ValueError('Unexpected payload')
        (stage / 'AppxManifest.xml').write_text(xml, encoding='utf-8')
        assets = stage / 'Assets'
        assets.mkdir()
        run(stage / 'python/python.exe', '-I', '-B', '-c',
            'from PIL import Image; import sys; im=Image.open(sys.argv[1]).convert("RGBA"); '
            '[im.resize((n,n), Image.Resampling.LANCZOS).save(sys.argv[2]+"/"+name+".png") '
            'for n,name in [(50,"StoreLogo"),(44,"Square44x44Logo"),(150,"Square150x150Logo")]]',
            stage / 'resources/worker/Branding/dru-logo.png', assets)
        run(pack, 'pack', '/d', stage, '/p', package, '/o')
        run(pack, 'unpack', '/p', package, '/d', unpacked, '/o')
        ident = ET.parse(unpacked / 'AppxManifest.xml').find('{*}Identity')
        if ident.attrib != ET.fromstring(xml).find('{*}Identity').attrib:
            raise ValueError('Identity mismatch')
        count = 0
        for f in stage.rglob('*'):
            if f.is_file() and f.name != 'AppxManifest.xml':
                if sha(f) != sha(unpacked / f.relative_to(stage)):
                    raise ValueError('Payload mismatch ' + f.name)
                count += 1
        run(unpacked / APP, '--self-test')
        for test in ['test_windows_access.py', 'test_provider_return.py']:
            run(unpacked / 'python/python.exe', '-I', '-B', '-X', 'utf8', HERE / test, '-v')
        report = dict(validation_only=not bool(identity[0]), signed=False, version=VERSION,
                      payload_files=count, installer_sha256=EXPECTED, package_sha256=sha(package),
                      package_bytes=package.stat().st_size, unpacked_self_test='passed')
        (output / 'verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(report))


if __name__ == '__main__':
    main()
