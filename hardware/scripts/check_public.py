#!/usr/bin/env python3
"""Check the protected RTL package before sharing or running it."""
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
APPROVED_IMAGES = (
    'hardware/u200/prebuilt/FIACCEL.xclbin',
    'hardware/u200/hw_emu/FIACCEL.xclbin',
)


def check():
    for name in APPROVED_IMAGES:
        image = ROOT/name
        image_manifest = json.loads(image.with_name('manifest.json').read_text())
        if (not image.is_file() or
                image_manifest['bytes'] != image.stat().st_size or
                image_manifest['file'] != image.name):
            raise ValueError('Prebuilt image manifest mismatch: '+name)
        for support in image_manifest.get('support_files', ()):
            if support not in ('emconfig.json', 'xrt.ini') or not image.with_name(support).is_file():
                raise ValueError('Emulation support file missing or unexpected: '+support)
    manifest = json.loads((ROOT/'rtl_vp/manifest.json').read_text())
    listed = [line.strip() for line in (ROOT/'rtl_vp/files.f').read_text().splitlines() if line.strip()]
    actual = {str(p.relative_to(ROOT)) for p in (ROOT/'rtl_vp').rglob('*.vp')}
    if (len(actual) != 1 or listed != ['rtl_vp/FIACCEL.vp'] or set(listed) != actual
            or manifest.get('encrypted_file_count') != 1 or manifest.get('module_count') != 31):
        raise ValueError('Expected single protected rtl_vp/FIACCEL.vp (31 modules) in list and manifest')
    forbidden = {'.v', '.vhd', '.vhdl', '.lic', '.dcp', '.edf', '.edn', '.bit', '.xo', '.xclbin', '.rpt', '.log', '.jou', '.pb'}
    for folder in ('rtl_vp', 'hardware'):
        for path in (ROOT/folder).rglob('*'):
            if path.is_file() and path.suffix.lower() in forbidden and str(path.relative_to(ROOT)) not in APPROVED_IMAGES:
                raise ValueError('Private/generated artifact in public package: '+str(path.relative_to(ROOT)))
    for name in listed:
        path = ROOT/name
        text = path.read_text()
        if 'data_block' not in text or re.search(r'^\s*module\s', text, re.M):
            raise ValueError('Expected fully protected implementation: '+name)
        for control in ('xilinx_configuration_visible', 'xilinx_enable_modification',
                        'xilinx_enable_probing', 'xilinx_enable_netlist_export',
                        'xilinx_enable_bitstream', 'xilinx_schematic_visibility'):
            if f'{control} = "false"' not in text:
                raise ValueError('Missing access restriction: '+name+' / '+control)
        if 'xilinx_activity==simulation' not in text or 'activity==simulation' not in text:
            raise ValueError('Missing simulation-only decryption restriction: '+name)
    tracked = subprocess.run(['git', '-C', str(ROOT), 'ls-files', '-z'],
                             capture_output=True, check=True).stdout.decode().split('\0')
    for name in filter(None, tracked):
        if not (ROOT/name).is_file():
            continue
        if name not in APPROVED_IMAGES and (name.startswith('rtl/') or Path(name).suffix.lower() in forbidden):
            raise ValueError('Tracked private/generated artifact: '+name)
    print('PASS: 1 encrypted file (31 modules, obfuscated); strict simulation-only rights; approved U200/hw_emu images; no other private hardware artifacts')


if __name__ == '__main__':
    try:
        check()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        raise SystemExit('FAIL: '+str(error))
