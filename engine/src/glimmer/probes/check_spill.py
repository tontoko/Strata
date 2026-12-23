"""Audit AMDGPU metadata in a linked, uncompressed HIP executable."""
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import sys


def audit(path, arch):
    data = Path(path).read_bytes()
    rows = []
    for match in re.finditer(b'__CLANG_OFFLOAD_BUNDLE__', data):
        base = match.start()
        count, = struct.unpack_from('<Q', data, base + 24)
        if not 1 <= count <= 128:
            raise ValueError("unexpected bundle header")
        pos = base + 32
        found = False
        for _ in range(count):
            offset, size, length = struct.unpack_from('<QQQ', data, pos)
            pos += 24
            target = data[pos:pos + length].decode()
            pos += length
            if arch not in target:
                continue
            found = True
            obj = data[base + offset:base + offset + size]
            meta = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf', '-n', '-'],
                                           input=obj).decode()
            fields = ('vgpr_spill_count', 'sgpr_spill_count', 'private_segment_fixed_size', 'vgpr_count')
            before = len(rows)
            for kernel in re.split(r'\n  - ', meta):
                name = re.search(r'\.name:\s+(\S+)', kernel)
                if name:
                    rows.append([int(re.search(r'\.' + k + r':\s+(\d+)', kernel)[1])
                                 for k in fields] + [name[1]])
            if len(rows) == before or len(rows) - before != meta.count('.symbol:'):
                raise ValueError("incomplete kernel metadata")
        if not found:
            raise ValueError("missing " + arch)
    if not rows:
        raise ValueError("no kernels found")
    bad = [r for r in rows if r[0] or r[1] or r[2]]
    print(json.dumps(dict(arch=arch, sha256=hashlib.sha256(data).hexdigest(),
                          kernels=len(rows), maxima=dict(zip(fields, map(max, zip(*rows)))),
                          spills=bad)))
    if bad:
        raise SystemExit(1)


if __name__ == '__main__':
    audit(*sys.argv[1:])
