# Makes a macOS installer package (.pkg) on Windows, without Apple's pkgbuild/productbuild, in the structure
# of the official AviSynth+ macOS installers (qyot27's 3.7.5 / 3.7.6 .pkg, made with productbuild):
#
#   <name>.pkg (xar)                  a product archive
#     Distribution                    installer script: title, pages, macOS version and CPU checks
#     Resources/welcome.html, conclusion.html, LICENSE.txt
#     AviSynth+.pkg/                  the component package
#       PackageInfo                   identifier org.AviSynth+.<ver>, sizes, the postinstall script
#       Bom                           Bill of Materials: every path with mode, owner, size, checksum
#       Payload                       gzip'd odc cpio: ./Library/AviSynth+/<ver>/{include,lib}
#       Scripts                       gzip'd odc cpio: ./postinstall (copies include and lib to /usr/local)
#
#   python -I make_macos_pkg.py --tarxz <..._macOS_..-filesonly.tar.xz> --version 3.7.7 --min-macos 10.15
#          --arch arm64,x86_64 --out <name>.pkg [--source <repo root>]
#
# The files come from the "filesonly" .tar.xz of make_macos_package.py (its usr/local tree). Unsigned, like
# the official installers. Formats:
#   xar   header 'xar!' (28 bytes), zlib'd XML table of contents, heap; SHA-1 checksums; the TOC checksum
#         first in the heap. Distribution, PackageInfo, Bom and the Resources are zlib'd in the heap
#         ("application/x-gzip" in xar means zlib), Payload and Scripts stored (they are gzip'd already).
#   cpio  odc ("070707"), owner 0:0 for the payload.
#   Bom   "BOMStore": block table, variables BomInfo, Paths, HLIndex, VIndex, Size64. The path records were
#         checked against the Boms of the official 3.7.5 (universal) and 3.7.6 (arm64) installers: same
#         records for the same payload (helpers test: --check-bom). HLIndex is written empty, as bomutils'
#         mkbom does (Apple's mkbom fills it with one empty hard link tree per path).
import argparse
import gzip
import hashlib
import io
import os
import struct
import sys
import tarfile
import time
import zlib
from xml.sax.saxutils import escape

# ---- POSIX cksum (the Bom's checksum) ------------------------------------------------------------------
_T = []
for _i in range(256):
    _c = _i << 24
    for _ in range(8):
        _c = ((_c << 1) ^ 0x04C11DB7) if _c & 0x80000000 else (_c << 1)
    _T.append(_c & 0xFFFFFFFF)


def cksum(b):
    c = 0
    for x in b:
        c = ((c << 8) ^ _T[(c >> 24) ^ x]) & 0xFFFFFFFF
    n = len(b)
    while n:
        c = ((c << 8) ^ _T[(c >> 24) ^ (n & 0xFF)]) & 0xFFFFFFFF
        n >>= 8
    return (~c) & 0xFFFFFFFF


# ---- payload entries -------------------------------------------------------------------------------------
# entry: dict(path='./Library/...', mode=st_mode (with type bits), uid, gid, mtime, data=bytes, link=str|None)
S_IFDIR, S_IFREG, S_IFLNK = 0o040000, 0o100000, 0o120000


def kind(e):
    return e['mode'] & 0o170000


def macho_slices(b):
    """[(cputype, cpusubtype, size, cksum)] of a Mach-O file, or None"""
    if len(b) < 32:
        return None
    if struct.unpack('>I', b[:4])[0] == 0xCAFEBABE:
        n = struct.unpack('>I', b[4:8])[0]
        out = []
        for i in range(n):
            ct, st, off, sz, _ = struct.unpack('>IIIII', b[8 + 20 * i:28 + 20 * i])
            out.append((ct, st & 0x00FFFFFF, sz, cksum(b[off:off + sz])))
        return out
    if struct.unpack('<I', b[:4])[0] == 0xFEEDFACF:
        ct, st = struct.unpack('<II', b[4:12])
        return [(ct, st & 0x00FFFFFF, len(b), cksum(b))]
    return None


# ---- Bom -------------------------------------------------------------------------------------------------
def bom_path_info2(e, children):
    """the per-path record (BOMPathInfo2), as Apple's mkbom writes it"""
    k = kind(e)
    slices = macho_slices(e['data']) if k == S_IFREG else None
    typ = {S_IFREG: 1, S_IFDIR: 2, S_IFLNK: 3}[k]
    arch = 0x000F | ((len(slices) << 12) if slices else 0)
    if k == S_IFDIR:
        size, ck = 32 * (children + 2), 0          # APFS reports 32 bytes per entry (with . and ..)
    elif k == S_IFLNK:
        t = e['link'].encode()
        size, ck = len(t), cksum(t)
    else:
        size, ck = len(e['data']), cksum(e['data'])
    head = struct.pack('>BBHHIIIIBI', typ, 1, arch, e['mode'] & 0xFFFF, e['uid'], e['gid'], e['mtime'], size, 1, ck)
    if k == S_IFDIR:
        return head + b'\0' * 4
    if k == S_IFLNK:
        t = e['link'].encode() + b'\0'
        return head + struct.pack('>I', len(t)) + t + b'\0' * 8
    if slices:
        return (head + b'\x01\0\0\0' + bytes([len(slices)]) +
                b''.join(struct.pack('>IIII', *s) for s in slices) + b'\0' * 8)
    return head + b'\0' * 8


def make_bom(entries):
    """entries: the payload entries, paths './...' ('.' included)"""
    blocks = [b'']  # block 0 is the null block

    def add(b):
        blocks.append(b)
        return len(blocks) - 1

    # ids in payload order; parent by path
    ids = {}
    for i, e in enumerate(entries, 1):
        ids[e['path']] = i
    nchild = {}
    for e in entries:
        if e['path'] != '.':
            parent = e['path'].rsplit('/', 1)[0]
            nchild[parent] = nchild.get(parent, 0) + 1
    recs = []
    for e in entries:
        p = e['path']
        parent, name = ('', '.') if p == '.' else p.rsplit('/', 1)
        info2 = add(bom_path_info2(e, nchild.get(p, 0)))
        info1 = add(struct.pack('>II', ids[p], info2))
        f = add(struct.pack('>I', ids.get(parent, 0)) + name.encode() + b'\0')
        recs.append((ids.get(parent, 0), name.encode(), info1, f))
    recs.sort(key=lambda r: (r[0], r[1]))
    if len(recs) > (4096 - 12) // 8:
        sys.exit('Bom: more paths than one tree leaf holds (%d)' % len(recs))

    def leaf(pairs, size):
        b = struct.pack('>HHII', 1, len(pairs), 0, 0) + b''.join(struct.pack('>II', a, c) for a, c in pairs)
        return b + b'\0' * (size - len(b))

    def tree(child, count, blocksize):
        return add(b'tree' + struct.pack('>IIIIB', 1, child, blocksize, count, 0))

    paths_tree = tree(add(leaf([(r[2], r[3]) for r in recs], 4096)), len(recs), 4096)
    hl_tree = tree(add(leaf([], 4096)), 0, 4096)
    vtree = tree(add(leaf([], 128)), 0, 128)
    vindex = add(struct.pack('>IIIB', 1, vtree, 0, 0))
    size64 = tree(add(leaf([], 4096)), 0, 4096)
    # BomInfo: the number of paths (+1, as Apple's), and the total size per architecture
    # (0: everything but Mach-O code, i.e. plain files and symlink targets; else per CPU type: its slices)
    totals = {0: 0}
    for e in entries:
        k = kind(e)
        if k == S_IFLNK:
            totals[0] += len(e['link'].encode())
        elif k == S_IFREG:
            sl = macho_slices(e['data'])
            if sl:
                for ct, _, sz, _ in sl:
                    totals[ct] = totals.get(ct, 0) + sz
            else:
                totals[0] += len(e['data'])
    info = struct.pack('>III', 1, len(entries) + 1, len(totals)) + b''.join(
        struct.pack('>IIII', ct, 0, totals[ct], 0) for ct in sorted(totals))
    bominfo = add(info)
    var_list = [('BomInfo', bominfo), ('Paths', paths_tree), ('HLIndex', hl_tree), ('VIndex', vindex),
                ('Size64', size64)]
    vars_b = struct.pack('>I', len(var_list)) + b''.join(
        struct.pack('>IB', i, len(n)) + n.encode() for n, i in var_list)
    # layout: header (512 bytes, as Apple's) | blocks | vars | index (block table + free list)
    out = bytearray(512)
    ptrs = [(0, 0)]
    for b in blocks[1:]:
        ptrs.append((len(out), len(b)))
        out += b
    vars_off = len(out)
    out += vars_b
    index = struct.pack('>I', len(ptrs)) + b''.join(struct.pack('>II', a, l) for a, l in ptrs)
    index += struct.pack('>I', 2) + b'\0' * 16  # free list: two empty entries (as bomutils)
    index_off = len(out)
    out += index
    out[:32] = struct.pack('>8sIIIIII', b'BOMStore', 1, len(blocks) - 1, index_off, len(index), vars_off, len(vars_b))
    return bytes(out)


# ---- Bom reader (for --check-bom) ------------------------------------------------------------------------
def read_bom(b):
    """{path: info2 record bytes}, BomInfo bytes"""
    _, _, _, ioff, _, voff, _ = struct.unpack('>8sIIIIII', b[:32])
    n = struct.unpack('>I', b[ioff:ioff + 4])[0]
    ptr = [struct.unpack('>II', b[ioff + 4 + 8 * i:ioff + 12 + 8 * i]) for i in range(n)]
    blk = lambda i: b[ptr[i][0]:ptr[i][0] + ptr[i][1]]
    vc = struct.unpack('>I', b[voff:voff + 4])[0]
    p, var = voff + 4, {}
    for _ in range(vc):
        i, ln = struct.unpack('>IB', b[p:p + 5])
        var[b[p + 5:p + 5 + ln].decode()] = i
        p += 5 + ln
    t = blk(var['Paths'])
    child = struct.unpack('>I', t[8:12])[0]
    names, recs = {}, []
    while child:
        lf = blk(child)
        isleaf, cnt, fwd = struct.unpack('>HHI', lf[:8])
        if not isleaf:
            sys.exit('Bom reader: branch nodes not handled')
        for k in range(cnt):
            i0, i1 = struct.unpack('>II', lf[12 + 8 * k:20 + 8 * k])
            pid, i2 = struct.unpack('>II', blk(i0)[:8])
            f = blk(i1)
            parent = struct.unpack('>I', f[:4])[0]
            names[pid] = (parent, f[4:].split(b'\0')[0].decode())
            recs.append((pid, blk(i2)))
        child = fwd

    def full(pid):
        parent, name = names[pid]
        return name if parent == 0 else full(parent) + '/' + name
    return {full(pid): r for pid, r in recs}, blk(var['BomInfo'])


# ---- cpio (odc) ------------------------------------------------------------------------------------------
def cpio_odc(entries):
    out = io.BytesIO()
    ino = 1
    for e in entries:
        name = e['path'].encode() + b'\0'
        body = e['link'].encode() if kind(e) == S_IFLNK else e.get('data', b'')
        out.write(b'070707' + ('%06o%06o%06o%06o%06o%06o%06o%011o%06o%011o' % (
            0, ino, e['mode'], e['uid'], e['gid'], 1, 0, e['mtime'], len(name), len(body))).encode())
        out.write(name + body)
        ino += 1
    tr = b'TRAILER!!!\0'
    out.write(b'070707' + ('%06o%06o%06o%06o%06o%06o%06o%011o%06o%011o' % (0, 0, 0, 0, 0, 1, 0, 0, len(tr), 0)).encode() + tr)
    return out.getvalue()


def read_cpio(data):
    p, out = 0, []
    while True:
        h = data[p:p + 76]
        if h[:6] != b'070707':
            sys.exit('bad cpio header')
        mode, uid, gid = int(h[18:24], 8), int(h[24:30], 8), int(h[30:36], 8)
        mtime, ns, fs = int(h[48:59], 8), int(h[59:65], 8), int(h[65:76], 8)
        name = data[p + 76:p + 76 + ns - 1].decode()
        body = data[p + 76 + ns:p + 76 + ns + fs]
        p += 76 + ns + fs
        if name == 'TRAILER!!!':
            return out
        e = dict(path=name, mode=mode, uid=uid, gid=gid, mtime=mtime, data=b'', link=None)
        if (mode & 0o170000) == S_IFLNK:
            e['link'] = body.decode()
        else:
            e['data'] = body
        out.append(e)


def check_bom(payload_gz, bom_file):
    """generate a Bom for an official payload and compare it with the official Bom, path by path"""
    entries = read_cpio(gzip.decompress(open(payload_gz, 'rb').read()))
    ref, ref_info = read_bom(open(bom_file, 'rb').read())
    mine, my_info = read_bom(make_bom(entries))
    same = diff = 0
    for p in sorted(set(ref) | set(mine)):
        a, b = ref.get(p), mine.get(p)
        if a == b:
            same += 1
            continue
        diff += 1
        if a is None or b is None:
            print('  only in %s: %s' % ('official' if b is None else 'generated', p))
            continue
        # name the differing fields of the 27-byte head, then the tail
        f = ['type', 'u0', 'arch', 'arch', 'mode', 'mode'] + ['uid'] * 4 + ['gid'] * 4 + ['mtime'] * 4 + ['size'] * 4 + ['u1'] + ['cksum'] * 4
        fields = sorted(set(f[i] if i < len(f) else 'tail' for i in range(max(len(a), len(b)))
                            if i >= min(len(a), len(b)) or a[i] != b[i]))
        print('  differs: %s (%s)' % (p, ', '.join(fields)))
    print('paths: %d identical, %d different; BomInfo %s' % (same, diff, 'identical' if ref_info == my_info else
                                                              'differs: official %s, generated %s' % (ref_info.hex(), my_info.hex())))
    return diff == 0 and ref_info == my_info


# ---- xar -------------------------------------------------------------------------------------------------
def make_xar(tree):
    """tree: [(name, bytes, compress) | (name, [subtree])]; returns the xar archive"""
    heap = bytearray(20)  # the TOC checksum (SHA-1) comes first in the heap
    ids = [0]

    def files(items, indent):
        x = ''
        for it in items:
            ids[0] += 1
            pad = ' ' * indent
            if isinstance(it[1], list):
                x += ('%s<file id="%d">\n%s <type>directory</type>\n%s <name>%s</name>\n%s <mode>0755</mode>\n'
                      '%s <uid>0</uid>\n%s <gid>0</gid>\n%s <user>root</user>\n%s <group>wheel</group>\n') % (
                    pad, ids[0], pad, pad, escape(it[0]), pad, pad, pad, pad, pad)
                x += files(it[1], indent + 1) + pad + '</file>\n'
                continue
            name, data, compress = it
            arch = zlib.compress(data, 9) if compress else data
            off = len(heap)
            heap.extend(arch)
            enc = 'application/x-gzip' if compress else 'application/octet-stream'
            x += ('%s<file id="%d">\n%s <data>\n%s  <length>%d</length>\n%s  <offset>%d</offset>\n%s  <size>%d</size>\n'
                  '%s  <encoding style="%s"/>\n%s  <extracted-checksum style="sha1">%s</extracted-checksum>\n'
                  '%s  <archived-checksum style="sha1">%s</archived-checksum>\n%s </data>\n%s <type>file</type>\n'
                  '%s <name>%s</name>\n%s <mode>0644</mode>\n%s <uid>0</uid>\n%s <gid>0</gid>\n%s <user>root</user>\n'
                  '%s <group>wheel</group>\n%s</file>\n') % (
                pad, ids[0], pad, pad, len(arch), pad, off, pad, len(data), pad, enc,
                pad, hashlib.sha1(data).hexdigest(), pad, hashlib.sha1(arch).hexdigest(), pad, pad,
                pad, escape(name), pad, pad, pad, pad, pad, pad)
        return x
    body = files(tree, 2)
    toc = ('<?xml version="1.0" encoding="UTF-8"?>\n<xar>\n <toc>\n  <creation-time>%s</creation-time>\n'
           '  <checksum style="sha1">\n   <offset>0</offset>\n   <size>20</size>\n  </checksum>\n%s </toc>\n</xar>\n') % (
        time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime()), body)
    toc_z = zlib.compress(toc.encode(), 9)
    heap[0:20] = hashlib.sha1(toc_z).digest()
    return struct.pack('>4sHHQQI', b'xar!', 28, 1, len(toc_z), len(toc.encode()), 1) + toc_z + bytes(heap)


def read_xar(b):
    """{path: bytes} of a xar archive (for checking)"""
    import xml.etree.ElementTree as ET
    _, hs, _, tc, _, _ = struct.unpack('>4sHHQQI', b[:28])
    toc_z = b[hs:hs + tc]
    heap = hs + tc
    if b[heap:heap + 20] != hashlib.sha1(toc_z).digest():
        sys.exit('xar: TOC checksum mismatch')
    out = {}

    def walk(el, path):
        for f in el.findall('file'):
            p = path + f.find('name').text
            if f.find('type').text == 'directory':
                walk(f, p + '/')
                continue
            d = f.find('data')
            off, ln = int(d.find('offset').text), int(d.find('length').text)
            raw = b[heap + off:heap + off + ln]
            if hashlib.sha1(raw).hexdigest() != d.find('archived-checksum').text:
                sys.exit('xar: checksum mismatch: ' + p)
            if 'gzip' in d.find('encoding').get('style'):
                raw = zlib.decompress(raw)
            out[p] = raw
    walk(ET.fromstring(zlib.decompress(toc_z)).find('toc'), '')
    return out


# ---- the installer ---------------------------------------------------------------------------------------
WELCOME = """<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"></head>
<body style="font-family: Helvetica; font-size: 12px;">
<p>This will install <span style="color: #2a89b2;">AviSynth+ {ver}</span> on your computer. You will be guided through the steps necessary to install this software.</p>
<p style="color: #767e7c;">The libraries ({archs}) go to /usr/local/lib, the plugins to /usr/local/lib/avisynth, the headers to /usr/local/include/avisynth.</p>
<p style="color: #767e7c;">Click "Continue" to continue the setup.</p>
</body>
</html>
"""
CONCLUSION = """<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"></head>
<body>
<div style="font-family: Helvetica; padding-left: 10px;" align="left">
<h3>AviSynth+</h3>
<p style="color: #020202; font-size: 11px;">Thank you for installing AviSynth+.</p>
</div>
</body>
</html>
"""
# as the official installers: the payload goes to /Library/AviSynth+/<ver>, postinstall copies it to /usr/local
# (the core looks for its plugins in /usr/local/lib/avisynth). No chmod -R 755: the modes are set in the payload.
POSTINSTALL = """#!/bin/bash
PRODUCT_HOME="/Library/AviSynth+/{ver}"
echo "Post installation process started"
cd "${{PRODUCT_HOME}}" || exit 1
mkdir -p /usr/local
cp -R {dirs} /usr/local
echo "Post installation process finished"
"""


def distribution(ver, ident, kbytes, min_macos, archs, banner):
    bg = ('    <background file="banner.png" mime-type="image/png" alignment="bottomleft" scaling="none"/>\n'
          '    <background-darkAqua file="banner.png" mime-type="image/png" alignment="bottomleft" scaling="none"/>\n'
          if banner else '')
    return """<?xml version="1.0" encoding="utf-8"?>
<installer-script minSpecVersion="1">
    <title>AviSynth+</title>
{bg}    <welcome file="welcome.html" mime-type="text/html"/>
    <conclusion file="conclusion.html" mime-type="text/html"/>
    <license file="LICENSE.txt"/>
    <options customize="always" hostArchitectures="{archs}" allow-external-scripts="no"/>
    <domains enable_localSystem="true"/>
    <installation-check script="installCheck();"/>
    <script>
function installCheck() {{
    if(!(system.compareVersions(system.version.ProductVersion, '{min}') &gt;= 0)) {{
        my.result.title = 'Unable to install';
        my.result.message = 'AviSynth+ requires macOS {min} or later.';
        my.result.type = 'Fatal';
        return false;
    }}
    if(system.files.fileExistsAtPath('/Library/AviSynth+/{ver}/')) {{
        my.result.title = 'Previous Installation Detected';
        my.result.message = 'A previous installation of AviSynth+ exists at /Library/AviSynth+/{ver}/. This installer will remove the previous installation prior to installing. Please back up any data before proceeding.';
        my.result.type = 'Warning';
        return false;
    }}
    return true;
}}
    </script>
    <choices-outline>
        <line choice="AviSynth+"/>
    </choices-outline>
    <choice id="AviSynth+" title="AviSynth+">
        <pkg-ref id="AviSynth+.pkg"/>
    </choice>
    <pkg-ref id="AviSynth+.pkg" auth="Root" packageIdentifier="{ident}" version="{ver}" installKBytes="{kb}" updateKBytes="0">#AviSynth+.pkg</pkg-ref>
    <pkg-ref id="AviSynth+.pkg">
        <bundle-version/>
    </pkg-ref>
</installer-script>
""".format(bg=bg, archs=archs, min=min_macos, ver=ver, ident=ident, kb=kbytes)


def package_info(ver, ident, nfiles, kbytes):
    return """<?xml version="1.0" encoding="utf-8"?>
<pkg-info overwrite-permissions="true" relocatable="false" identifier="{ident}" postinstall-action="none" version="{ver}" format-version="2" auth="root">
    <payload numberOfFiles="{n}" installKBytes="{kb}"/>
    <bundle-version/>
    <upgrade-bundle/>
    <update-bundle/>
    <atomic-update-bundle/>
    <strict-identifier/>
    <relocate/>
    <scripts>
        <postinstall file="./postinstall" timeout="600"/>
    </scripts>
</pkg-info>
""".format(ident=ident, ver=ver, n=nfiles, kb=kbytes)


def payload_from_tarxz(path, ver):
    """the usr/local tree of the filesonly .tar.xz -> payload entries under ./Library/AviSynth+/<ver>"""
    entries, licenses = {}, {}
    now = int(time.time())
    with tarfile.open(path, 'r:xz') as t:
        for m in t.getmembers():
            parts = m.name.split('/', 1)
            if len(parts) < 2:
                continue
            rel = parts[1]
            if '/' not in rel and m.isfile():
                licenses[rel] = t.extractfile(m).read()   # gpl.txt etc. at the top
                continue
            if not rel.startswith('usr/local/') or rel == 'usr/local/':
                continue
            p = './Library/AviSynth+/%s/%s' % (ver, rel[len('usr/local/'):].rstrip('/'))
            if m.isdir():
                e = dict(mode=S_IFDIR | 0o755, data=b'', link=None)
            elif m.issym():
                e = dict(mode=S_IFLNK | 0o755, data=b'', link=m.linkname)
            elif m.isfile():
                e = dict(mode=S_IFREG | (m.mode & 0o777), data=t.extractfile(m).read(), link=None)
            else:
                continue
            e.update(path=p, uid=0, gid=0, mtime=m.mtime or now)
            entries[p] = e
    # every parent folder, from '.' on
    for p in list(entries):
        q = p
        while '/' in q:
            q = q.rsplit('/', 1)[0]
            if q not in entries:
                entries[q] = dict(path=q, mode=S_IFDIR | 0o755, uid=0, gid=0, mtime=now, data=b'', link=None)
    # order: a folder, then its contents (depth first, by name), as in the official payloads
    kids = {}
    for p in entries:
        if p != '.':
            kids.setdefault(p.rsplit('/', 1)[0], []).append(p)
    order = []

    def walk(p):
        order.append(entries[p])
        for c in sorted(kids.get(p, [])):
            walk(c)
    walk('.')
    return order, licenses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tarxz', required=True, help='the filesonly .tar.xz of make_macos_package.py')
    ap.add_argument('--version', required=True, help='e.g. 3.7.7 (folder /Library/AviSynth+/<version>)')
    ap.add_argument('--min-macos', required=True, help='e.g. 10.15: the installer refuses older macOS')
    ap.add_argument('--arch', required=True, help='host architectures: arm64, x86_64 or arm64,x86_64')
    ap.add_argument('--banner', help='PNG shown bottom-left in the installer (e.g. distrib/Icons/Rastered/AvsPlusIcon128.png)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    ver, ident = a.version, 'org.AviSynth+.' + a.version
    entries, licenses = payload_from_tarxz(a.tarxz, ver)
    top = sorted(set(e['path'].split('/')[4] for e in entries if e['path'].count('/') >= 4))
    nfiles = len(entries)
    kbytes = (sum(len(e['data']) for e in entries) + 1023) // 1024
    payload = gzip.compress(cpio_odc(entries), 9, mtime=0)
    script = POSTINSTALL.format(ver=ver, dirs=' '.join(top)).encode()
    now = int(time.time())
    scripts = gzip.compress(cpio_odc([
        dict(path='.', mode=S_IFDIR | 0o755, uid=0, gid=0, mtime=now, data=b'', link=None),
        dict(path='./postinstall', mode=S_IFREG | 0o755, uid=0, gid=0, mtime=now, data=script, link=None)]), 9, mtime=0)
    archs = len(a.arch.split(','))
    resources = [('welcome.html', WELCOME.format(ver=ver, archs=a.arch.replace(',', ' + ')).encode(), True),
                 ('conclusion.html', CONCLUSION.encode(), True),
                 ('LICENSE.txt', licenses.get('gpl.txt', b''), True)]
    if a.banner:
        resources.append(('banner.png', open(a.banner, 'rb').read(), True))
    xar = make_xar([
        ('Distribution', distribution(ver, ident, kbytes, a.min_macos, a.arch, a.banner).encode(), True),
        ('Resources', resources),
        ('AviSynth+.pkg', [('Bom', make_bom(entries), True),
                           ('Payload', payload, False),
                           ('Scripts', scripts, False),
                           ('PackageInfo', package_info(ver, ident, nfiles, kbytes).encode(), True)]),
    ])
    with open(a.out, 'wb') as f:
        f.write(xar)
    # read it back: checksums, Bom against the payload
    back = read_xar(xar)
    bom_paths, _ = read_bom(back['AviSynth+.pkg/Bom'])
    pay = read_cpio(gzip.decompress(back['AviSynth+.pkg/Payload']))
    if sorted(bom_paths) != sorted(e['path'] for e in pay):
        sys.exit('check failed: the Bom and the payload list different paths')
    print('%s: %d paths, %d KB, %s, macOS %s+ (%d architecture%s)' % (
        a.out, nfiles, kbytes, ident, a.min_macos, archs, 's' if archs > 1 else ''))


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == '--check-bom':
        sys.exit(0 if check_bom(sys.argv[2], sys.argv[3]) else 1)
    main()
