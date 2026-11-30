# Makes the macOS "filesonly" package (.tar.xz) from the Windows-hosted cross builds, in the layout of the
# official macOS packages (usr/local/...), for build_release.bat.
#
#   python -I make_macos_package.py --source <repo root> --out <file.tar.xz> --top <folder name in the archive>
#          [--arm64 <build dir>] [--x86_64 <build dir>]
#
# With both build folders the libraries are universal (macho_lipo.py: the slices unchanged, x86_64 first),
# with one of them thin. Contents, as the core's and plugins' install rules (cmake --install is not used:
# it would want install_name_tool, which llvm-mingw does not have):
#   usr/local/lib/libavisynth.<ver>.dylib, libavisynth.<soversion>.dylib -> it, libavisynth.dylib -> that
#   usr/local/lib/avisynth/lib<plugin>.dylib                 (the system plugin folder compiled into the core)
#   usr/local/lib/pkgconfig/avisynth.pc
#   usr/local/include/avisynth/...                           (avs_core/include + the generated avs/version.h;
#                                                             avs/arch.h: per architecture for a universal build)
#   usr/local/share/doc/avisynth/examples/c_loader/...       (the C API loader sample)
#   gpl.txt, lgpl_for_used_libs.txt, OFL.TXT
# The archive is written with Python's tarfile: real symlinks, mode 755 for the libraries, owner root.
import argparse
import glob
import io
import os
import sys
import tarfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import macho_lipo  # noqa: E402

ARCH_H_UNIVERSAL = """#ifndef _AVS_ARCH_H_
#define _AVS_ARCH_H_

// universal (arm64 + x86_64) package: the architecture of the code that includes it
#if defined(__aarch64__) || defined(__arm64__)
#define       AVS_ARCH          arm64
#else
#define       AVS_ARCH          x86_64
#endif

#endif  //  _AVS_ARCH_H_
"""


def core_dylib(bld):
    found = [p for p in glob.glob(os.path.join(bld, "avs_core", "libavisynth.*.dylib"))
             if not os.path.islink(p) and os.path.getsize(p) > 1000]
    # the real file is libavisynth.<major>.<minor>.<bugfix>.dylib; the others are links (or small copies)
    found = [p for p in found if os.path.basename(p).count(".") == 4]
    if len(found) != 1:
        sys.exit("%s: expected one libavisynth.X.Y.Z.dylib, found %s" % (bld, found))
    return found[0]


def plugin_dylibs(bld):
    return {os.path.basename(p): p for p in glob.glob(os.path.join(bld, "plugins", "*", "lib*.dylib"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--top", required=True)
    ap.add_argument("--arm64")
    ap.add_argument("--x86_64")
    a = ap.parse_args()
    blds = [b for b in (a.arm64, a.x86_64) if b]
    if not blds:
        sys.exit("give --arm64 and/or --x86_64")
    universal = len(blds) == 2
    tmp = a.out + ".tmp"
    os.makedirs(tmp, exist_ok=True)

    def joined(paths, name):
        # one library from every build: universal, or the thin one as it is
        if len(paths) == 1:
            return paths[0]
        out = os.path.join(tmp, name)
        macho_lipo.create(out, paths)
        return out

    cores = [core_dylib(b) for b in blds]
    core_name = os.path.basename(cores[0])  # libavisynth.3.7.6.dylib
    if any(os.path.basename(c) != core_name for c in cores):
        sys.exit("the builds have different versions: %s" % cores)
    plugins = [plugin_dylibs(b) for b in blds]
    names = sorted(set().union(*plugins))
    for n in names:
        if universal and not all(n in p for p in plugins):
            sys.exit("%s is not in both builds" % n)
    # the soversion link name from the core's own install name (LC_ID_DYLIB @rpath/libavisynth.<so>.dylib)
    so_link = None
    for b in blds:
        for p in glob.glob(os.path.join(b, "avs_core", "libavisynth.*.dylib")):
            base = os.path.basename(p)
            if base.count(".") == 2:
                so_link = base
    if not so_link:
        sys.exit("libavisynth.<soversion>.dylib not found in %s" % blds[0])

    root = a.top + "/usr/local/"
    entries = []  # (arcname, source path or bytes, mode, link target)
    entries.append((root + "lib/" + core_name, joined(cores, core_name), 0o755, None))
    entries.append((root + "lib/" + so_link, None, 0o755, core_name))
    entries.append((root + "lib/libavisynth.dylib", None, 0o755, so_link))
    for n in names:
        entries.append((root + "lib/avisynth/" + n, joined([p[n] for p in plugins], n), 0o755, None))
    entries.append((root + "lib/pkgconfig/avisynth.pc", os.path.join(blds[0], "avs_core", "avisynth.pc"), 0o644, None))
    inc = os.path.join(a.source, "avs_core", "include")
    for dirpath, _, files in os.walk(inc):
        for f in sorted(files):
            rel = os.path.relpath(os.path.join(dirpath, f), inc).replace("\\", "/")
            entries.append((root + "include/avisynth/" + rel, os.path.join(dirpath, f), 0o644, None))
    entries.append((root + "include/avisynth/avs/version.h", os.path.join(blds[0], "avs_core", "version.h"), 0o644, None))
    arch_h = ARCH_H_UNIVERSAL.encode() if universal else os.path.join(blds[0], "avs_core", "arch.h")
    entries.append((root + "include/avisynth/avs/arch.h", arch_h, 0o644, None))
    loader = os.path.join(a.source, "distrib", "FilterSDK", "c_loader")
    for dirpath, _, files in os.walk(loader):
        for f in sorted(files):
            rel = os.path.relpath(os.path.join(dirpath, f), loader).replace("\\", "/")
            entries.append((root + "share/doc/avisynth/examples/c_loader/" + rel, os.path.join(dirpath, f), 0o644, None))
    for f in ("gpl.txt", "lgpl_for_used_libs.txt", "OFL.TXT"):
        entries.append((a.top + "/" + f, os.path.join(a.source, "distrib", f), 0o644, None))

    now = int(time.time())

    def info(name, mode, kind=tarfile.REGTYPE):
        ti = tarfile.TarInfo(name)
        ti.mtime = now
        ti.mode, ti.type, ti.uid, ti.gid, ti.uname, ti.gname = mode, kind, 0, 0, "root", "wheel"
        return ti

    with tarfile.open(a.out, "w:xz", format=tarfile.PAX_FORMAT) as t:
        dirs = set()
        for name, src, mode, link in entries:
            parts = name.split("/")[:-1]
            for i in range(1, len(parts) + 1):
                d = "/".join(parts[:i])
                if d not in dirs:
                    dirs.add(d)
                    t.addfile(info(d, 0o755, tarfile.DIRTYPE))
            if link:
                ti = info(name, 0o755, tarfile.SYMTYPE)
                ti.linkname = link
                t.addfile(ti)
                continue
            data = src if isinstance(src, bytes) else open(src, "rb").read()
            ti = info(name, mode)
            ti.size = len(data)
            t.addfile(ti, io.BytesIO(data))
    for f in glob.glob(os.path.join(tmp, "*")):
        os.remove(f)
    os.rmdir(tmp)
    print("%s: %s, %d plugins (%s)" % (a.out, "universal" if universal else "thin", len(names), ", ".join(names)))


if __name__ == "__main__":
    main()
