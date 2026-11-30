# Extracts MacOSX<ver>.sdk from Apple's "Command Line Tools for Xcode" .dmg on Windows,
# for the macOS cross build (toolchains/clang-macos-arm64.cmake).
#
#   python -I extract_macos_sdk.py <Command_Line_Tools_X.Y.dmg> <output folder> [--sdk NMOS|LMOS] [--7z <7z.exe>]
#
# The .dmg is downloaded by you with your own Apple ID (developer.apple.com/download/all);
# the SDK is not redistributable.
#
# Steps: 7-Zip opens the .dmg (HFS+) and takes "Command Line Tools.pkg" (xar), then the
# Payload of the SDK sub-package. That payload is "pbzx" (Apple's chunked xz), which 7-Zip
# cannot read: decoded here into a plain odc cpio stream, which is then extracted here too,
# because 7-Zip writes symlinks as small text files. Symlinks become hard links to the files of
# their targets (no extra space on NTFS), or copies where linking fails.
# Names Windows cannot store (man pages with ':') are skipped; the build needs none of them.
#
# The package has two SDKs: CLTools_macOSNMOS_SDK.pkg (the newest macOS, default) and
# CLTools_macOSLMOS_SDK.pkg (the previous one).
import argparse
import lzma
import os
import shutil
import stat
import struct
import subprocess
import sys
import tempfile

XZ_MAGIC = b"\xfd7zXZ\x00"
SDKS_PREFIX = "Library/Developer/CommandLineTools/SDKs/"
BAD_CHARS = set('<>:"|?*\\')


def run7z(sevenzip, *args):
    r = subprocess.run([sevenzip, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if r.returncode not in (0, 1):  # 1: warnings (e.g. data after the end of the HFS image)
        sys.exit("7-Zip failed (%d): %s" % (r.returncode, " ".join(args)))
    return r.stdout.decode("utf-8", "replace")


def pbzx_to_cpio(src, dst):
    with open(src, "rb") as f, open(dst, "wb") as out:
        if f.read(4) != b"pbzx":
            sys.exit("the payload is not pbzx")
        flags = struct.unpack(">Q", f.read(8))[0]
        while flags & (1 << 24):  # bit 24: more chunks follow
            head = f.read(16)
            if len(head) < 16:
                break
            flags, length = struct.unpack(">QQ", head)
            data = f.read(length)
            if len(data) != length:
                sys.exit("truncated pbzx chunk")
            out.write(lzma.decompress(data) if data.startswith(XZ_MAGIC) else data)


def link_or_copy(src, dst):
    # a hard link takes no space (same volume, NTFS); a copy where linking is not possible
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)
    return dst


def extract_cpio(src, dst, keep):
    links, files, skipped = [], 0, 0
    with open(src, "rb") as f:
        while True:
            head = f.read(76)
            if len(head) < 76 or head[:6] != b"070707":
                sys.exit("bad cpio header at %d" % f.tell())
            mode = int(head[18:24], 8)
            namesize = int(head[59:65], 8)
            filesize = int(head[65:76], 8)
            name = f.read(namesize)[:-1].decode("utf-8", "surrogateescape")
            data_pos = f.tell()
            if name == "TRAILER!!!":
                break
            rel = name[2:] if name.startswith("./") else name
            if not rel.startswith(keep) or rel == keep:
                f.seek(data_pos + filesize)
                continue
            rel = rel[len(keep):]
            if BAD_CHARS & set(rel):
                skipped += 1
                f.seek(data_pos + filesize)
                continue
            out = os.path.join(dst, *rel.split("/"))
            kind = stat.S_IFMT(mode)
            if kind == stat.S_IFDIR:
                os.makedirs(out, exist_ok=True)
            elif kind == stat.S_IFLNK:
                links.append((out, f.read(filesize).decode("utf-8", "surrogateescape")))
            elif kind == stat.S_IFREG:
                os.makedirs(os.path.dirname(out), exist_ok=True)
                with open(out, "wb") as o:
                    left = filesize
                    while left:
                        chunk = f.read(min(left, 1 << 20))
                        o.write(chunk)
                        left -= len(chunk)
                files += 1
            f.seek(data_pos + filesize)
    # a link to a link can be resolved once its target exists: repeat while there is progress
    pending = links
    while pending:
        rest = []
        for out, target in pending:
            tpath = os.path.normpath(os.path.join(os.path.dirname(out), *target.split("/")))
            if os.path.isdir(tpath):
                shutil.copytree(tpath, out, copy_function=link_or_copy, dirs_exist_ok=True)
            elif os.path.isfile(tpath):
                os.makedirs(os.path.dirname(out), exist_ok=True)
                link_or_copy(tpath, out)
            else:
                rest.append((out, target))
        if len(rest) == len(pending):
            break
        pending = rest
    print("files %d, symlinks resolved %d, unresolved %d, skipped (names Windows cannot store) %d"
          % (files, len(links) - len(pending), len(pending), skipped))
    for out, target in pending[:5]:
        print("  unresolved:", out, "->", target)


def main():
    ap = argparse.ArgumentParser(description="Extract MacOSX.sdk from the Command Line Tools .dmg")
    ap.add_argument("dmg")
    ap.add_argument("outdir", help="the SDK folder (MacOSX<ver>.sdk) is created in it")
    ap.add_argument("--sdk", default="NMOS", choices=("NMOS", "LMOS"),
                    help="NMOS: newest macOS SDK (default), LMOS: the previous one")
    ap.add_argument("--7z", dest="sevenzip", default=r"C:\Program Files\7-Zip\7z.exe")
    a = ap.parse_args()
    if not os.path.isfile(a.sevenzip):
        sys.exit("7-Zip not found: %s (use --7z)" % a.sevenzip)

    with tempfile.TemporaryDirectory(prefix="macsdk_") as tmp:
        print("dmg -> Command Line Tools.pkg")
        run7z(a.sevenzip, "e", "-y", "-o" + tmp, a.dmg, "*/Command Line Tools.pkg")
        pkg = os.path.join(tmp, "Command Line Tools.pkg")
        if not os.path.isfile(pkg):
            sys.exit("no 'Command Line Tools.pkg' in the dmg")
        sub = "CLTools_macOS%s_SDK.pkg" % a.sdk
        print(sub + " -> Payload")
        run7z(a.sevenzip, "e", "-y", "-o" + tmp, pkg, sub + "/Payload")
        payload = os.path.join(tmp, "Payload")
        if not os.path.isfile(payload):
            sys.exit("no %s/Payload in the package" % sub)
        os.remove(pkg)
        print("pbzx -> cpio")
        cpio = os.path.join(tmp, "sdk.cpio")
        pbzx_to_cpio(payload, cpio)
        os.remove(payload)
        # the payload holds MacOSX<ver>.sdk and a MacOSX<major>.sdk symlink to it
        sdkname = None
        with open(cpio, "rb") as f:
            while sdkname is None:
                head = f.read(76)
                if len(head) < 76 or head[:6] != b"070707":
                    break
                namesize, filesize = int(head[59:65], 8), int(head[65:76], 8)
                name = f.read(namesize)[:-1].decode("utf-8", "replace")
                if name == "TRAILER!!!":
                    break
                rel = name[2:] if name.startswith("./") else name
                part = rel[len(SDKS_PREFIX):].split("/")[0] if rel.startswith(SDKS_PREFIX) else ""
                if part.endswith(".sdk") and stat.S_IFMT(int(head[18:24], 8)) == stat.S_IFDIR:
                    sdkname = part
                f.seek(filesize, 1)
        if not sdkname:
            sys.exit("no MacOSX*.sdk folder in the payload")
        dst = os.path.join(a.outdir, sdkname)
        if os.path.exists(dst):
            sys.exit("already exists: " + dst)
        print("cpio -> " + dst)
        extract_cpio(cpio, dst, SDKS_PREFIX + sdkname + "/")
    print("done: " + dst)


if __name__ == "__main__":
    main()
