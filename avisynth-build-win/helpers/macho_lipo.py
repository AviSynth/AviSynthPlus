# Joins thin Mach-O files (e.g. an arm64 and an x86_64 dylib) into one universal (fat) file,
# like Apple's "lipo -create", for the Windows-hosted macOS cross build (llvm-mingw has no llvm-lipo).
#
#   python -I macho_lipo.py -output <universal file> <thin file> <thin file> ...
#   python -I macho_lipo.py -info <file>
#
# A fat file is a big-endian header (magic 0xCAFEBABE, one entry per architecture: CPU type and subtype,
# offset, size, alignment) followed by the thin files, each unchanged at an aligned offset. The slices are
# not modified, so their code signatures (lld signs arm64 output ad hoc) stay valid. Alignment and order as
# Apple's lipo: 2^14 (16 KB pages) for arm64, 2^12 for x86_64; slices sorted by CPU type (x86_64 first).
import struct
import sys

FAT_MAGIC = 0xCAFEBABE
MH_MAGIC_64 = 0xFEEDFACF
CPU_NAMES = {0x01000007: "x86_64", 0x0100000C: "arm64"}
ALIGN_LOG2 = {0x01000007: 12, 0x0100000C: 14}


def thin_header(path, data):
    if len(data) < 32:
        sys.exit("%s: too short for a Mach-O file" % path)
    magic, cputype, cpusubtype = struct.unpack_from("<III", data, 0)
    if magic != MH_MAGIC_64:
        if struct.unpack_from(">I", data, 0)[0] == FAT_MAGIC:
            sys.exit("%s: already a universal file" % path)
        sys.exit("%s: not a 64-bit little-endian Mach-O file" % path)
    return cputype, cpusubtype


def create(output, inputs):
    slices = []
    for path in inputs:
        with open(path, "rb") as f:
            data = f.read()
        cputype, cpusubtype = thin_header(path, data)
        if any(s[0] == cputype for s in slices):
            sys.exit("%s: a second %s slice" % (path, CPU_NAMES.get(cputype, hex(cputype))))
        slices.append((cputype, cpusubtype, data))
    slices.sort(key=lambda s: s[0])
    header = struct.pack(">II", FAT_MAGIC, len(slices))
    offset = len(header) + 20 * len(slices)
    entries, body = [], []
    for cputype, cpusubtype, data in slices:
        align = ALIGN_LOG2.get(cputype, 14)
        aligned = (offset + (1 << align) - 1) & ~((1 << align) - 1)
        body.append(b"\0" * (aligned - offset))
        entries.append(struct.pack(">IIIII", cputype, cpusubtype, aligned, len(data), align))
        body.append(data)
        offset = aligned + len(data)
    with open(output, "wb") as f:
        f.write(header + b"".join(entries) + b"".join(body))
    print("%s: %s" % (output, ", ".join(CPU_NAMES.get(s[0], hex(s[0])) for s in slices)))


def info(path):
    with open(path, "rb") as f:
        data = f.read()
    if struct.unpack_from(">I", data, 0)[0] == FAT_MAGIC:
        n = struct.unpack_from(">I", data, 4)[0]
        archs = [struct.unpack_from(">IIIII", data, 8 + 20 * i) for i in range(n)]
        print("universal: " + ", ".join("%s (offset %d, size %d)" % (CPU_NAMES.get(a[0], hex(a[0])), a[2], a[3])
                                        for a in archs))
    else:
        print("thin: " + CPU_NAMES.get(thin_header(path, data)[0], "?"))


def main():
    a = sys.argv[1:]
    if len(a) == 2 and a[0] == "-info":
        info(a[1])
    elif len(a) >= 3 and a[0] == "-output":
        create(a[1], a[2:])
    else:
        sys.exit(__doc__ if __doc__ else "usage: macho_lipo.py -output <out> <in>... | -info <file>")


if __name__ == "__main__":
    main()
