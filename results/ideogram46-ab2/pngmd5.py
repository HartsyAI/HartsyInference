import hashlib, struct, sys, zlib
for path in sys.argv[1:]:
    data, at, idat, head = open(path, "rb").read(), 8, b"", b""
    while at < len(data):
        size, kind = struct.unpack(">I4s", data[at:at + 8])
        body = data[at + 8:at + 8 + size]
        if kind == b"IHDR": head = body
        if kind == b"IDAT": idat += body
        at += size + 12
    raw = zlib.decompress(idat)
    print(hashlib.md5(head + raw).hexdigest(), "%dx%d" % struct.unpack(">II", head[:8]), path)
