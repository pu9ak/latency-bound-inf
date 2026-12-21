"""Explain the actual PNG coding changes; run after GPU timing collection."""
import collections
import hashlib
import io
import json
import struct
import zlib
from pathlib import Path

from PIL import Image
from harness import config
from harness.tiles import load_tiles


def inspect(png):
    if png[:8] != b'\x89PNG\r\n\x1a\n':
        raise ValueError('not a PNG')
    offset, idat, header = 8, [], None
    while offset < len(png):
        length = struct.unpack('>I', png[offset:offset+4])[0]
        kind = png[offset+4:offset+8]
        data = png[offset+8:offset+8+length]
        if kind == b'IHDR':
            header = struct.unpack('>IIBBBBB', data)
        if kind == b'IDAT':
            idat.append(data)
        offset += 12+length
    width, height, depth, color, compression, filter_method, interlace = header
    result = dict(bytes=len(png), width=width, height=height, bit_depth=depth,
                  color_type=color, compression_method=compression,
                  filter_method=filter_method, interlace=interlace,
                  idat_bytes=sum(map(len, idat)), sha256=hashlib.sha256(png).hexdigest())
    data = zlib.decompress(b''.join(idat))
    if depth != 8 or color not in (2, 6) or interlace != 0:
        result['filter_histogram_unavailable'] = 'unsupported sample layout in this diagnostic'
        return result
    row = width*(3 if color == 2 else 4)+1
    assert len(data) == row*height
    histogram = collections.Counter(data[i*row] for i in range(height))
    result.update(scanline_filter_rows=dict(sorted(histogram.items())), inflated_bytes=len(data),
                  scanline_stream_sha256=hashlib.sha256(data).hexdigest())
    return result


def main():
    root = Path(__file__).parent
    tiles, source = load_tiles(config.load(Path('/home/pulak/Desktop/latency-bound-inf-phase4/configs/stack_a.toml')).tiles)
    rows = []
    for tile in tiles:
        image = Image.open(io.BytesIO(tile.png)).convert('RGB')
        target = io.BytesIO(); image.save(target, format='PNG', compress_level=0)
        a, b = inspect(tile.png), inspect(target.getvalue())
        rows.append(dict(tile_id=tile.tile_id, original=a, uncompressed=b,
                         same_scanline_stream=a.get('scanline_stream_sha256') == b.get('scanline_stream_sha256')))
    (root/'png-structure.json').write_text(json.dumps(dict(source=source, tiles=rows,
        interpretation='Pixel equality is verified separately using the native decoder. Scanline equality distinguishes DEFLATE changes from row-filter changes. Do not attribute the whole timing difference to DEFLATE when the filter stream changes.'), indent=2)+'\n')


if __name__ == '__main__':
    main()
