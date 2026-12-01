// Decodes a GBIF density tile (Mapbox Vector Tile, EPSG:4326) into the centres of its squares
// with their record counts. A minimal protobuf reader: only the fields these tiles use.

function reader(buf) {
  const b = new Uint8Array(buf);
  let p = 0;
  const varint = () => {
    let v = 0, mul = 1, byte;
    do { byte = b[p++]; v += (byte & 0x7f) * mul; mul *= 128; } while (byte & 0x80);
    return v;
  };
  return {
    get pos() { return p; },
    set pos(v) { p = v; },
    end: b.length,
    varint,
    bytes() { const n = varint(); const s = p; p += n; return [s, p]; },
    skip(wire) {
      if (wire === 0) varint();
      else if (wire === 1) p += 8;
      else if (wire === 2) { const n = varint(); p += n; }
      else if (wire === 5) p += 4;
      else throw new Error('unsupported wire type ' + wire);
    },
    f64() { const v = new DataView(buf, p, 8).getFloat64(0, true); p += 8; return v; },
    f32() { const v = new DataView(buf, p, 4).getFloat32(0, true); p += 4; return v; },
    str(s, e) { return new TextDecoder().decode(b.subarray(s, e)); },
    sub(s, e) { const q = reader(buf); q.pos = s; q.end = e; return q; },
  };
}

function packed(r, s, e) {
  const q = r.sub(s, e), out = [];
  while (q.pos < e) out.push(q.varint());
  return out;
}

function value(r, s, e) {
  const q = r.sub(s, e);
  let v = null;
  while (q.pos < e) {
    const key = q.varint(), f = key >> 3, w = key & 7;
    if (f === 1) { const [a, z] = q.bytes(); v = q.str(a, z); }
    else if (f === 2) v = q.f32();
    else if (f === 3) v = q.f64();
    else if (f === 4 || f === 5) v = q.varint();
    else if (f === 6) { const n = q.varint(); v = (n >>> 1) ^ -(n & 1); }
    else if (f === 7) v = q.varint() !== 0;
    else q.skip(w);
  }
  return v;
}

/** Squares of tile (x, y) at zoom z: [{lon, lat, total}], lon/lat at the centre of each square. */
export function decodeDensityTile(buf, x, y, z) {
  const r = reader(buf), W = 180 / 2 ** z, out = [];
  while (r.pos < r.end) {
    const key = r.varint(), f = key >> 3, w = key & 7;
    if (f !== 3) { r.skip(w); continue; }
    const [ls, le] = r.bytes();
    const L = r.sub(ls, le);
    const keys = [], values = [], feats = [];
    let extent = 4096;
    while (L.pos < le) {
      const k2 = L.varint(), f2 = k2 >> 3, w2 = k2 & 7;
      if (f2 === 2) feats.push(L.bytes());
      else if (f2 === 3) { const [a, z2] = L.bytes(); keys.push(L.str(a, z2)); }
      else if (f2 === 4) { const [a, z2] = L.bytes(); values.push(value(L, a, z2)); }
      else if (f2 === 5) extent = L.varint();
      else L.skip(w2);
    }
    for (const [fs, fe] of feats) {
      const F = L.sub(fs, fe);
      let tags = [], geom = [];
      while (F.pos < fe) {
        const k3 = F.varint(), f3 = k3 >> 3, w3 = k3 & 7;
        if (f3 === 2) { const [a, z3] = F.bytes(); tags = packed(F, a, z3); }
        else if (f3 === 4) { const [a, z3] = F.bytes(); geom = packed(F, a, z3); }
        else F.skip(w3);
      }
      // The first ring's vertices: MoveTo then LineTo, zigzag-encoded deltas.
      let cx = 0, cy = 0, sx = 0, sy = 0, n = 0, i = 0;
      while (i < geom.length) {
        const cmd = geom[i] & 7, count = geom[i] >> 3;
        i++;
        if (cmd === 7) break;
        for (let c = 0; c < count; c++) {
          cx += (geom[i] >>> 1) ^ -(geom[i] & 1);
          cy += (geom[i + 1] >>> 1) ^ -(geom[i + 1] & 1);
          i += 2;
          sx += cx; sy += cy; n++;
        }
      }
      let total = 1;
      for (let t = 0; t + 1 < tags.length; t += 2) if (keys[tags[t]] === 'total') total = values[tags[t + 1]];
      out.push({ lon: -180 + (x + sx / n / extent) * W, lat: 90 - (y + sy / n / extent) * W, total });
    }
  }
  return out;
}
