// The page's GBIF tile decoder against mapbox_vector_tile (Python) on a saved tile.
// Run: node reference/test_mvt.mjs
import { readFileSync } from 'node:fs';
import { decodeDensityTile } from './mvt.js';

const here = new URL('.', import.meta.url);
const buf = readFileSync(new URL('tile_2_3_1.mvt', here));
const want = JSON.parse(readFileSync(new URL('tile_2_3_1.json', here), 'utf8'));
const got = decodeDensityTile(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength), 3, 1, 2);
if (got.length !== want.length) throw new Error(`count ${got.length} vs ${want.length}`);
let worst = 0;
for (let i = 0; i < want.length; i++) {
  worst = Math.max(worst, Math.abs(got[i].lon - want[i].lon), Math.abs(got[i].lat - want[i].lat));
  if (got[i].total !== want[i].total) throw new Error(`total at ${i}: ${got[i].total} vs ${want[i].total}`);
}
if (worst > 1e-6) throw new Error(`worst coordinate difference ${worst}`);
console.log(`ok: ${got.length} squares, worst difference ${worst.toExponential(1)}`);
