# range

MaxEnt species distribution models, following elapid 1.0.4.

This is the engine behind [range](https://modlit.io/range/), which runs in the browser as WebAssembly, with nothing to install. The write-up is at [modlit.io/projects/range](https://modlit.io/projects/range/): *By 2100, London's climate could suit the Mediterranean's bluetongue midge*.

Rebuilt from [elapid](https://github.com/earth-chris/elapid).

## How it's checked

Checked against elapid: maps correlate at 0.996 or better on seven species, today and in 2071–2100. The scripts in `reference/` reproduce the comparison; `page_check.py` tests the app's page on the site and needs the site's files, the rest run from this repository.

## Build

You need Rust (via [rustup](https://rustup.rs)) and the WebAssembly target:

```
rustup target add wasm32-unknown-unknown
cargo test --release
cargo build --release --target wasm32-unknown-unknown
```

The engine is then `target/wasm32-unknown-unknown/release/range.wasm`, the file the page loads.

## Data

`data/climate` holds the climate grids the tests use, from CHELSA v2.1 (Karger et al. 2017, CC0). `reference/tile_2_3_1.mvt` is an occurrence density tile from GBIF (GBIF.org).

## Licence

MIT, see [LICENSE](LICENSE). Parts are ported from elapid (MIT); their notices are in [THIRD-PARTY-NOTICES](THIRD-PARTY-NOTICES).
