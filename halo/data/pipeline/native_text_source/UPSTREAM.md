# Upstream sources

This directory includes the unmodified onig_sys 69.9.3 source archive published on crates.io. Hugging Face Tokenizers 0.23.3 uses this Oniguruma binding for its regular-expression split. Halo builds the bundled Oniguruma 6.9.10 C sources and links its own ID-only adapter in an operation-local directory. The crate's SHA-256 is `1e68317604e77e53b85896388e1a803c1d21b74c899ec9e5e1112db90735edd7`. [Source archive](https://static.crates.io/crates/onig_sys/onig_sys-69.9.3.crate)

The two original notices are distributed alongside the crate. [onig_sys license](ONIG_SYS_LICENSE.md) · [Oniguruma copying terms](ONIGURUMA_COPYING)

The build compiles the one-time pattern parser regparse.c at -O0. The matching engine, other C files and the C++ adapter use -O2.
