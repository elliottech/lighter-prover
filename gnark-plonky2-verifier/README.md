# Gnark Plonky2 Verifier

This is an implementation of a [Plonky2](https://github.com/mir-protocol/plonky2) verifier in Gnark (supports Groth16 and PLONK).

The verifier circuit is defined over the BLS12-381 scalar field. The plonky2 proof it verifies must use Poseidon over the
BLS12-381 scalar field (width 4, rate 3, 8 full / 56 partial rounds, x^5) as its outer hash, see `poseidon/bls12381.go`.
`trusted_setup` builds the gnark KZG SRS from Filecoin's phase 1 powers of tau (`challenge_19`).

Besides the verifier, there are some Gnark implementation of circuits in this repo that may be useful for other projects:

- [Goldilocks](goldilocks/base.go)
- [Poseidon](poseidon/goldilocks.go)
- [FRI](fri/fri.go)

## Requirements

- [Go (1.19+)](https://go.dev/doc/install)

## Benchmark

To run the benchmark,
```
go run benchmark.go
```

## Profiling

First run the benchmark with profiling turned on
```
go run benchmark.go -profile
```

Then use the following command to generate a visualization of the pprof
```
go tool pprof --png gnark.pprof > verifier.png
```
