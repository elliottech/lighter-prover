# KZG SRS ceremony

The gnark PLONK wrapper over BLS12-381 needs a KZG structured reference string (SRS): the points
`[tau^i]_1` for `i = 0 .. 2^25 + 2` and `[tau]_2`, for a `tau` that nobody knows.

This tool takes the powers of tau produced by Filecoin's phase 1 ceremony (`challenge_19`) as the starting
point and lets any number of further parties multiply `tau` by a secret of their own. The result is secure
if at least one participant, of the Filecoin ceremony or of this one, discarded their secret. Every step
produces a file, and anyone can check the whole chain with one command.

The file is Filecoin's, and by default the tool downloads it from the copy that Avail serves at
`https://srs.availproject.org/challenge_19`, see [Checking the Filecoin file](#checking-the-filecoin-file).

The contribution, verification and sealing logic is gnark-crypto's (`ecc/bls12-381/kzg`, `MpcSetup`),
used through its public API. This tool adds the conversion of Filecoin's file into the starting file and
the command line around it.

## Build

From the repository root:

```
go build -o ceremony ./gnark-plonky2-verifier/trusted_setup/ceremony
```

All participants and verifiers should build from the same published commit.

## Commands

```
ceremony init       [-n points] [-source url-or-file] <out>
ceremony contribute <in> <out>
ceremony verify     [-n points] [-source url-or-file] [-srs file] <file>...
ceremony seal       <in> <out>
```

- `-n` is the number of G1 points and defaults to `2^25 + 3`.
- `-source` is Filecoin's `challenge_19`, either a URL that supports range requests or a local copy of the
  file. It defaults to `https://srs.availproject.org/challenge_19`, the copy served by Avail.
- Every command prints the SHA-256 of the files it reads and writes. Output files are never overwritten.

## How the starting file is derived

`challenge_19` is the last challenge file of Filecoin's phase 1 ceremony. It holds a 64 byte hash followed
by `2^28 - 1` uncompressed G1 points `[tau^i]_1` and further sections, the first of which starts with the
G2 points `[tau^i]_2`.

`init` reads the first `n` G1 points and `[tau]_2`, and checks that every point is on the curve and in the
prime order subgroup, that the first G1 and G2 points are the generators, and with a pairing check that
the G1 points are consecutive powers of the `tau` in `[tau]_2`. It then writes them in gnark-crypto's
setup format with an empty update proof and an all-zero challenge field.

The starting file is a deterministic function of `challenge_19` and `n`: everyone who runs `init` gets the
same bytes and the same hash. `verify` never trusts the starting file it is given. It rebuilds it from
`-source` and requires the hashes to be equal.

### What the default source establishes

With the default `-source`, `init` and `verify` download only the byte ranges they need (about 3.2 GB of
the 77 GB file) from Avail's copy of the file. This establishes that the points are valid consecutive
powers of a single `tau`. It does not establish that they are the points of Filecoin's ceremony: the tool does not replay
Filecoin's transcript, and a partial download cannot be compared with the hash of the whole file.

To establish that, check the whole file against the hash published by Filecoin's ceremony and pass the
local copy with `-source`, as described in [Checking the Filecoin file](#checking-the-filecoin-file).

## Running the ceremony

The coordinator creates the starting file and publishes it with its hash:

```
ceremony init 0_filecoin.setup
```

Contributors act one after the other. Each one downloads the latest file, optionally verifies the chain
so far, contributes, and publishes the output file and its hash:

```
ceremony verify 0_filecoin.setup 1_alice.setup
ceremony contribute 1_alice.setup 2_bob.setup
```

Each contributor should publish the hash of their output file through a channel of their own, so that
others can see that their contribution is part of the final chain.

After the last contribution is published, the coordinator derives the final SRS from it and publishes it:

```
ceremony seal 3_carol.setup final.srs
```

### No randomness beacon

No randomness beacon is applied at the end of the ceremony. Filecoin's phase 1 ceremony did not use one
either. The reason given in Filecoin's
[phase2-attestations](https://github.com/filecoin-project/phase2-attestations#phase1-randomness-beacon)
repository is that the beacon enables the security proof of
[Bowe, Gabizon and Miers](https://eprint.iacr.org/2017/1050.pdf) under a knowledge of exponent
assumption, that there is no known attack when it is omitted, and that Mary Maller showed
([A Proof of Security for the Sapling Generation of zk-SNARK Parameters in the Generic Group Model](https://github.com/zcash/sapling-security-analysis/blob/master/MaryMallerUpdated.pdf))
that the ceremony can be proven secure in the generic group model without it. The generic group model is
a stronger assumption than knowledge of exponent.

gnark-crypto's final step (`Seal`) takes a challenge value, hashes it together with the last contribution
file into a scalar, and multiplies `tau` by that scalar. `seal` and `verify` always use the 64 ASCII bytes
of the following string as the challenge:

```
KZG SRS ceremony on Filecoin powers of tau: no randomness beacon
```

The constant makes the final step a deterministic, publicly reproducible function of the last
contribution file: anyone can recompute the final SRS from it. It adds no secrecy and no unpredictability.
The scalar is public, and the last contributor can compute it for any candidate contribution before
publishing. The security of the SRS rests on the secrets of the contributors alone.

### How the secret is handled

`contribute` asks gnark-crypto for the update. gnark-crypto samples a scalar from the operating system's
cryptographic random source, multiplies the setup by its powers and computes the update proof. The scalar
is held only in the memory of the `contribute` process. It is never written to a file, printed, logged or
taken from user input, and it is gone when the process exits.

A contributor should run the command on a machine they control and can restart afterwards, and should
not take memory dumps of the process.

## Verifying the ceremony

Anyone can check that the final SRS was derived from Filecoin's output by the published contributions.

1. Build the tool from the published commit (see above).
2. Obtain `challenge_19` and check it, see [Checking the Filecoin file](#checking-the-filecoin-file).
3. Download the published files: the starting file, every contribution file in order, and the final SRS.
4. Run `verify` with the checked copy of `challenge_19`, the final SRS and the files in order:

```
ceremony verify -source challenge_19 -srs final.srs \
    0_filecoin.setup 1_alice.setup 2_bob.setup 3_carol.setup
```

The command exits with status 0 and prints one line per file and the hash of the final SRS:

```
<sha256>  0_filecoin.setup  (starting file, matches challenge_19)
<sha256>  1_alice.setup  (valid contribution)
<sha256>  2_bob.setup  (valid contribution)
<sha256>  3_carol.setup  (valid contribution)
<sha256>  final SRS derived from 3_carol.setup
<sha256>  final.srs  (matches the final SRS)
```

5. Compare every printed hash with the published list, the contribution hashes with what the
   contributors published themselves, and the hash of the final SRS with `CeremonySRSSHA256` in
   `gnark-plonky2-verifier/trusted_setup/ceremony.go`.

Any failure makes the command exit with a non-zero status and an error that names the file.

What `verify` checks:

- The first file is byte for byte the starting file rebuilt from `-source`.
- Every file is the exact serialization of the setup it contains, and all its points are in the prime
  order subgroup.
- Every contribution commits to the SHA-256 of the file before it, carries a valid proof of knowledge of
  the factor by which it changed `tau`, and consists of consecutive powers of its new `tau`. A changed,
  missing, repeated or reordered file is rejected.
- The final SRS is recomputed from the last contribution, and `final.srs` is that SRS.

### Checking the Filecoin file

Filecoin's phase 1 output is the file `challenge_19` (77,309,411,488 bytes). Filecoin's
[phase2-attestations](https://github.com/filecoin-project/phase2-attestations#phase1) repository names
`http://trusted-setup.filecoin.io/phase1/challenge_19` as its location and the
[perpetualpowersoftau](https://github.com/arielgabizon/perpetualpowersoftau) repository as the place of
the phase 1 attestations and verification instructions.

That host no longer answers. Avail serves a copy of the file at `https://srs.availproject.org/challenge_19`,
which is the default `-source`. Avail's [avail-srs](https://github.com/availproject/avail-srs) repository
states that the copy was downloaded from Filecoin's location and gives its SHA-256:

```
7f311127652a83e3499e7d5e6c9a3dd78f6cb4bd27ea9ce8c1af3818a97adc8f
```

This value is published by the operator of the mirror, not by Filecoin's ceremony. It identifies the file
Avail serves and is not evidence that the file is Filecoin's.

`challenge_19` is the `new_challenge` file produced from the last response of that ceremony. Its BLAKE2b
hash is recorded in the attestation of that response,
[0018_GolemFactory_response](https://github.com/arielgabizon/perpetualpowersoftau/blob/master/0018_GolemFactory_response/README.md):

```
5a26015ba27d8164152407da8f9b87e47593f17ae4c260e467bac2ba9dda6f66c15fa352487604d1350ef33a3bfedb0d99e37b619161e27545017366274df76b
```

Take the value from the attestation itself rather than from this file. Download the whole file, compute
its BLAKE2b-512 hash and compare:

```
curl -L -o challenge_19 https://srs.availproject.org/challenge_19
b2sum challenge_19
```

Then use the local copy as `-source` for `verify`. A verifier who wants to check Filecoin's ceremony
itself can replay its transcript with the instructions in the perpetualpowersoftau repository.

## What is published

- The commit of this repository the tool was built from.
- The source and the BLAKE2b hash of `challenge_19`, and the number of points (`-n`).
- The starting file, every contribution file in order, and the final SRS, with their SHA-256 hashes.

File sizes at `n = 2^25 + 3` (points are stored compressed, 48 bytes per G1 point):

| File | Size |
|---|---|
| Starting file and each contribution file | 1,610,613,112 bytes (1.61 GB) |
| Final SRS | 1,610,661,508 bytes (1.61 GB) |

With `k` contributors the full set is `k + 2` files, about `1.61 * (k + 2)` GB.

The starting file can be rebuilt by any verifier with `init` and is published for convenience. All
contribution files are needed: each contribution commits to the hash of the whole file before it, so
`verify` needs every file of the chain to recompute those hashes.

## Using the final SRS

`trusted_setup.LoadSRS` is the loader used by the wrapper. `CeremonySRSSHA256` in
`gnark-plonky2-verifier/trusted_setup/ceremony.go` is set to the SHA-256 of the final SRS of the ceremony
recorded in [Ceremony record](#ceremony-record). The loader reads `ceremony_5f2c24c1.srs` from the SRS directory
passed with `-srs` and refuses it unless its
hash equals the pinned value. With an empty `CeremonySRSSHA256` it would load Filecoin's points directly.

The build scripts do not fetch the file. Copy `ceremony_5f2c24c1.srs` into the SRS directory (`SRS_DIR`) before
running `build.sh`, `build_circuits.sh`, `state_upgrade.sh` or `desertexit/build.sh`.

## Ceremony record

The ceremony was run on 8 December 2026 with one contribution.

- Starting point: Filecoin's `challenge_19`, read from the copy that Avail serves at
  `https://srs.availproject.org/challenge_19` (the default `-source`).
- Size: the default, `2^25 + 3` G1 points.
- Contributions: one.
- Final step: `seal` with the fixed public constant, no randomness beacon.

Commands, in order:

```
ceremony init 0_filecoin_e5523894.setup
ceremony contribute 0_filecoin_e5523894.setup 1_lighter_e174d4a9.setup
ceremony seal 1_lighter_e174d4a9.setup ceremony_5f2c24c1.srs
ceremony verify -srs ceremony_5f2c24c1.srs 0_filecoin_e5523894.setup 1_lighter_e174d4a9.setup
```

Output of `verify`:

```
e55238946be5f96453430210e724567437f7d4b7075fe538e0d5cedcf6f4ee18  0_filecoin_e5523894.setup  (starting file, matches https://srs.availproject.org/challenge_19)
e174d4a92a87c729f40b2908d9832efa3a717de1ba7d90da9f6e3b0ad6a7284a  1_lighter_e174d4a9.setup  (valid contribution)
5f2c24c1326890564153cdda368320f2be371291e3e598608590f4adbc6087a3  final SRS derived from 1_lighter_e174d4a9.setup
5f2c24c1326890564153cdda368320f2be371291e3e598608590f4adbc6087a3  ceremony_5f2c24c1.srs  (matches the final SRS)
```

Each file name carries the first 8 hex characters of the file's SHA-256.

`init` was also run independently on a second machine and gave the same starting file,
`e55238946be5f96453430210e724567437f7d4b7075fe538e0d5cedcf6f4ee18`.

`5f2c24c1326890564153cdda368320f2be371291e3e598608590f4adbc6087a3` is the value of `CeremonySRSSHA256`.

With a single contribution, the SRS is secure if the secret of that contribution was discarded or if at
least one participant of Filecoin's ceremony discarded theirs.
