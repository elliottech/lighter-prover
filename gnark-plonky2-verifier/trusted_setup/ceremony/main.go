// Command ceremony extends Filecoin's phase 1 powers of tau with further contributions and produces the
// KZG SRS used by the gnark PLONK wrapper. See README.md.
package main

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	bls12381 "github.com/consensys/gnark-crypto/ecc/bls12-381"
	kzg_bls12381 "github.com/consensys/gnark-crypto/ecc/bls12-381/kzg"
	"github.com/elliottech/lighter-prover/gnark-plonky2-verifier/trusted_setup"
)

// gnark PLONK needs domain size + 3 G1 points.
const defaultNumG1Points = 1<<25 + 3

// No randomness beacon is applied. gnark-crypto's Seal takes a challenge, so the final step uses the bytes of
// this fixed string.
const sealChallenge = "KZG SRS ceremony on Filecoin powers of tau: no randomness beacon"

const usage = `usage:
  ceremony init       [-n points] [-source url-or-file] <out>
  ceremony contribute <in> <out>
  ceremony verify     [-n points] [-source url-or-file] [-srs file] <file>...
  ceremony seal       <in> <out>
`

func main() {
	if len(os.Args) < 2 {
		fmt.Fprint(os.Stderr, usage)
		os.Exit(2)
	}
	var err error
	switch os.Args[1] {
	case "init":
		err = runInit(os.Args[2:])
	case "contribute":
		err = runContribute(os.Args[2:])
	case "verify":
		err = runVerify(os.Args[2:])
	case "seal":
		err = runSeal(os.Args[2:])
	default:
		fmt.Fprint(os.Stderr, usage)
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}

func newFlagSet(name string) *flag.FlagSet {
	fs := flag.NewFlagSet(name, flag.ExitOnError)
	fs.Usage = func() {
		fmt.Fprint(os.Stderr, usage)
		fs.PrintDefaults()
	}
	return fs
}

func sourceFlags(fs *flag.FlagSet) (*int, *string) {
	n := fs.Int("n", defaultNumG1Points, "number of G1 points")
	source := fs.String("source", trusted_setup.FilecoinChallengeURL, "URL or local path of Filecoin's challenge_19")
	return n, source
}

// Writes the starting setup built from the first n G1 points and [tau]_2 of the challenge file.
func writeStartingSetup(w io.Writer, n int, source string) error {
	read := trusted_setup.FileRangeReader(source)
	if strings.HasPrefix(source, "http://") || strings.HasPrefix(source, "https://") {
		read = trusted_setup.HTTPRangeReader(source)
	}
	srs, err := trusted_setup.FetchFilecoinSRS(read, n)
	if err != nil {
		return err
	}
	return trusted_setup.WriteStartingSetup(w, srs)
}

// Writes to fileName through write and returns the SHA-256 of the file. The data goes to a temporary file in
// the same directory, which is linked to fileName once it is complete, so a failed write leaves nothing behind
// and an existing file is never replaced.
func writeFile(fileName string, write func(io.Writer) error) (hash []byte, err error) {
	if _, err := os.Lstat(fileName); err == nil {
		return nil, fmt.Errorf("%s already exists", fileName)
	}
	f, err := os.CreateTemp(filepath.Dir(fileName), filepath.Base(fileName)+".tmp-*")
	if err != nil {
		return nil, err
	}
	defer os.Remove(f.Name())
	defer f.Close()

	hasher := sha256.New()
	w := bufio.NewWriterSize(io.MultiWriter(f, hasher), 1<<20)
	if err := write(w); err != nil {
		return nil, err
	}
	if err := w.Flush(); err != nil {
		return nil, err
	}
	if err := f.Chmod(0o644); err != nil {
		return nil, err
	}
	if err := f.Sync(); err != nil {
		return nil, err
	}
	// Link fails if fileName exists.
	if err := os.Link(f.Name(), fileName); err != nil {
		return nil, err
	}
	return hasher.Sum(nil), nil
}

// Size of the fixed part of a setup file: the update proof, the number of G1 points, [tau]_2 and the challenge.
const (
	setupProofSize     = bls12381.SizeOfG1AffineCompressed + bls12381.SizeOfG2AffineCompressed
	setupFixedSize     = setupProofSize + 8 + bls12381.SizeOfG2AffineCompressed + sha256.Size
	setupG1ElementSize = bls12381.SizeOfG1AffineCompressed
)

// Checks that the size of a setup file is the size implied by the number of G1 points it declares, before any
// memory is allocated for the points.
func checkSetupSize(f *os.File, fileName string) error {
	info, err := f.Stat()
	if err != nil {
		return err
	}
	var header [setupProofSize + 8]byte
	if _, err := f.ReadAt(header[:], 0); err != nil {
		return fmt.Errorf("%s: not a setup file", fileName)
	}
	n := binary.BigEndian.Uint64(header[setupProofSize:])
	size := uint64(info.Size())
	if n < 2 || size < setupFixedSize || n-1 != (size-setupFixedSize)/setupG1ElementSize ||
		(size-setupFixedSize)%setupG1ElementSize != 0 {
		return fmt.Errorf("%s: declares %d G1 points, which does not match its size of %d bytes", fileName, n, size)
	}
	return nil
}

// Reads a setup file and returns it with the SHA-256 of the file. Rejects files that are not exactly the
// serialization of the setup they decode to, so that the file hash is the hash the next contribution commits to.
func readSetup(fileName string) (*kzg_bls12381.MpcSetup, []byte, error) {
	f, err := os.Open(fileName)
	if err != nil {
		return nil, nil, err
	}
	defer f.Close()
	if err := checkSetupSize(f, fileName); err != nil {
		return nil, nil, err
	}
	fileHasher := sha256.New()
	r := bufio.NewReaderSize(io.TeeReader(f, fileHasher), 1<<20)
	setup := new(kzg_bls12381.MpcSetup)
	if _, err := setup.ReadFrom(r); err != nil {
		return nil, nil, fmt.Errorf("%s: %w", fileName, err)
	}
	if _, err := io.Copy(io.Discard, r); err != nil {
		return nil, nil, fmt.Errorf("%s: %w", fileName, err)
	}
	fileHash := fileHasher.Sum(nil)

	hasher := sha256.New()
	if _, err := setup.WriteTo(hasher); err != nil {
		return nil, nil, err
	}
	if !bytes.Equal(hasher.Sum(nil), fileHash) {
		return nil, nil, fmt.Errorf("%s: not a canonical setup file", fileName)
	}
	return setup, fileHash, nil
}

func runInit(args []string) error {
	fs := newFlagSet("init")
	n, source := sourceFlags(fs)
	fs.Parse(args)
	if fs.NArg() != 1 {
		return errors.New("init takes one output file")
	}
	hash, err := writeFile(fs.Arg(0), func(w io.Writer) error { return writeStartingSetup(w, *n, *source) })
	if err != nil {
		return err
	}
	fmt.Printf("%x  %s\n", hash, fs.Arg(0))
	return nil
}

func runContribute(args []string) error {
	fs := newFlagSet("contribute")
	fs.Parse(args)
	if fs.NArg() != 2 {
		return errors.New("contribute takes an input file and an output file")
	}
	setup, inHash, err := readSetup(fs.Arg(0))
	if err != nil {
		return err
	}
	// The secret is sampled from the operating system's random source inside Contribute and exists only in the
	// memory of this process.
	setup.Contribute()
	outHash, err := writeFile(fs.Arg(1), func(w io.Writer) error {
		_, err := setup.WriteTo(w)
		return err
	})
	if err != nil {
		return err
	}
	fmt.Printf("%x  %s\n%x  %s\n", inHash, fs.Arg(0), outHash, fs.Arg(1))
	return nil
}

func runVerify(args []string) error {
	fs := newFlagSet("verify")
	n, source := sourceFlags(fs)
	srsFile := fs.String("srs", "", "final SRS file to compare with the SRS derived from the last file")
	fs.Parse(args)
	if fs.NArg() == 0 {
		return errors.New("verify takes the starting file followed by every contribution, in order")
	}

	// The starting file is not trusted: it is rebuilt from the challenge file and compared.
	hasher := sha256.New()
	if err := writeStartingSetup(hasher, *n, *source); err != nil {
		return fmt.Errorf("rebuilding the starting file: %w", err)
	}
	prev, hash, err := readSetup(fs.Arg(0))
	if err != nil {
		return err
	}
	if !bytes.Equal(hash, hasher.Sum(nil)) {
		return fmt.Errorf("%s is not the starting file derived from %s", fs.Arg(0), *source)
	}
	fmt.Printf("%x  %s  (starting file, matches %s)\n", hash, fs.Arg(0), *source)

	for _, fileName := range fs.Args()[1:] {
		next, hash, err := readSetup(fileName)
		if err != nil {
			return err
		}
		if err := prev.Verify(next); err != nil {
			return fmt.Errorf("%s: %w", fileName, err)
		}
		fmt.Printf("%x  %s  (valid contribution)\n", hash, fileName)
		prev = next
	}

	srs := prev.Seal([]byte(sealChallenge))
	hasher.Reset()
	if _, err := srs.WriteTo(hasher); err != nil {
		return err
	}
	srsHash := hasher.Sum(nil)
	fmt.Printf("%x  final SRS derived from %s\n", srsHash, fs.Arg(fs.NArg()-1))

	if *srsFile != "" {
		f, err := os.Open(*srsFile)
		if err != nil {
			return err
		}
		defer f.Close()
		hasher.Reset()
		if _, err := io.Copy(hasher, f); err != nil {
			return err
		}
		if !bytes.Equal(hasher.Sum(nil), srsHash) {
			return fmt.Errorf("%s is not the final SRS", *srsFile)
		}
		fmt.Printf("%x  %s  (matches the final SRS)\n", srsHash, *srsFile)
	}
	return nil
}

func runSeal(args []string) error {
	fs := newFlagSet("seal")
	fs.Parse(args)
	if fs.NArg() != 2 {
		return errors.New("seal takes an input file and an output file")
	}
	setup, _, err := readSetup(fs.Arg(0))
	if err != nil {
		return err
	}
	srs := setup.Seal([]byte(sealChallenge))
	hash, err := writeFile(fs.Arg(1), func(w io.Writer) error {
		_, err := srs.WriteTo(w)
		return err
	})
	if err != nil {
		return err
	}
	fmt.Printf("%x  %s\n", hash, fs.Arg(1))
	return nil
}
