package trusted_setup

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"

	bls12381 "github.com/consensys/gnark-crypto/ecc/bls12-381"
	kzg_bls12381 "github.com/consensys/gnark-crypto/ecc/bls12-381/kzg"
	"github.com/consensys/gnark-crypto/ecc/bls12-381/mpcsetup"
)

// Hex encoded SHA-256 of the sealed SRS file produced by the ceremony tool in ./ceremony.
// With an empty value LoadSRS uses Filecoin's powers of tau as they are.
const CeremonySRSSHA256 = "5f2c24c1326890564153cdda368320f2be371291e3e598608590f4adbc6087a3"

// Name of the sealed SRS file inside the SRS directory.
const CeremonySRSFileName = "ceremony_5f2c24c1.srs"

// Loads the SRS with numG1Points G1 points. With a pinned ceremony hash the sealed SRS file in dir is used and
// rejected unless its hash matches. Without one the Filecoin points are used, see LoadFilecoinSRS.
func LoadSRS(numG1Points int, dir string) (*kzg_bls12381.SRS, error) {
	if CeremonySRSSHA256 == "" {
		return LoadFilecoinSRS(numG1Points, dir)
	}
	return LoadSealedSRS(filepath.Join(dir, CeremonySRSFileName), CeremonySRSSHA256, numG1Points)
}

// Reads a sealed SRS file, checks that its SHA-256 equals sha256Hex and returns its first numG1Points G1 points.
func LoadSealedSRS(fileName string, sha256Hex string, numG1Points int) (*kzg_bls12381.SRS, error) {
	want, err := hex.DecodeString(sha256Hex)
	if err != nil || len(want) != sha256.Size {
		return nil, fmt.Errorf("expected srs hash %q is not a hex encoded sha256", sha256Hex)
	}
	f, err := os.Open(fileName)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	// The points are only used after the hash of the whole file has been checked, so they are read without
	// subgroup checks.
	hasher := sha256.New()
	r := bufio.NewReaderSize(io.TeeReader(f, hasher), 1<<20)
	srs := &kzg_bls12381.SRS{}
	if _, err := srs.UnsafeReadFrom(r); err != nil {
		return nil, fmt.Errorf("reading srs %s: %w", fileName, err)
	}
	if _, err := io.Copy(io.Discard, r); err != nil {
		return nil, fmt.Errorf("reading srs %s: %w", fileName, err)
	}
	if got := hasher.Sum(nil); !bytes.Equal(got, want) {
		return nil, fmt.Errorf("srs %s has sha256 %x, expected %x", fileName, got, want)
	}
	if len(srs.Pk.G1) < numG1Points {
		return nil, fmt.Errorf("srs %s has %d G1 points, need %d", fileName, len(srs.Pk.G1), numG1Points)
	}
	srs.Pk.G1 = srs.Pk.G1[:numG1Points]
	return srs, nil
}

// Returns a RangeReader over a local copy of the challenge file.
func FileRangeReader(fileName string) RangeReader {
	return func(offset int64, length int64) ([]byte, error) {
		f, err := os.Open(fileName)
		if err != nil {
			return nil, err
		}
		defer f.Close()
		data := make([]byte, length)
		if _, err := f.ReadAt(data, offset); err != nil {
			return nil, err
		}
		return data, nil
	}
}

// Writes srs as the starting point of a gnark-crypto KZG ceremony, in the serialization of kzg.MpcSetup:
// an empty update proof, the number of G1 points, [tau^i]_1 for i >= 1, [tau]_2 and an all-zero challenge.
// The output depends only on the points of srs.
func WriteStartingSetup(w io.Writer, srs *kzg_bls12381.SRS) error {
	var proof mpcsetup.UpdateProof
	if _, err := proof.WriteTo(w); err != nil {
		return err
	}
	if err := binary.Write(w, binary.BigEndian, uint64(len(srs.Pk.G1))); err != nil {
		return err
	}
	enc := bls12381.NewEncoder(w)
	for i := 1; i < len(srs.Pk.G1); i++ {
		if err := enc.Encode(&srs.Pk.G1[i]); err != nil {
			return err
		}
	}
	if err := enc.Encode(&srs.Vk.G2[1]); err != nil {
		return err
	}
	return enc.Encode(make([]byte, sha256.Size))
}
