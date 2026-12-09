package trusted_setup

import (
	"crypto/rand"
	"fmt"
	"io"
	"log"
	"math/big"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"sync"

	"github.com/consensys/gnark-crypto/ecc"
	bls12381 "github.com/consensys/gnark-crypto/ecc/bls12-381"
	"github.com/consensys/gnark-crypto/ecc/bls12-381/fr"
	kzg_bls12381 "github.com/consensys/gnark-crypto/ecc/bls12-381/kzg"
)

// Filecoin phase 1 powers of tau over BLS12-381, challenge_19 (77,309,411,488 bytes).
// Layout: 64-byte hash, 2^28-1 G1 powers of tau (96 bytes each, uncompressed), 2^27 G2 powers of tau
// (192 bytes each, uncompressed), then Groth16-only data that PLONK does not need.
// The URL is the copy served by Avail (github.com/availproject/avail-srs). Filecoin's own location,
// trusted-setup.filecoin.io/phase1/challenge_19, no longer answers.
const (
	FilecoinChallengeURL = "https://srs.availproject.org/challenge_19"

	challengeHashSize   = 64
	challengeNumG1      = 1<<28 - 1
	challengeG1Size     = bls12381.SizeOfG1AffineUncompressed
	challengeG2Size     = bls12381.SizeOfG2AffineUncompressed
	challengeG1Offset   = challengeHashSize
	challengeG2Offset   = challengeG1Offset + challengeNumG1*challengeG1Size
	fetchChunkNumPoints = 1 << 18
)

// Returns `length` bytes of the challenge file starting at `offset`.
type RangeReader func(offset int64, length int64) ([]byte, error)

func HTTPRangeReader(url string) RangeReader {
	return func(offset int64, length int64) ([]byte, error) {
		req, err := http.NewRequest(http.MethodGet, url, nil)
		if err != nil {
			return nil, err
		}
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-%d", offset, offset+length-1))
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			return nil, err
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusPartialContent {
			return nil, fmt.Errorf("range request not honoured: status %s", resp.Status)
		}
		data, err := io.ReadAll(io.LimitReader(resp.Body, length+1))
		if err != nil {
			return nil, err
		}
		if int64(len(data)) != length {
			return nil, fmt.Errorf("range request returned %d bytes, expected %d", len(data), length)
		}
		return data, nil
	}
}

// Fetches the first numG1Points G1 powers of tau and [1]_2, [tau]_2 and builds the gnark KZG SRS.
// gnark PLONK needs numG1Points = domain size + 3. The points are verified before returning.
func FetchFilecoinSRS(read RangeReader, numG1Points int) (*kzg_bls12381.SRS, error) {
	if numG1Points < 2 || numG1Points > challengeNumG1 {
		return nil, fmt.Errorf("numG1Points %d out of range [2, %d]", numG1Points, challengeNumG1)
	}

	srs := &kzg_bls12381.SRS{}
	srs.Pk.G1 = make([]bls12381.G1Affine, numG1Points)
	for start := 0; start < numG1Points; start += fetchChunkNumPoints {
		end := min(start+fetchChunkNumPoints, numG1Points)
		data, err := read(int64(challengeG1Offset)+int64(start)*challengeG1Size, int64(end-start)*challengeG1Size)
		if err != nil {
			return nil, fmt.Errorf("fetching G1 points [%d, %d): %w", start, end, err)
		}
		if err := parseG1(data, srs.Pk.G1[start:end]); err != nil {
			return nil, fmt.Errorf("parsing G1 points [%d, %d): %w", start, end, err)
		}
	}

	data, err := read(challengeG2Offset, 2*challengeG2Size)
	if err != nil {
		return nil, fmt.Errorf("fetching G2 points: %w", err)
	}
	for i := 0; i < 2; i++ {
		// SetBytes checks that the point is on the curve and in the prime order subgroup.
		if _, err := srs.Vk.G2[i].SetBytes(data[i*challengeG2Size : (i+1)*challengeG2Size]); err != nil {
			return nil, fmt.Errorf("parsing G2 point %d: %w", i, err)
		}
	}
	srs.Vk.G1 = srs.Pk.G1[0]
	srs.Vk.Lines[0] = bls12381.PrecomputeLines(srs.Vk.G2[0])
	srs.Vk.Lines[1] = bls12381.PrecomputeLines(srs.Vk.G2[1])

	if err := VerifySRS(srs); err != nil {
		return nil, err
	}
	return srs, nil
}

func parseG1(data []byte, points []bls12381.G1Affine) error {
	nbWorkers := runtime.NumCPU()
	errs := make([]error, nbWorkers)
	var wg sync.WaitGroup
	for w := 0; w < nbWorkers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			for i := w; i < len(points); i += nbWorkers {
				// SetBytes checks that the point is on the curve and in the prime order subgroup.
				if _, err := points[i].SetBytes(data[i*challengeG1Size : (i+1)*challengeG1Size]); err != nil {
					errs[w] = fmt.Errorf("point %d: %w", i, err)
					return
				}
			}
		}(w)
	}
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			return err
		}
	}
	return nil
}

// Checks that the SRS starts at the generators and that the G1 points are consecutive powers of the tau of [tau]_2:
// e([tau^{i+1}]_1, [1]_2) = e([tau^i]_1, [tau]_2) for all i, batched with a random linear combination.
func VerifySRS(srs *kzg_bls12381.SRS) error {
	_, _, g1Gen, g2Gen := bls12381.Generators()
	n := len(srs.Pk.G1)
	if n < 2 {
		return fmt.Errorf("srs has %d G1 points", n)
	}
	if !srs.Pk.G1[0].Equal(&g1Gen) || !srs.Vk.G1.Equal(&g1Gen) {
		return fmt.Errorf("srs does not start at the G1 generator")
	}
	if !srs.Vk.G2[0].Equal(&g2Gen) {
		return fmt.Errorf("srs does not start at the G2 generator")
	}
	if srs.Vk.G2[1].IsInfinity() || srs.Vk.G2[1].Equal(&g2Gen) || srs.Pk.G1[1].IsInfinity() || srs.Pk.G1[1].Equal(&g1Gen) {
		return fmt.Errorf("srs has a trivial tau")
	}

	// 128-bit random coefficients
	coeffs := make([]fr.Element, n-1)
	buf := make([]byte, 16*(n-1))
	if _, err := rand.Read(buf); err != nil {
		return err
	}
	for i := range coeffs {
		coeffs[i].SetBigInt(new(big.Int).SetBytes(buf[16*i : 16*(i+1)]))
	}

	var low, high bls12381.G1Affine
	if _, err := low.MultiExp(srs.Pk.G1[:n-1], coeffs, ecc.MultiExpConfig{}); err != nil {
		return err
	}
	if _, err := high.MultiExp(srs.Pk.G1[1:], coeffs, ecc.MultiExpConfig{}); err != nil {
		return err
	}
	low.Neg(&low)
	ok, err := bls12381.PairingCheck([]bls12381.G1Affine{high, low}, []bls12381.G2Affine{srs.Vk.G2[0], srs.Vk.G2[1]})
	if err != nil {
		return err
	}
	if !ok {
		return fmt.Errorf("srs G1 points are not consecutive powers of tau")
	}
	return nil
}

// Loads the SRS with numG1Points G1 points from cacheDir, fetching it from the challenge file when it is not cached.
// The SRS is verified in both cases.
func LoadFilecoinSRS(numG1Points int, cacheDir string) (*kzg_bls12381.SRS, error) {
	fileName := filepath.Join(cacheDir, fmt.Sprintf("filecoin_challenge_19_g1_%d.srs", numG1Points))

	if f, err := os.Open(fileName); err == nil {
		defer f.Close()
		srs := &kzg_bls12381.SRS{}
		if _, err := srs.ReadFrom(f); err != nil {
			return nil, fmt.Errorf("reading cached srs %s: %w", fileName, err)
		}
		if len(srs.Pk.G1) != numG1Points {
			return nil, fmt.Errorf("cached srs %s has %d G1 points, expected %d", fileName, len(srs.Pk.G1), numG1Points)
		}
		if err := VerifySRS(srs); err != nil {
			return nil, fmt.Errorf("cached srs %s: %w", fileName, err)
		}
		return srs, nil
	}

	srs, err := FetchFilecoinSRS(HTTPRangeReader(FilecoinChallengeURL), numG1Points)
	if err != nil {
		return nil, err
	}

	if err := os.MkdirAll(cacheDir, os.ModePerm); err != nil {
		return nil, err
	}
	tmp, err := os.CreateTemp(cacheDir, "srs-*.tmp")
	if err != nil {
		return nil, err
	}
	defer os.Remove(tmp.Name())
	if _, err := srs.WriteTo(tmp); err != nil {
		tmp.Close()
		return nil, err
	}
	if err := tmp.Close(); err != nil {
		return nil, err
	}
	if err := os.Rename(tmp.Name(), fileName); err != nil {
		return nil, err
	}
	return srs, nil
}

func sanityCheck(srs *kzg_bls12381.SRS) {
	// we can now use the SRS to verify a proof
	// create a polynomial
	f := randomPolynomial(min(60, len(srs.Pk.G1)))

	// commit the polynomial
	digest, err := kzg_bls12381.Commit(f, srs.Pk)
	if err != nil {
		log.Fatal(err)
	}

	// compute opening proof at a random point
	var point fr.Element
	point.SetString("4321")
	proof, err := kzg_bls12381.Open(f, point, srs.Pk)
	if err != nil {
		log.Fatal(err)
	}

	// verify the claimed valued
	expected := eval(f, point)
	if !proof.ClaimedValue.Equal(&expected) {
		log.Fatal("inconsistent claimed value")
	}

	// verify correct proof
	err = kzg_bls12381.Verify(&digest, &proof, point, srs.Vk)
	if err != nil {
		log.Fatal(err)
	}
}

func randomPolynomial(size int) []fr.Element {
	f := make([]fr.Element, size)
	for i := 0; i < size; i++ {
		f[i].SetRandom()
	}
	return f
}

// eval returns p(point) where p is interpreted as a polynomial
// ∑_{i<len(p)}p[i]Xⁱ
func eval(p []fr.Element, point fr.Element) fr.Element {
	var res fr.Element
	n := len(p)
	res.Set(&p[n-1])
	for i := n - 2; i >= 0; i-- {
		res.Mul(&res, &point).Add(&res, &p[i])
	}
	return res
}

// Fetches the Filecoin SRS with numG1Points G1 points (cached under ./data) and writes it to fileName.
func DownloadAndSaveFilecoinSrs(numG1Points int, fileName string) {
	srs, err := LoadFilecoinSRS(numG1Points, "./data")
	if err != nil {
		log.Fatal("when loading filecoin srs: ", err)
	}
	log.Println("success ✅: srs points are valid powers of tau")

	// sanity check
	sanityCheck(srs)
	log.Println("success ✅: kzg sanity check with SRS")

	fSRS, err := os.Create(fileName)
	if err != nil {
		log.Fatal("error creating srs file: ", err)
	}
	defer fSRS.Close()

	_, err = srs.WriteTo(fSRS)
	if err != nil {
		log.Fatal("error writing srs file: ", err)
	}
}
