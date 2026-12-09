package solidity

import (
	"bytes"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark/backend"
	"github.com/consensys/gnark/backend/plonk"
	plonk_bls12381 "github.com/consensys/gnark/backend/plonk/bls12-381"
	"github.com/consensys/gnark/backend/solidity"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/scs"
	"github.com/consensys/gnark/test/unsafekzg"
)

type cubicCircuit struct {
	X frontend.Variable
	Y frontend.Variable `gnark:",public"`
}

func (c *cubicCircuit) Define(api frontend.API) error {
	api.AssertIsEqual(api.Mul(c.X, c.X, c.X), c.Y)
	return nil
}

func TestExportVerifierChecksPrecompileOutput(t *testing.T) {
	ccs, err := frontend.Compile(ecc.BLS12_381.ScalarField(), scs.NewBuilder, &cubicCircuit{})
	if err != nil {
		t.Fatal(err)
	}
	srs, srsLagrange, err := unsafekzg.NewSRS(ccs)
	if err != nil {
		t.Fatal(err)
	}
	pk, vk, err := plonk.Setup(ccs, srs, srsLagrange)
	if err != nil {
		t.Fatal(err)
	}

	var contract bytes.Buffer
	if err := ExportVerifier(vk.(*plonk_bls12381.VerifyingKey), false, &contract); err != nil {
		t.Fatal(err)
	}
	if n := strings.Count(contract.String(), "iszero(eq(returndatasize(), 0x80))"); n != 4 {
		t.Fatalf("expected 4 checked MSM calls, found %d", n)
	}
	if n := strings.Count(contract.String(), "iszero(eq(returndatasize(), 0x20))"); n != 1 {
		t.Fatalf("expected 1 checked pairing call, found %d", n)
	}

	if strings.Contains(contract.String(), "function upgrade(") {
		t.Fatal("verifier without a proxy has an upgrade function")
	}
	var upgradableContract bytes.Buffer
	if err := ExportVerifier(vk.(*plonk_bls12381.VerifyingKey), true, &upgradableContract); err != nil {
		t.Fatal(err)
	}
	if upgradableContract.String() != strings.Replace(contract.String(), contractDeclaration, contractDeclaration+upgradableFunctions, 1) {
		t.Fatal("upgradable verifier differs by more than the upgrade functions")
	}

	// Set VERIFIER_OUT to keep the contract and a proof of 3^3 = 27 for an on-chain check.
	dir := os.Getenv("VERIFIER_OUT")
	if dir == "" {
		return
	}
	witness, err := frontend.NewWitness(&cubicCircuit{X: 3, Y: 27}, ecc.BLS12_381.ScalarField())
	if err != nil {
		t.Fatal(err)
	}
	proof, err := plonk.Prove(ccs, pk, witness, solidity.WithProverTargetSolidityVerifier(backend.PLONK))
	if err != nil {
		t.Fatal(err)
	}
	proofBytes := proof.(*plonk_bls12381.Proof).MarshalSolidity()
	if err := os.WriteFile(filepath.Join(dir, "V.sol"), contract.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "proof.hex"), []byte("0x"+hex.EncodeToString(proofBytes)), 0o644); err != nil {
		t.Fatal(err)
	}
}
