// Copyright (c) Elliot Technologies, Inc.
// SPDX-License-Identifier: BUSL-1.1

package main

import (
	"flag"
	"fmt"
	"log"
	"os"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark/backend/plonk"
	plonk_bls12381 "github.com/consensys/gnark/backend/plonk/bls12-381"
	"github.com/consensys/gnark/constraint"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/scs"
	"github.com/elliottech/lighter-prover/desertexit/circuits/wrapper/circuit"
	"github.com/elliottech/lighter-prover/gnark-plonky2-verifier/solidity"
	"github.com/elliottech/lighter-prover/gnark-plonky2-verifier/trusted_setup"
	"github.com/elliottech/lighter-prover/gnark-plonky2-verifier/types"
	"github.com/elliottech/lighter-prover/gnark-plonky2-verifier/variables"
	snarkBuilder "github.com/elliottech/lighter-prover/snark/builder"
)

func main() {
	circuitDataPath := flag.String("circuit-data", "", "path to the circuit data")
	verifierCircuitDataPath := flag.String("verifier-circuit-data", "", "path to the verifier circuit data")
	srsPath := flag.String("srs", "", "directory of the srs cache")
	innerCircuitDigest := flag.String("inner-circuit-digest", "", "digest for circuit outputs (optional)")
	outputPath := flag.String("output-path", ".", "output directory for generated files")
	flag.Parse()

	if *circuitDataPath == "" {
		panic("circuit data path is required")
	}
	if *verifierCircuitDataPath == "" {
		panic("verifier circuit data path is required")
	}
	if *srsPath == "" {
		panic("srs path is required")
	}

	// Do not build the circuits if the files already exist
	digest := *innerCircuitDigest
	if digest != "" {
		r1csFile := fmt.Sprintf("%s/desertwrapper::%s.r1cs", *outputPath, digest)
		pkFile := fmt.Sprintf("%s/desertwrapper::%s.pk", *outputPath, digest)
		vkFile := fmt.Sprintf("%s/desertwrapper::%s.vk", *outputPath, digest)
		solFile := fmt.Sprintf("%s/desertwrapper::%s.sol", *outputPath, digest)

		allExist := true
		for _, f := range []string{r1csFile, pkFile, vkFile, solFile} {
			if _, err := os.Stat(f); os.IsNotExist(err) {
				log.Printf("File %s does not exist, will build circuits.", f)
				allExist = false
			}
		}
		if allExist {
			log.Printf("All circuit files for digest %s exist, skipping build.", digest)
			return
		}
	}

	log.Println("Building circuit...")
	r1CS, computedDigest, err := BuildCircuitPlaceHolder(*circuitDataPath, *verifierCircuitDataPath)
	if err != nil {
		panic(fmt.Errorf("failed to build circuit: %v", err))
	}
	digest = computedDigest

	// gnark plonk needs domain size + 3 G1 points
	srs, err := trusted_setup.LoadSRS(snarkBuilder.DomainSize(r1CS)+3, *srsPath)
	if err != nil {
		panic(fmt.Errorf("failed to load srs: %v", err))
	}
	// convert G1 points to lagrange form
	srsLagrange := snarkBuilder.ToLagrange(r1CS, srs)

	fileName := fmt.Sprintf("%s/desertwrapper::%s.r1cs", *outputPath, digest)
	fmt.Printf("Circuit built successfully. Writing R1CS to file %s", fileName)
	r1CSFile, err := os.Create(fileName)
	if err != nil {
		panic(fmt.Errorf("failed to create output file: %v", err))
	}
	defer r1CSFile.Close()
	_, err = r1CS.WriteTo(r1CSFile)
	if err != nil {
		panic(fmt.Errorf("failed to write R1CS to file: %v", err))
	}

	log.Println("Creating proving and verifying keys...")
	pk, vk, err := plonk.Setup(r1CS, srs, srsLagrange)
	if err != nil {
		panic(fmt.Errorf("failed to setup plonk: %v", err))
	}

	pkFileName := fmt.Sprintf("%s/desertwrapper::%s.pk", *outputPath, digest)
	log.Println("Keys generated. Writing proving key to", pkFileName)
	fPK, err := os.Create(pkFileName)
	if err != nil {
		panic(fmt.Errorf("failed to create proving key file: %v", err))
	}
	defer fPK.Close()
	pk.WriteTo(fPK)

	vkFileName := fmt.Sprintf("%s/desertwrapper::%s.vk", *outputPath, digest)
	log.Println("Writing verifying key to", vkFileName)
	fVK, err := os.Create(vkFileName)
	if err != nil {
		panic(fmt.Errorf("failed to create verifying key file: %v", err))
	}
	defer fVK.Close()
	vk.WriteTo(fVK)

	verifierContractFileName := fmt.Sprintf("%s/desertwrapper::%s.sol", *outputPath, digest)
	log.Println("Writing verifier contract to", verifierContractFileName)
	fSolidity, err := os.Create(verifierContractFileName)
	if err != nil {
		panic(fmt.Errorf("failed to create solidity file: %v", err))
	}
	if err = solidity.ExportVerifier(vk.(*plonk_bls12381.VerifyingKey), false, fSolidity); err != nil {
		panic(err)
	}
	defer fSolidity.Close()

	log.Println("All files generated successfully")
}

// Returns the R1CS and the circuit digest that is going to be verified. It uses circuit data to generate a place holder proof.
func BuildCircuitPlaceHolder(commonCircuitDataPath, verifierCircuitDataPath string) (constraint.ConstraintSystem, string, error) {
	commonCircuitData := types.ReadCommonCircuitData(commonCircuitDataPath)
	verifierOnlyCircuitDataRaw := types.ReadVerifierOnlyCircuitData(verifierCircuitDataPath)
	verifierOnlyCircuitData := variables.DeserializeVerifierOnlyCircuitData(verifierOnlyCircuitDataRaw)
	proof, publicInputs := snarkBuilder.PlaceHolderProof(commonCircuitData)

	circuit := circuit.VerifierCircuit{
		Commitment:              frontend.Variable(0),
		PublicInputs:            publicInputs,
		Proof:                   proof,
		VerifierOnlyCircuitData: verifierOnlyCircuitData,
		CommonCircuitData:       commonCircuitData,
	}

	builder := scs.NewBuilder[constraint.U64]
	r1cs, err := frontend.Compile(ecc.BLS12_381.ScalarField(), builder, &circuit)
	if err != nil {
		return nil, "", fmt.Errorf("failed to compile circuit: %v", err)
	}

	return r1cs, verifierOnlyCircuitDataRaw.CircuitDigest, nil
}
