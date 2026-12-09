// Copyright (c) Elliot Technologies, Inc.
// SPDX-License-Identifier: BUSL-1.1

package main

import (
	"flag"
	"fmt"
	"log"
	"os"

	"github.com/consensys/gnark/backend/plonk"
	plonk_bls12381 "github.com/consensys/gnark/backend/plonk/bls12-381"
	"github.com/consensys/gnark/constraint"
	"github.com/elliottech/lighter-prover/gnark-plonky2-verifier/solidity"
	"github.com/elliottech/lighter-prover/gnark-plonky2-verifier/trusted_setup"
	"github.com/elliottech/lighter-prover/snark/builder"
)

// go run snark/main.go -circuit-data common_circuit_data.json -verifier-circuit-data verifier_only_circuit_data.json -srs srs_dir -generate-keys -pis proof_with_public_inputs.json
func main() {
	name := flag.String("name", "final", "name prefix for output files")
	circuitDataPath := flag.String("circuit-data", "", "path to the circuit data")
	verifierCircuitDataPath := flag.String("verifier-circuit-data", "", "path to the verifier circuit data")
	outputPath := flag.String("output", ".", "folder to save the output")
	generatKeys := flag.Bool("generate-keys", false, "generate proving and verification keys")
	srsPath := flag.String("srs", "", "directory of the srs cache")
	proofWithPublicInputsPath := flag.String("pis", "", "path to the proof with public inputs")
	placeHolder := flag.String("place-holder", "true", "use place holder pis")
	upgradable := flag.Bool("upgradable", false, "export a verifier contract that is deployed behind a proxy")
	flag.Parse()

	if *circuitDataPath == "" {
		panic("circuit data path is required")
	}
	if *verifierCircuitDataPath == "" {
		panic("verifier circuit data path is required")
	}

	var r1CS constraint.ConstraintSystem
	var innerCircuitDigest string
	var err error

	if *placeHolder == "true" {
		r1CS, innerCircuitDigest, err = builder.BuildCircuitPlaceHolder(*circuitDataPath, *verifierCircuitDataPath)
	} else {
		if *proofWithPublicInputsPath == "" {
			panic("proof with public inputs path is required")
		}
		r1CS, innerCircuitDigest, err = builder.BuildCircuit(*circuitDataPath, *verifierCircuitDataPath, *proofWithPublicInputsPath)
	}
	if err != nil {
		panic(fmt.Errorf("failed to build circuit: %v", err))
	}

	fileName := fmt.Sprintf("%s/%s::%s.r1cs", *outputPath, *name, innerCircuitDigest)
	r1CSFile, err := os.Create(fileName)
	if err != nil {
		panic(fmt.Errorf("failed to create output file: %v", err))
	}
	defer r1CSFile.Close()
	_, err = r1CS.WriteTo(r1CSFile)
	if err != nil {
		panic(fmt.Errorf("failed to write R1CS to file: %v", err))
	}

	if !*generatKeys {
		return
	}

	if *srsPath == "" {
		panic("srs path is required")
	}

	// gnark plonk needs domain size + 3 G1 points
	srs, err := trusted_setup.LoadSRS(builder.DomainSize(r1CS)+3, *srsPath)
	if err != nil {
		panic(fmt.Errorf("failed to load srs: %v", err))
	}
	// convert G1 points to lagrange form
	srsLagrange := builder.ToLagrange(r1CS, srs)

	var vk plonk.VerifyingKey
	var pk plonk.ProvingKey
	pk, vk, err = plonk.Setup(r1CS, srs, srsLagrange)
	if err != nil {
		panic(fmt.Errorf("failed to setup plonk: %v", err))
	}

	log.Println("Saving pk, vk, and verifier contract")

	pkFileName := fmt.Sprintf("%s/%s::%s.pk", *outputPath, *name, innerCircuitDigest)
	fPK, err := os.Create(pkFileName)
	if err != nil {
		panic(fmt.Errorf("failed to create proving key file: %v", err))
	}
	defer fPK.Close()
	pk.WriteTo(fPK)

	vkFileName := fmt.Sprintf("%s/%s::%s.vk", *outputPath, *name, innerCircuitDigest)
	fVK, err := os.Create(vkFileName)
	if err != nil {
		panic(fmt.Errorf("failed to create verifying key file: %v", err))
	}
	defer fVK.Close()
	vk.WriteTo(fVK)

	verifierContractFileName := fmt.Sprintf("%s/%s::%s.sol", *outputPath, *name, innerCircuitDigest)
	fSolidity, err := os.Create(verifierContractFileName)
	if err != nil {
		panic(fmt.Errorf("failed to create solidity file: %v", err))
	}
	if err = solidity.ExportVerifier(vk.(*plonk_bls12381.VerifyingKey), *upgradable, fSolidity); err != nil {
		panic(err)
	}
	defer fSolidity.Close()
}
