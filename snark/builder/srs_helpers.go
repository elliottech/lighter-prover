// Portions of this file are derived from sp1
// Copyright (c) 2023 Succinct Labs
// Licensed under the MIT License. See THIRD_PARTY_NOTICES for details.

package builder

import (
	"github.com/consensys/gnark-crypto/ecc"
	kzg_bls12381 "github.com/consensys/gnark-crypto/ecc/bls12-381/kzg"
	"github.com/consensys/gnark-crypto/kzg"
	"github.com/consensys/gnark/constraint"
)

// Size of the plonk domain of the constraint system
func DomainSize(scs constraint.ConstraintSystem) int {
	return int(ecc.NextPowerOfTwo(uint64(scs.GetNbPublicVariables() + scs.GetNbConstraints())))
}

// Taken from https://github.com/succinctlabs/sp1/blob/15b274359964f6afada9b7293cdc2864a7177054/crates/recursion/gnark-ffi/go/sp1/trusted_setup/trusted_setup.go#L151
func ToLagrange(scs constraint.ConstraintSystem, canonicalSRS kzg.SRS) kzg.SRS {
	var lagrangeSRS kzg.SRS

	switch srs := canonicalSRS.(type) {
	case *kzg_bls12381.SRS:
		var err error
		newSRS := &kzg_bls12381.SRS{Vk: srs.Vk}
		newSRS.Pk.G1, err = kzg_bls12381.ToLagrangeG1(srs.Pk.G1[:DomainSize(scs)])
		if err != nil {
			panic(err)
		}
		lagrangeSRS = newSRS
	default:
		panic("unrecognized curve")
	}

	return lagrangeSRS
}
