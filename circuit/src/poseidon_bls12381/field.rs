// Portions of this file are derived from succinctx
// Copyright (c) 2023 Succinct Labs
// Licensed under the MIT License. See THIRD_PARTY_NOTICES for details.

use ff::PrimeField;

#[derive(PrimeField)]
#[PrimeFieldModulus = "52435875175126190479447740508185965837690552500527637822603658699938581184513"]
#[PrimeFieldGenerator = "7"]
#[PrimeFieldReprEndianness = "little"]
pub struct Fr([u64; 4]);
