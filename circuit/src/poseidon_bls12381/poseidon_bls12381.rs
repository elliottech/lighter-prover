// Portions of this file are derived from succinctx
// Copyright (c) 2023 Succinct Labs
// Licensed under the MIT License. See THIRD_PARTY_NOTICES for details.

use std::ops::{AddAssign, MulAssign};

use ff::Field;

use super::field::Fr;
use super::poseidon_bls12381_constants::{C_CONSTANTS, M_MATRIX, P_MATRIX, S_CONSTANTS};

pub const RATE: usize = 3;
pub const WIDTH: usize = 4;
pub const FULL_ROUNDS: usize = 8;
pub const PARTIAL_ROUNDS: usize = 56;
pub const GOLDILOCKS_ELEMENTS: usize = 3;

pub type PoseidonState = [Fr; WIDTH];

// Same round structure and optimized constants layout as
// https://github.com/iden3/go-iden3-crypto/blob/e5cf066b8be3da9a3df9544c65818df189fdbebe/poseidon/poseidon.go
// with constants for the BLS12-381 scalar field, see poseidon_params.py.
pub fn permution(state: &mut PoseidonState) {
    ark(state, 0);
    full_rounds(state, true);
    partial_rounds(state);
    full_rounds(state, false);
}

fn ark(state: &mut PoseidonState, it: usize) {
    for i in 0..WIDTH {
        state[i].add_assign(&C_CONSTANTS[it + i]);
    }
}

fn exp5(mut x: Fr) -> Fr {
    let aux = x;
    x = x.square();
    x = x.square();
    x.mul_assign(&aux);

    x
}

fn exp5_state(state: &mut PoseidonState) {
    for state_element in state.iter_mut().take(WIDTH) {
        *state_element = exp5(*state_element);
    }
}

fn full_rounds(state: &mut PoseidonState, first: bool) {
    for i in 0..FULL_ROUNDS / 2 - 1 {
        exp5_state(state);
        if first {
            ark(state, (i + 1) * WIDTH);
        } else {
            ark(
                state,
                (FULL_ROUNDS / 2 + 1) * WIDTH + PARTIAL_ROUNDS + i * WIDTH,
            );
        }
        mix(state, &M_MATRIX);
    }

    exp5_state(state);
    if first {
        ark(state, (FULL_ROUNDS / 2) * WIDTH);
        mix(state, &P_MATRIX);
    } else {
        mix(state, &M_MATRIX);
    }
}

fn partial_rounds(state: &mut PoseidonState) {
    for i in 0..PARTIAL_ROUNDS {
        state[0] = exp5(state[0]);
        state[0].add_assign(&C_CONSTANTS[(FULL_ROUNDS / 2 + 1) * WIDTH + i]);

        let mut mul;
        let mut new_state0 = Fr::ZERO;
        for j in 0..WIDTH {
            mul = Fr::ZERO;
            mul.add_assign(&S_CONSTANTS[(WIDTH * 2 - 1) * i + j]);
            mul.mul_assign(&state[j]);
            new_state0.add_assign(&mul);
        }

        for k in 1..WIDTH {
            mul = Fr::ZERO;
            mul.add_assign(&state[0]);
            mul.mul_assign(&S_CONSTANTS[(WIDTH * 2 - 1) * i + WIDTH + k - 1]);
            state[k].add_assign(&mul);
        }

        state[0] = new_state0;
    }
}

fn mix(state: &mut PoseidonState, constant_matrix: &[Vec<Fr>]) {
    let mut result: PoseidonState = [Fr::ZERO; WIDTH];

    let mut mul;
    for (i, result_element) in result.iter_mut().enumerate().take(WIDTH) {
        for j in 0..WIDTH {
            mul = Fr::ZERO;
            mul.add_assign(&constant_matrix[j][i]);
            mul.mul_assign(&state[j]);
            result_element.add_assign(&mul);
        }
    }

    state[..WIDTH].copy_from_slice(&result[..WIDTH]);
}

#[cfg(test)]
mod permutation_tests {
    use anyhow::Ok;
    use ff::{Field, PrimeField};

    use super::{WIDTH, permution, *};

    #[test]
    fn test_permuation() -> Result<(), anyhow::Error> {
        // Test inputs are:
        // 1. all zeros
        // 2. range 0..WIDTH
        // 3. all max BLS12-381 scalar field values
        // 4. the output of 2.
        // Expected outputs are computed by poseidon_params.py with the unoptimized permutation.
        // The output of 2. is also what the HorizenLabs reference implementation returns for
        // POSEIDON_BLS_4_PARAMS.

        let max_value: Fr = Fr::from_str_vartime(
            "52435875175126190479447740508185965837690552500527637822603658699938581184512",
        )
        .unwrap();

        let test_vectors: Vec<([Fr; 4], [Fr; 4])> = vec![
            (
                [Fr::ZERO; 4],
                [
                    Fr::from_str_vartime("50865577220018033417564815708901487729184617443553921891493491826811926361795").unwrap(),
                    Fr::from_str_vartime("27167553635110765443393198302225722322110348442689465657214622255335132231631").unwrap(),
                    Fr::from_str_vartime("36959384694781386546609330339163325281991881277587950515470253976924776364086").unwrap(),
                    Fr::from_str_vartime("28424288546860097323925404209476490484378766396553374271633788233935437617125").unwrap(),
                ],
            ),
            (
                [
                    Fr::from_str_vartime("0").unwrap(),
                    Fr::from_str_vartime("1").unwrap(),
                    Fr::from_str_vartime("2").unwrap(),
                    Fr::from_str_vartime("3").unwrap(),
                ],
                [
                    Fr::from_str_vartime("28455818385947472097341306019435106514847999505725405126636842851898278092227").unwrap(),
                    Fr::from_str_vartime("11569574710359271489817450955337064168456350782825864197433973367320709035569").unwrap(),
                    Fr::from_str_vartime("32152111388276214305773915735369838868707641920710641060083857604679175792415").unwrap(),
                    Fr::from_str_vartime("27950015919127223672363944183509044382277027317211127629424619054241617335804").unwrap(),
                ],
            ),
            (
                [max_value; 4],
                [
                    Fr::from_str_vartime("19643477957797762214244783470302563558928899708957930571605685894503749772213").unwrap(),
                    Fr::from_str_vartime("44015785032251692499293645596548536387601836481801854223187649083164845626101").unwrap(),
                    Fr::from_str_vartime("7389574179641930796502246203796058427661116469497009396809069561383186036176").unwrap(),
                    Fr::from_str_vartime("15824289156192513867210807274139670376875027615179805033672602632046846605173").unwrap(),
                ],
            ),
            (
                [
                    Fr::from_str_vartime("28455818385947472097341306019435106514847999505725405126636842851898278092227").unwrap(),
                    Fr::from_str_vartime("11569574710359271489817450955337064168456350782825864197433973367320709035569").unwrap(),
                    Fr::from_str_vartime("32152111388276214305773915735369838868707641920710641060083857604679175792415").unwrap(),
                    Fr::from_str_vartime("27950015919127223672363944183509044382277027317211127629424619054241617335804").unwrap(),
                ],
                [
                    Fr::from_str_vartime("16533557060760921728468184980541961037374387128604894421028140104932026668883").unwrap(),
                    Fr::from_str_vartime("15385549793844303239601381003246154152773894255865065684896642912983083335672").unwrap(),
                    Fr::from_str_vartime("42759547757330287324026636433446446997060442386507175840412222895278520077329").unwrap(),
                    Fr::from_str_vartime("13552006500035996552701052336850186977810344661819146098717340675267318081938").unwrap(),
                ],
            ),
        ];

        for (mut input, expected_output) in test_vectors.into_iter() {
            permution(&mut input);
            for i in 0..WIDTH {
                assert_eq!(input[i], expected_output[i]);
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod merkle_tree_tests {
    use anyhow::Result;
    use plonky2::field::extension::Extendable;
    use plonky2::hash::hash_types::RichField;
    use plonky2::hash::merkle_proofs::verify_merkle_proof_to_cap;
    use plonky2::hash::merkle_tree::MerkleTree;
    use plonky2::plonk::config::GenericConfig;

    use crate::poseidon_bls12381::plonky2_config::PoseidonBLS12381GoldilocksConfig;

    fn random_data<F: RichField>(n: usize, k: usize) -> Vec<Vec<F>> {
        (0..n).map(|_| F::rand_vec(k)).collect()
    }

    fn verify_all_leaves<
        F: RichField + Extendable<D>,
        C: GenericConfig<D, F = F>,
        const D: usize,
    >(
        leaves: Vec<Vec<F>>,
        cap_height: usize,
    ) -> Result<()> {
        let tree = MerkleTree::<F, C::Hasher>::new(leaves.clone(), cap_height);
        for (i, leaf) in leaves.into_iter().enumerate() {
            let proof = tree.prove(i);
            verify_merkle_proof_to_cap(leaf, i, &tree.cap, &proof)?;
        }
        Ok(())
    }

    #[test]
    #[should_panic]
    fn test_cap_height_too_big() {
        const D: usize = 2;
        type C = PoseidonBLS12381GoldilocksConfig;
        type F = <C as GenericConfig<D>>::F;

        let log_n = 8;
        let cap_height = log_n + 1; // Should panic if `cap_height > len_n`.

        let leaves = random_data::<F>(1 << log_n, 7);
        let _ = MerkleTree::<F, <C as GenericConfig<D>>::Hasher>::new(leaves, cap_height);
    }

    #[test]
    fn test_cap_height_eq_log2_len() -> Result<()> {
        const D: usize = 2;
        type C = PoseidonBLS12381GoldilocksConfig;
        type F = <C as GenericConfig<D>>::F;

        let log_n = 8;
        let n = 1 << log_n;
        let leaves = random_data::<F>(n, 7);

        verify_all_leaves::<F, C, D>(leaves, log_n)?;

        Ok(())
    }

    #[test]
    fn test_merkle_trees() -> Result<()> {
        const D: usize = 2;
        type C = PoseidonBLS12381GoldilocksConfig;
        type F = <C as GenericConfig<D>>::F;

        let log_n = 8;
        let n = 1 << log_n;
        let leaves = random_data::<F>(n, 7);

        verify_all_leaves::<F, C, D>(leaves, 1)?;

        Ok(())
    }
}
