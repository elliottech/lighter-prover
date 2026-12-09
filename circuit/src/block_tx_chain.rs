// Copyright (c) Elliot Technologies, Inc.
// SPDX-License-Identifier: BUSL-1.1

use std::fmt;

use plonky2::field::extension::Extendable;
use plonky2::field::types::Field;
use plonky2::hash::hash_types::{HashOut, HashOutTarget, RichField};
use plonky2::iop::target::Target;

use crate::block_tx::{JUMP_STATE_SIZE, JumpState, JumpStateTarget};
use crate::eddsa::p3_schnorr_digest::P3_DIGEST_STATE_WIDTH;
use crate::types::approve_integrator::{
    APPROVE_INTEGRATOR_PUBLIC_INPUTS_LEN, ApproveIntegratorMessage, ApproveIntegratorMessageTarget,
};
use crate::types::change_pub_key::{
    CHANGE_PK_PUBLIC_INPUTS_LEN, ChangePubKeyMessage, ChangePubKeyMessageTarget,
};
use crate::types::config::Builder;
use crate::types::constants::{
    MAX_PRIORITY_OPERATIONS_PUB_DATA_BYTES_PER_TX, ON_CHAIN_OPERATIONS_PUB_DATA_BYTES_SIZE,
};
use crate::types::transfer::{TRANSFER_PUBLIC_INPUTS_LEN, TransferMessage, TransferMessageTarget};
use crate::uint::u8::{CircuitBuilderU8, U8Target};

#[derive(Clone)]
pub struct BlockTxChainWitness<F>
where
    F: Field + Extendable<5> + RichField,
{
    pub block_number: u64,
    pub created_at: i64,

    pub new_validium_root: HashOut<F>,
    pub new_state_root: HashOut<F>,
    pub new_delta_root: HashOut<F>,

    pub change_pub_key_message: ChangePubKeyMessage<F>,
    pub transfer_message: TransferMessage,
    pub approve_integrator_message: ApproveIntegratorMessage,

    pub on_chain_operations_count: u64,
    pub on_chain_operations_pub_data: Vec<[u8; ON_CHAIN_OPERATIONS_PUB_DATA_BYTES_SIZE]>,

    pub priority_operations_count: u64,
    pub priority_operations_pub_data: [u8; MAX_PRIORITY_OPERATIONS_PUB_DATA_BYTES_PER_TX],

    pub new_public_market_details_hash: HashOut<F>,

    pub jump: JumpState<F>,

    pub initial_state_root: HashOut<F>,
    pub initial_delta_root: HashOut<F>,

    pub signature_count: F, // Initial count given
    pub signature_digest_seed: [F; P3_DIGEST_STATE_WIDTH], // Initial seed
    pub signed_so_far: F,   // Running total
    pub signature_digest_state: [F; P3_DIGEST_STATE_WIDTH], // Running Poseidon2 sponge state for p3-schnorr

    pub ecdsa_signature_count: F, // Initial count given
    pub ecdsa_signature_digest_seed: [F; P3_DIGEST_STATE_WIDTH], // Initial seed
    pub ecdsa_signed_so_far: F,   // Running total
    pub ecdsa_signature_digest_state: [F; P3_DIGEST_STATE_WIDTH], // Running Poseidon2 sponge state for p3-schnorr
}

impl<F> fmt::Debug for BlockTxChainWitness<F>
where
    F: Field + Extendable<5> + RichField,
{
    fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut on_chain_pub_data = vec![];

        self.on_chain_operations_pub_data
            .iter()
            .for_each(|pub_data| {
                on_chain_pub_data.push(hex::encode(pub_data));
            });

        let priority_operations_pub_data = hex::encode(self.priority_operations_pub_data);

        fmt.debug_struct("BlockTxChainWitness<F>")
            .field("block_number", &self.block_number)
            .field("created_at", &self.created_at)
            .field("new_validium_root", &self.new_validium_root)
            .field("new_state_root", &self.new_state_root)
            .field("new_delta_root", &self.new_delta_root)
            .field("on_chain_operations_count", &self.on_chain_operations_count)
            .field("on_chain_operations_pub_data", &on_chain_pub_data)
            .field("priority_operations_count", &self.priority_operations_count)
            .field(
                "priority_operations_pub_data",
                &priority_operations_pub_data,
            )
            .field(
                "new_public_market_details_hash",
                &self.new_public_market_details_hash,
            )
            .field("change_pub_key_message", &self.change_pub_key_message)
            .field("transfer_message", &self.transfer_message)
            .field(
                "approve_integrator_message",
                &self.approve_integrator_message,
            )
            .finish()
    }
}

impl<F> BlockTxChainWitness<F>
where
    F: Field + Extendable<5> + RichField,
{
    /// Parse public inputs from proof into BlockTxChainWitness
    pub fn from_public_inputs(public_inputs: &[F], _: usize, _: usize) -> Self {
        let new_public_market_details_hash_index = 14;

        let change_pub_key_message_index = new_public_market_details_hash_index + 4;
        let transfer_message_index = change_pub_key_message_index + CHANGE_PK_PUBLIC_INPUTS_LEN;
        let approve_integrator_message_index = transfer_message_index + TRANSFER_PUBLIC_INPUTS_LEN;

        let on_chain_operations_count_index =
            approve_integrator_message_index + APPROVE_INTEGRATOR_PUBLIC_INPUTS_LEN;
        let on_chain_operations_pub_data_index = on_chain_operations_count_index + 1;

        let priority_operations_count_index =
            on_chain_operations_pub_data_index + ON_CHAIN_OPERATIONS_PUB_DATA_BYTES_SIZE;
        let priority_operations_pub_data = priority_operations_count_index + 1;

        let jump_index =
            priority_operations_pub_data + MAX_PRIORITY_OPERATIONS_PUB_DATA_BYTES_PER_TX;
        let jump_end_index = jump_index + JUMP_STATE_SIZE;
        let initial_state_root_index = jump_end_index;
        let initial_delta_root_index = initial_state_root_index + 4;
        let signature_digest_state_index = initial_delta_root_index + 4;
        let ecdsa_signature_digest_state_index =
            signature_digest_state_index + 2 * P3_DIGEST_STATE_WIDTH + 2;

        Self {
            block_number: public_inputs[0].to_canonical_u64(),
            created_at: public_inputs[1].to_canonical_u64() as i64,

            new_validium_root: HashOut::<F>::from([
                public_inputs[2],
                public_inputs[3],
                public_inputs[4],
                public_inputs[5],
            ]),
            new_state_root: HashOut::<F>::from([
                public_inputs[6],
                public_inputs[7],
                public_inputs[8],
                public_inputs[9],
            ]),
            new_delta_root: HashOut::<F>::from([
                public_inputs[10],
                public_inputs[11],
                public_inputs[12],
                public_inputs[13],
            ]),

            new_public_market_details_hash: HashOut::<F>::from_vec(
                public_inputs[new_public_market_details_hash_index..change_pub_key_message_index]
                    .to_vec(),
            ),

            change_pub_key_message: ChangePubKeyMessage::from_public_inputs(
                &public_inputs[change_pub_key_message_index..transfer_message_index],
            ),
            transfer_message: TransferMessage::from_public_inputs(
                &public_inputs[transfer_message_index..approve_integrator_message_index],
            ),
            approve_integrator_message: ApproveIntegratorMessage::from_public_inputs(
                &public_inputs[approve_integrator_message_index..on_chain_operations_count_index],
            ),

            // On chain ops pub data
            on_chain_operations_count: public_inputs[on_chain_operations_count_index]
                .to_canonical_u64(),
            on_chain_operations_pub_data: public_inputs
                [on_chain_operations_pub_data_index..priority_operations_count_index]
                .iter()
                .collect::<Vec<_>>()
                .chunks(ON_CHAIN_OPERATIONS_PUB_DATA_BYTES_SIZE)
                .map(|chunk| core::array::from_fn(|i| chunk[i].to_canonical_u64() as u8))
                .collect::<Vec<_>>(),

            // Priority ops pub data
            priority_operations_count: public_inputs[priority_operations_count_index]
                .to_canonical_u64(),
            priority_operations_pub_data: core::array::from_fn(|index| {
                public_inputs[priority_operations_pub_data + index].to_canonical_u64() as u8
            }),

            jump: JumpState::from_public_inputs(&public_inputs[jump_index..jump_end_index]),

            initial_state_root: HashOut::<F>::from([
                public_inputs[initial_state_root_index],
                public_inputs[initial_state_root_index + 1],
                public_inputs[initial_state_root_index + 2],
                public_inputs[initial_state_root_index + 3],
            ]),
            initial_delta_root: HashOut::<F>::from([
                public_inputs[initial_delta_root_index],
                public_inputs[initial_delta_root_index + 1],
                public_inputs[initial_delta_root_index + 2],
                public_inputs[initial_delta_root_index + 3],
            ]),

            signature_digest_state: core::array::from_fn(|index| {
                public_inputs[signature_digest_state_index + index]
            }),
            signature_count: public_inputs[signature_digest_state_index + P3_DIGEST_STATE_WIDTH],
            signed_so_far: public_inputs[signature_digest_state_index + P3_DIGEST_STATE_WIDTH + 1],
            signature_digest_seed: core::array::from_fn(|index| {
                public_inputs[signature_digest_state_index + P3_DIGEST_STATE_WIDTH + 2 + index]
            }),

            ecdsa_signature_digest_state: core::array::from_fn(|index| {
                public_inputs[ecdsa_signature_digest_state_index + index]
            }),
            ecdsa_signature_count: public_inputs
                [ecdsa_signature_digest_state_index + P3_DIGEST_STATE_WIDTH],
            ecdsa_signed_so_far: public_inputs
                [ecdsa_signature_digest_state_index + P3_DIGEST_STATE_WIDTH + 1],
            ecdsa_signature_digest_seed: core::array::from_fn(|index| {
                public_inputs
                    [ecdsa_signature_digest_state_index + P3_DIGEST_STATE_WIDTH + 2 + index]
            }),
        }
    }
}

#[serde_with::serde_as]
#[derive(Debug, serde::Serialize, serde::Deserialize)]
/// In circuit represantion of [`crate::block::BlockTxChainWitness`]
pub struct BlockTxChainWitnessTarget {
    pub block_number: Target,
    pub created_at: Target, // 48 bits

    pub new_validium_root: HashOutTarget,
    pub new_state_root: HashOutTarget,

    // Initialized in cyclic_base_proof with a block witness's old_delta_root,
    // but represents the new_delta_root of the previously executed cyclic group.
    pub new_delta_root: HashOutTarget,

    pub change_pub_key_message: ChangePubKeyMessageTarget,
    pub transfer_message: TransferMessageTarget,
    pub approve_integrator_message: ApproveIntegratorMessageTarget,

    pub on_chain_operations_count: Target,
    pub on_chain_operations_pub_data: Vec<[U8Target; ON_CHAIN_OPERATIONS_PUB_DATA_BYTES_SIZE]>,

    pub priority_operations_count: Target,
    #[serde_as(as = "[_; MAX_PRIORITY_OPERATIONS_PUB_DATA_BYTES_PER_TX]")]
    pub priority_operations_pub_data: [U8Target; MAX_PRIORITY_OPERATIONS_PUB_DATA_BYTES_PER_TX],

    pub new_public_market_details_hash: HashOutTarget,

    pub jump: JumpStateTarget,

    pub initial_state_root: HashOutTarget,
    pub initial_delta_root: HashOutTarget,

    pub signature_digest_state: [Target; P3_DIGEST_STATE_WIDTH],
    pub signature_count: Target,
    pub signed_so_far: Target,
    pub signature_digest_seed: [Target; P3_DIGEST_STATE_WIDTH],

    pub ecdsa_signature_digest_state: [Target; P3_DIGEST_STATE_WIDTH],
    pub ecdsa_signature_count: Target,
    pub ecdsa_signed_so_far: Target,
    pub ecdsa_signature_digest_seed: [Target; P3_DIGEST_STATE_WIDTH],
}

impl BlockTxChainWitnessTarget {
    pub fn new_public(builder: &mut Builder, on_chain_operations_limit: usize) -> Self {
        Self {
            block_number: builder.add_virtual_public_input(),
            created_at: builder.add_virtual_public_input(),
            new_validium_root: builder.add_virtual_hash_public_input(),
            new_state_root: builder.add_virtual_hash_public_input(),
            new_delta_root: builder.add_virtual_hash_public_input(),
            new_public_market_details_hash: builder.add_virtual_hash_public_input(),
            change_pub_key_message: ChangePubKeyMessageTarget::new_public(builder),
            transfer_message: TransferMessageTarget::new_public(builder),
            approve_integrator_message: ApproveIntegratorMessageTarget::new_public(builder),
            on_chain_operations_count: builder.add_virtual_public_input(),
            on_chain_operations_pub_data: (0..on_chain_operations_limit)
                .map(|_| {
                    builder
                        .add_virtual_public_u8_targets_unsafe(
                            ON_CHAIN_OPERATIONS_PUB_DATA_BYTES_SIZE,
                        )
                        .try_into()
                        .unwrap()
                })
                .collect(), // safe because it is connected to public witness from tx circuit which range-checked its output
            priority_operations_count: builder.add_virtual_public_input(),
            priority_operations_pub_data: builder
                .add_virtual_public_u8_targets_unsafe(MAX_PRIORITY_OPERATIONS_PUB_DATA_BYTES_PER_TX)
                .try_into()
                .unwrap(), // safe because it is connected to public witness from tx circuit which range-checked its output
            jump: JumpStateTarget::new_public(builder),
            initial_state_root: builder.add_virtual_hash_public_input(),
            initial_delta_root: builder.add_virtual_hash_public_input(),

            signature_digest_state: core::array::from_fn(|_| builder.add_virtual_public_input()),
            signature_count: builder.add_virtual_public_input(),
            signed_so_far: builder.add_virtual_public_input(),
            signature_digest_seed: core::array::from_fn(|_| builder.add_virtual_public_input()),

            ecdsa_signature_digest_state: core::array::from_fn(|_| {
                builder.add_virtual_public_input()
            }),
            ecdsa_signature_count: builder.add_virtual_public_input(),
            ecdsa_signed_so_far: builder.add_virtual_public_input(),
            ecdsa_signature_digest_seed: core::array::from_fn(|_| {
                builder.add_virtual_public_input()
            }),
        }
    }

    /// Similar to [`BlockTxChainWitness::from_public_inputs`], parses proof target.
    /// Returns the number of public inputs.
    /// Assumes _on_chain_operations_limit and _priority_ops_limit are 1.
    pub fn from_public_inputs(
        pis: &[Target],
        _on_chain_operations_limit: usize,
        _priority_ops_limit: usize,
    ) -> (Self, usize) {
        let new_public_market_details_hash_index = 14;

        let change_pub_key_message_index = new_public_market_details_hash_index + 4;
        let transfer_message_index = change_pub_key_message_index + CHANGE_PK_PUBLIC_INPUTS_LEN;
        let approve_integrator_message_index = transfer_message_index + TRANSFER_PUBLIC_INPUTS_LEN;

        let on_chain_operations_count_index =
            approve_integrator_message_index + APPROVE_INTEGRATOR_PUBLIC_INPUTS_LEN;
        let on_chain_operations_pub_data_index = on_chain_operations_count_index + 1;

        let priority_operations_count_index =
            on_chain_operations_pub_data_index + ON_CHAIN_OPERATIONS_PUB_DATA_BYTES_SIZE;
        let priority_operations_pub_data = priority_operations_count_index + 1;

        let jump_index =
            priority_operations_pub_data + MAX_PRIORITY_OPERATIONS_PUB_DATA_BYTES_PER_TX;
        let jump_end_index = jump_index + JUMP_STATE_SIZE;
        let initial_state_root_index = jump_end_index;
        let initial_delta_root_index = initial_state_root_index + 4;

        let signature_digest_state_index = initial_delta_root_index + 4;
        let signature_count_index = signature_digest_state_index + P3_DIGEST_STATE_WIDTH;
        let signed_so_far_index = signature_count_index + 1;
        let signature_digest_seed_index = signed_so_far_index + 1;

        let ecdsa_signature_digest_state_index =
            signature_digest_seed_index + P3_DIGEST_STATE_WIDTH;
        let ecdsa_signature_count_index =
            ecdsa_signature_digest_state_index + P3_DIGEST_STATE_WIDTH;
        let ecdsa_signed_so_far_index = ecdsa_signature_count_index + 1;
        let ecdsa_signature_digest_seed_index = ecdsa_signed_so_far_index + 1;

        let total_pis_size = ecdsa_signature_digest_seed_index + P3_DIGEST_STATE_WIDTH;

        assert!(
            pis.len() >= total_pis_size,
            "Expected {} public inputs, but got {}",
            total_pis_size,
            pis.len()
        );
        let pis: Vec<Target> = pis.iter().copied().take(total_pis_size).collect();

        (
            Self {
                block_number: pis[0],
                created_at: pis[1],
                new_validium_root: HashOutTarget {
                    elements: [pis[2], pis[3], pis[4], pis[5]],
                },
                new_state_root: HashOutTarget {
                    elements: [pis[6], pis[7], pis[8], pis[9]],
                },

                new_delta_root: HashOutTarget {
                    elements: [pis[10], pis[11], pis[12], pis[13]],
                },

                new_public_market_details_hash: HashOutTarget::from_vec(
                    pis[new_public_market_details_hash_index..change_pub_key_message_index]
                        .to_vec(),
                ),

                change_pub_key_message: ChangePubKeyMessageTarget::from_public_inputs(
                    &pis[change_pub_key_message_index..transfer_message_index],
                ),
                transfer_message: TransferMessageTarget::from_public_inputs(
                    &pis[transfer_message_index..approve_integrator_message_index],
                ),
                approve_integrator_message: ApproveIntegratorMessageTarget::from_public_inputs(
                    &pis[approve_integrator_message_index..on_chain_operations_count_index],
                ),

                on_chain_operations_count: pis[on_chain_operations_count_index],
                on_chain_operations_pub_data: pis
                    [on_chain_operations_pub_data_index..priority_operations_count_index]
                    .iter()
                    .collect::<Vec<_>>()
                    .chunks(ON_CHAIN_OPERATIONS_PUB_DATA_BYTES_SIZE)
                    .map(|chunk| core::array::from_fn(|i| U8Target(*chunk[i])))
                    .collect::<Vec<_>>(),

                priority_operations_count: pis[priority_operations_count_index],
                priority_operations_pub_data: core::array::from_fn(|i| {
                    U8Target(pis[priority_operations_pub_data + i])
                }),

                jump: JumpStateTarget::from_public_inputs(&pis[jump_index..jump_end_index]),

                initial_state_root: HashOutTarget {
                    elements: [
                        pis[initial_state_root_index],
                        pis[initial_state_root_index + 1],
                        pis[initial_state_root_index + 2],
                        pis[initial_state_root_index + 3],
                    ],
                },
                initial_delta_root: HashOutTarget {
                    elements: [
                        pis[initial_delta_root_index],
                        pis[initial_delta_root_index + 1],
                        pis[initial_delta_root_index + 2],
                        pis[initial_delta_root_index + 3],
                    ],
                },

                signature_digest_state: core::array::from_fn(|i| {
                    pis[signature_digest_state_index + i]
                }),
                signature_count: pis[signature_count_index],
                signed_so_far: pis[signed_so_far_index],
                signature_digest_seed: core::array::from_fn(|i| {
                    pis[signature_digest_seed_index + i]
                }),

                ecdsa_signature_digest_state: core::array::from_fn(|i| {
                    pis[ecdsa_signature_digest_state_index + i]
                }),
                ecdsa_signature_count: pis[ecdsa_signature_count_index],
                ecdsa_signed_so_far: pis[ecdsa_signed_so_far_index],
                ecdsa_signature_digest_seed: core::array::from_fn(|i| {
                    pis[ecdsa_signature_digest_seed_index + i]
                }),
            },
            total_pis_size,
        )
    }

    pub fn connect_block_witness(&self, builder: &mut Builder, other: &Self) {
        builder.connect(self.block_number, other.block_number);
        builder.connect(self.created_at, other.created_at);

        builder.connect_hashes(self.new_validium_root, other.new_validium_root);
        builder.connect_hashes(self.new_state_root, other.new_state_root);
        builder.connect_hashes(self.new_delta_root, other.new_delta_root);

        ChangePubKeyMessageTarget::connect(
            builder,
            &self.change_pub_key_message,
            &other.change_pub_key_message,
        );
        TransferMessageTarget::connect(builder, &self.transfer_message, &other.transfer_message);
        ApproveIntegratorMessageTarget::connect(
            builder,
            &self.approve_integrator_message,
            &other.approve_integrator_message,
        );

        builder.connect(
            self.on_chain_operations_count,
            other.on_chain_operations_count,
        );
        for (i, pub_data) in self.on_chain_operations_pub_data.iter().enumerate() {
            for (j, byte) in pub_data.iter().enumerate() {
                builder.connect_u8(*byte, other.on_chain_operations_pub_data[i][j]);
            }
        }

        builder.connect(
            self.priority_operations_count,
            other.priority_operations_count,
        );
        for (i, byte) in self.priority_operations_pub_data.iter().enumerate() {
            builder.connect_u8(*byte, other.priority_operations_pub_data[i]);
        }

        builder.connect_hashes(
            self.new_public_market_details_hash,
            other.new_public_market_details_hash,
        );

        JumpStateTarget::connect(builder, &self.jump, &other.jump);

        builder.connect_hashes(self.initial_state_root, other.initial_state_root);
        builder.connect_hashes(self.initial_delta_root, other.initial_delta_root);

        for (a, b) in self
            .signature_digest_state
            .iter()
            .zip(other.signature_digest_state.iter())
        {
            builder.connect(*a, *b);
        }

        builder.connect(self.signature_count, other.signature_count);
        builder.connect(self.signed_so_far, other.signed_so_far);

        for (a, b) in self
            .signature_digest_seed
            .iter()
            .zip(other.signature_digest_seed.iter())
        {
            builder.connect(*a, *b);
        }

        for (a, b) in self
            .ecdsa_signature_digest_state
            .iter()
            .zip(other.ecdsa_signature_digest_state.iter())
        {
            builder.connect(*a, *b);
        }

        builder.connect(self.ecdsa_signature_count, other.ecdsa_signature_count);
        builder.connect(self.ecdsa_signed_so_far, other.ecdsa_signed_so_far);

        for (a, b) in self
            .ecdsa_signature_digest_seed
            .iter()
            .zip(other.ecdsa_signature_digest_seed.iter())
        {
            builder.connect(*a, *b);
        }
    }
}
