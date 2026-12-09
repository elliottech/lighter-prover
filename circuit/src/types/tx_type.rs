// Copyright (c) Elliot Technologies, Inc.
// SPDX-License-Identifier: BUSL-1.1

use plonky2::iop::target::{BoolTarget, Target};

use super::account::AccountTarget;
use super::config::Builder;
use super::constants::*;
use super::ecdsa_pub_key::EcdsaPubKeyTarget;
use crate::bool_utils::CircuitBuilderBoolUtils;
use crate::comparison::CircuitBuilderSubtractiveComparison;
use crate::eddsa::gadgets::base_field::{CircuitBuilderGFp5, QuinticExtensionTarget};
use crate::uint::u8::CircuitBuilderU8;

#[derive(Debug)]
pub struct TxTypeTargets {
    pub is_empty: BoolTarget,
    pub is_l1_deposit: BoolTarget,
    pub is_l1_change_pub_key: BoolTarget,
    pub is_l1_change_ecdsa_pub_key: BoolTarget,
    pub is_l1_create_market: BoolTarget,
    pub is_l1_update_market: BoolTarget,
    pub is_l1_cancel_all_orders: BoolTarget,
    pub is_l1_withdraw: BoolTarget,
    pub is_l1_create_order: BoolTarget,
    pub is_l1_burn_shares: BoolTarget,
    pub is_l1_register_asset: BoolTarget,
    pub is_l1_update_asset: BoolTarget,
    pub is_l1_set_system_config: BoolTarget,

    pub is_l2_change_pub_key: BoolTarget,
    pub is_l2_change_ecdsa_pub_key: BoolTarget,
    pub is_l2_create_sub_account: BoolTarget,
    pub is_l2_create_public_pool: BoolTarget,
    pub is_l2_update_public_pool: BoolTarget,
    pub is_l2_transfer: BoolTarget,
    pub is_l2_withdraw: BoolTarget,
    pub is_l2_create_order: BoolTarget,
    pub is_l2_cancel_order: BoolTarget,
    pub is_l2_cancel_all_orders: BoolTarget,
    pub is_l2_modify_order: BoolTarget,
    pub is_l2_mint_shares: BoolTarget,
    pub is_l2_burn_shares: BoolTarget,
    pub is_l2_update_leverage: BoolTarget,
    pub is_l2_create_grouped_orders: BoolTarget,
    pub is_l2_update_margin: BoolTarget,
    pub is_l2_create_staking_pool: BoolTarget,
    pub is_l2_stake_assets: BoolTarget,
    pub is_l2_unstake_assets: BoolTarget,
    pub is_l2_update_account_config: BoolTarget,
    pub is_l2_strategy_transfer: BoolTarget,
    pub is_l2_update_market_config: BoolTarget,
    pub is_l2_approve_integrator: BoolTarget,
    pub is_l2_update_account_asset_config: BoolTarget,
    pub is_l2_update_asset_config: BoolTarget,
    pub is_l2_create_market: BoolTarget,
    pub is_l2_settle_outcome: BoolTarget,
    pub is_l2_update_market: BoolTarget,
    pub is_l2_update_market_slot: BoolTarget,

    pub is_internal_claim_order: BoolTarget,
    pub is_internal_cancel_order: BoolTarget,
    pub is_internal_deleverage: BoolTarget,
    pub is_internal_exit_position: BoolTarget,
    pub is_internal_cancel_all_orders: BoolTarget,
    pub is_internal_liquidate_position: BoolTarget,
    pub is_internal_create_order: BoolTarget,
    pub is_internal_pending_unlock: BoolTarget,
    pub is_internal_transfer: BoolTarget,
    pub is_internal_liquidate_spot: BoolTarget,
    pub is_internal_settle_binary_options_position: BoolTarget,

    pub is_layer1: BoolTarget,
    pub is_layer2: BoolTarget,
    pub is_non_internal: BoolTarget, // Non-internal transactions (L1 and L2)
    pub is_sub_account_tx: BoolTarget, // Operations that second account has to be of type sub-account, public pool, or insurance fund operator
    pub is_dms_blocked_tx: BoolTarget, // Transactions that are blocked if dead man's switch needs to be triggered

    pub is_share_burn_tx: BoolTarget,
}

#[derive(Debug)]
pub struct TxTypeVerifyTargets {
    pub expired_at: Target,
    pub block_created_at: Target,
    pub nonce: Target,
    pub api_key_before_nonce: Target,
    pub skip_tx_nonce: Target,
    pub account_pk: QuinticExtensionTarget,
    /// True when the signing api key (or the key being installed by a change pubkey tx) is ECDSA.
    pub account_is_ecdsa: BoolTarget,
    pub account_ecdsa_pk: EcdsaPubKeyTarget,
    /// True for an L2 change pubkey tx that revokes the slot with the signature of the key currently in it. The
    /// account key above is then that key, not the one in the tx.
    pub revoke_with_old_key: BoolTarget,
    pub tx_hash: QuinticExtensionTarget,
    pub instruction_type: Target,

    // This object contains partial information to be verified here. Main account may be in the
    // second slot, so we select the main account data before passing it here.
    pub tx_sender_account_partial: AccountTarget,
    pub sub_account_index: Target,
}

impl TxTypeTargets {
    pub fn new(builder: &mut Builder, tx_type: Target) -> Self {
        let is_empty = builder.is_equal_constant(tx_type, TX_TYPE_EMPTY as u64);

        let is_l1_deposit = builder.is_equal_constant(tx_type, TX_TYPE_L1_DEPOSIT as u64);
        let is_l1_change_pub_key =
            builder.is_equal_constant(tx_type, TX_TYPE_L1_CHANGE_PUB_KEY as u64);
        let is_l1_change_ecdsa_pub_key =
            builder.is_equal_constant(tx_type, TX_TYPE_L1_CHANGE_ECDSA_PUB_KEY as u64);
        let is_l1_create_market =
            builder.is_equal_constant(tx_type, TX_TYPE_L1_CREATE_MARKET as u64);
        let is_l1_update_market =
            builder.is_equal_constant(tx_type, TX_TYPE_L1_UPDATE_MARKET as u64);
        let is_l1_cancel_all_orders =
            builder.is_equal_constant(tx_type, TX_TYPE_L1_CANCEL_ALL_ORDERS as u64);
        let is_l1_withdraw = builder.is_equal_constant(tx_type, TX_TYPE_L1_WITHDRAW as u64);
        let is_l1_create_order = builder.is_equal_constant(tx_type, TX_TYPE_L1_CREATE_ORDER as u64);
        let is_l1_burn_shares = builder.is_equal_constant(tx_type, TX_TYPE_L1_BURN_SHARES as u64);
        let is_l1_register_asset =
            builder.is_equal_constant(tx_type, TX_TYPE_L1_REGISTER_ASSET as u64);
        let is_l1_update_asset = builder.is_equal_constant(tx_type, TX_TYPE_L1_UPDATE_ASSET as u64);
        let is_l1_set_system_config =
            builder.is_equal_constant(tx_type, TX_TYPE_L1_SET_SYSTEM_CONFIG as u64);

        let is_l2_change_pub_key =
            builder.is_equal_constant(tx_type, TX_TYPE_L2_CHANGE_PUB_KEY as u64);
        let is_l2_change_ecdsa_pub_key =
            builder.is_equal_constant(tx_type, TX_TYPE_L2_CHANGE_ECDSA_PUB_KEY as u64);
        let is_l2_create_sub_account =
            builder.is_equal_constant(tx_type, TX_TYPE_L2_CREATE_SUB_ACCOUNT as u64);
        let is_l2_create_public_pool =
            builder.is_equal_constant(tx_type, TX_TYPE_L2_CREATE_PUBLIC_POOL as u64);
        let is_l2_update_public_pool =
            builder.is_equal_constant(tx_type, TX_TYPE_L2_UPDATE_PUBLIC_POOL as u64);
        let is_l2_transfer = builder.is_equal_constant(tx_type, TX_TYPE_L2_TRANSFER as u64);
        let is_l2_withdraw = builder.is_equal_constant(tx_type, TX_TYPE_L2_WITHDRAW as u64);
        let is_l2_create_order = builder.is_equal_constant(tx_type, TX_TYPE_L2_CREATE_ORDER as u64);
        let is_l2_cancel_order = builder.is_equal_constant(tx_type, TX_TYPE_L2_CANCEL_ORDER as u64);
        let is_l2_cancel_all_orders =
            builder.is_equal_constant(tx_type, TX_TYPE_L2_CANCEL_ALL_ORDERS as u64);
        let is_l2_modify_order = builder.is_equal_constant(tx_type, TX_TYPE_L2_MODIFY_ORDER as u64);
        let is_l2_mint_shares = builder.is_equal_constant(tx_type, TX_TYPE_L2_MINT_SHARES as u64);
        let is_l2_burn_shares = builder.is_equal_constant(tx_type, TX_TYPE_L2_BURN_SHARES as u64);
        let is_l2_update_leverage =
            builder.is_equal_constant(tx_type, TX_TYPE_L2_UPDATE_LEVERAGE as u64);
        let is_l2_create_grouped_orders =
            builder.is_equal_constant(tx_type, TX_TYPE_L2_CREATE_GROUPED_ORDERS as u64);
        let is_l2_update_margin =
            builder.is_equal_constant(tx_type, TX_TYPE_L2_UPDATE_MARGIN as u64);
        let is_l2_create_staking_pool =
            builder.is_equal_constant(tx_type, TX_TYPE_L2_CREATE_STAKING_POOL as u64);
        let is_l2_stake_assets = builder.is_equal_constant(tx_type, TX_TYPE_L2_STAKE_ASSETS as u64);
        let is_l2_unstake_assets =
            builder.is_equal_constant(tx_type, TX_TYPE_L2_UNSTAKE_ASSETS as u64);
        let is_l2_update_account_config =
            builder.is_equal_constant(tx_type, TX_TYPE_L2_UPDATE_ACCOUNT_CONFIG as u64);
        let is_l2_strategy_transfer =
            builder.is_equal_constant(tx_type, TX_TYPE_L2_STRATEGY_TRANSFER as u64);
        let is_l2_update_market_config =
            builder.is_equal_constant(tx_type, TX_TYPE_L2_UPDATE_MARKET_CONFIG as u64);
        let is_l2_approve_integrator =
            builder.is_equal_constant(tx_type, TX_TYPE_L2_APPROVE_INTEGRATOR as u64);
        let is_l2_update_account_asset_config =
            builder.is_equal_constant(tx_type, TX_TYPE_L2_UPDATE_ACCOUNT_ASSET_CONFIG as u64);
        let is_l2_update_asset_config =
            builder.is_equal_constant(tx_type, TX_TYPE_L2_UPDATE_ASSET_CONFIG as u64);
        let is_l2_create_market =
            builder.is_equal_constant(tx_type, TX_TYPE_L2_CREATE_MARKET as u64);
        let is_l2_settle_outcome =
            builder.is_equal_constant(tx_type, TX_TYPE_L2_SETTLE_OUTCOME as u64);
        let is_l2_update_market =
            builder.is_equal_constant(tx_type, TX_TYPE_L2_UPDATE_MARKET as u64);
        let is_l2_update_market_slot =
            builder.is_equal_constant(tx_type, TX_TYPE_L2_UPDATE_MARKET_SLOT as u64);

        let is_internal_claim_order =
            builder.is_equal_constant(tx_type, TX_TYPE_INTERNAL_CLAIM_ORDER as u64);
        let is_internal_cancel_order =
            builder.is_equal_constant(tx_type, TX_TYPE_INTERNAL_CANCEL_ORDER as u64);
        let is_internal_deleverage =
            builder.is_equal_constant(tx_type, TX_TYPE_INTERNAL_DELEVERAGE as u64);
        let is_internal_exit_position =
            builder.is_equal_constant(tx_type, TX_TYPE_INTERNAL_EXIT_POSITION as u64);
        let is_internal_cancel_all_orders =
            builder.is_equal_constant(tx_type, TX_TYPE_INTERNAL_CANCEL_ALL_ORDERS as u64);
        let is_internal_liquidate_position =
            builder.is_equal_constant(tx_type, TX_TYPE_INTERNAL_LIQUIDATE_POSITION as u64);
        let is_internal_create_order =
            builder.is_equal_constant(tx_type, TX_TYPE_INTERNAL_CREATE_ORDER as u64);
        let is_internal_pending_unlock =
            builder.is_equal_constant(tx_type, TX_TYPE_INTERNAL_PENDING_UNLOCK as u64);
        let is_internal_transfer =
            builder.is_equal_constant(tx_type, TX_TYPE_INTERNAL_INTEGRATOR_OPERATIONS as u64);
        let is_internal_liquidate_spot =
            builder.is_equal_constant(tx_type, TX_TYPE_INTERNAL_LIQUIDATE_SPOT as u64);
        let is_internal_settle_binary_options_position = builder.is_equal_constant(
            tx_type,
            TX_TYPE_INTERNAL_SETTLE_BINARY_OPTIONS_POSITION as u64,
        );

        // Using BoolTarget::new_unsafe is safe here because each target is guaranteed to be a boolean and
        // we are validating that their sum (valid_tx_type) is true(one). Because there are less than field order
        // elements, sum can not overflow.
        let is_valid_tx_type = BoolTarget::new_unsafe(builder.add_many(vec![
            is_empty.target,
            is_l1_deposit.target,
            is_l1_create_market.target,
            is_l1_update_market.target,
            is_l1_cancel_all_orders.target,
            is_l1_withdraw.target,
            is_l1_create_order.target,
            is_l1_change_pub_key.target,
            is_l1_change_ecdsa_pub_key.target,
            is_l1_burn_shares.target,
            is_l1_register_asset.target,
            is_l1_update_asset.target,
            is_l1_set_system_config.target,
            is_l2_change_pub_key.target,
            is_l2_change_ecdsa_pub_key.target,
            is_l2_create_sub_account.target,
            is_l2_create_public_pool.target,
            is_l2_update_public_pool.target,
            is_l2_transfer.target,
            is_l2_withdraw.target,
            is_l2_create_order.target,
            is_l2_cancel_order.target,
            is_l2_cancel_all_orders.target,
            is_l2_modify_order.target,
            is_l2_mint_shares.target,
            is_l2_burn_shares.target,
            is_l2_update_leverage.target,
            is_l2_create_grouped_orders.target,
            is_l2_update_margin.target,
            is_l2_create_staking_pool.target,
            is_l2_stake_assets.target,
            is_l2_unstake_assets.target,
            is_l2_update_account_config.target,
            is_l2_strategy_transfer.target,
            is_l2_update_market_config.target,
            is_l2_approve_integrator.target,
            is_l2_update_account_asset_config.target,
            is_l2_update_asset_config.target,
            is_l2_create_market.target,
            is_l2_settle_outcome.target,
            is_l2_update_market.target,
            is_l2_update_market_slot.target,
            is_internal_claim_order.target,
            is_internal_cancel_order.target,
            is_internal_deleverage.target,
            is_internal_exit_position.target,
            is_internal_cancel_all_orders.target,
            is_internal_liquidate_position.target,
            is_internal_create_order.target,
            is_internal_pending_unlock.target,
            is_internal_transfer.target,
            is_internal_liquidate_spot.target,
            is_internal_settle_binary_options_position.target,
        ]));
        builder.assert_true(is_valid_tx_type);

        let is_layer2 = BoolTarget::new_unsafe(builder.add_many(vec![
            is_l2_change_pub_key.target,
            is_l2_change_ecdsa_pub_key.target,
            is_l2_create_sub_account.target,
            is_l2_create_public_pool.target,
            is_l2_update_public_pool.target,
            is_l2_transfer.target,
            is_l2_withdraw.target,
            is_l2_create_order.target,
            is_l2_cancel_order.target,
            is_l2_cancel_all_orders.target,
            is_l2_modify_order.target,
            is_l2_mint_shares.target,
            is_l2_burn_shares.target,
            is_l2_update_leverage.target,
            is_l2_create_grouped_orders.target,
            is_l2_update_margin.target,
            is_l2_create_staking_pool.target,
            is_l2_stake_assets.target,
            is_l2_unstake_assets.target,
            is_l2_update_account_config.target,
            is_l2_strategy_transfer.target,
            is_l2_update_market_config.target,
            is_l2_approve_integrator.target,
            is_l2_update_account_asset_config.target,
            is_l2_update_asset_config.target,
            is_l2_create_market.target,
            is_l2_settle_outcome.target,
            is_l2_update_market.target,
            is_l2_update_market_slot.target,
        ]));

        let is_layer1 = BoolTarget::new_unsafe(builder.add_many(vec![
            is_l1_deposit.target,
            is_l1_create_market.target,
            is_l1_update_market.target,
            is_l1_cancel_all_orders.target,
            is_l1_withdraw.target,
            is_l1_create_order.target,
            is_l1_change_pub_key.target,
            is_l1_change_ecdsa_pub_key.target,
            is_l1_burn_shares.target,
            is_l1_register_asset.target,
            is_l1_update_asset.target,
            is_l1_set_system_config.target,
        ]));

        let is_non_internal =
            BoolTarget::new_unsafe(builder.add_many(vec![is_layer1.target, is_layer2.target]));

        let is_sub_account_tx = BoolTarget::new_unsafe(builder.add_many(vec![
            is_l2_create_sub_account.target,
            is_l2_create_public_pool.target,
            is_l2_create_staking_pool.target,
            is_l2_update_public_pool.target,
            is_l2_mint_shares.target,
            is_l2_burn_shares.target,
            is_l2_stake_assets.target,
            is_l2_unstake_assets.target,
            is_l1_burn_shares.target,
        ]));

        let is_dms_blocked_tx = BoolTarget::new_unsafe(builder.add_many(vec![
            is_l2_create_order.target,
            is_l2_modify_order.target,
            is_l2_create_grouped_orders.target,
        ]));

        let is_share_burn_tx = BoolTarget::new_unsafe(
            builder.add_many(vec![is_l1_burn_shares.target, is_l2_burn_shares.target]),
        );

        TxTypeTargets {
            is_empty,
            is_l1_deposit,
            is_l1_create_market,
            is_l1_update_market,
            is_l1_cancel_all_orders,
            is_l1_withdraw,
            is_l1_create_order,
            is_l1_change_pub_key,
            is_l1_change_ecdsa_pub_key,
            is_l1_burn_shares,
            is_l1_register_asset,
            is_l1_update_asset,
            is_l1_set_system_config,

            is_l2_change_pub_key,
            is_l2_change_ecdsa_pub_key,
            is_l2_create_sub_account,
            is_l2_create_public_pool,
            is_l2_update_public_pool,
            is_l2_transfer,
            is_l2_withdraw,
            is_l2_create_order,
            is_l2_cancel_order,
            is_l2_cancel_all_orders,
            is_l2_modify_order,
            is_l2_mint_shares,
            is_l2_burn_shares,
            is_l2_update_leverage,
            is_l2_create_grouped_orders,
            is_l2_update_margin,
            is_l2_create_staking_pool,
            is_l2_stake_assets,
            is_l2_unstake_assets,
            is_l2_update_account_config,
            is_l2_strategy_transfer,
            is_l2_update_market_config,
            is_l2_approve_integrator,
            is_l2_update_account_asset_config,
            is_l2_update_asset_config,
            is_l2_create_market,
            is_l2_settle_outcome,
            is_l2_update_market,
            is_l2_update_market_slot,

            is_internal_claim_order,
            is_internal_cancel_order,
            is_internal_deleverage,
            is_internal_exit_position,
            is_internal_cancel_all_orders,
            is_internal_liquidate_position,
            is_internal_create_order,
            is_internal_pending_unlock,
            is_internal_transfer,
            is_internal_liquidate_spot,
            is_internal_settle_binary_options_position,

            is_layer1,
            is_layer2,
            is_non_internal,
            is_sub_account_tx,
            is_dms_blocked_tx,
            is_share_burn_tx,
        }
    }

    /// Returns `signature_check`: true iff this tx carries a signature.
    /// False for L2 change-pubkey with an empty new pubkey.
    pub fn verify(&self, builder: &mut Builder, verify_inputs: &TxTypeVerifyTargets) -> BoolTarget {
        let signature_check = self.verify_l2_tx(builder, verify_inputs);

        // For L1 and L2 transactions, next instruction should be EXECUTE_TRANSACTION.
        // Internal transactions are validated in their corresponding validation functions.
        let execute_transaction_instruction = builder.constant_u8(EXECUTE_TRANSACTION).0;
        builder.conditional_assert_eq(
            self.is_non_internal,
            verify_inputs.instruction_type,
            execute_transaction_instruction,
        );

        // For transactions that performs actions on sub-accounts, the second account index must be a valid sub-account index.
        // Since this check is performed here, the individual transaction circuits do not need to perform it again.
        let min_sub_account_index = builder.constant_i64(MIN_SUB_ACCOUNT_INDEX);
        builder.conditional_assert_lte(
            self.is_sub_account_tx,
            min_sub_account_index,
            verify_inputs.sub_account_index,
            ACCOUNT_INDEX_BITS,
        );

        signature_check
    }

    pub fn verify_l2_tx(
        &self,
        builder: &mut Builder,
        verify_inputs: &TxTypeVerifyTargets,
    ) -> BoolTarget {
        // Verify set transaction expiry.
        builder.register_range_check(verify_inputs.expired_at, TIMESTAMP_BITS);
        builder.conditional_assert_lt(
            self.is_layer2,
            verify_inputs.block_created_at,
            verify_inputs.expired_at,
            TIMESTAMP_BITS,
        );

        // Verify api key nonce.
        let is_nonce_jump = BoolTarget::new_unsafe(verify_inputs.skip_tx_nonce);
        let enforce_nonce_eq = builder.and_not(self.is_layer2, is_nonce_jump);
        builder.conditional_assert_eq(
            enforce_nonce_eq,
            verify_inputs.nonce,
            verify_inputs.api_key_before_nonce,
        );
        let enforce_nonce_lte = builder.and(self.is_layer2, is_nonce_jump);
        builder.conditional_assert_lte(
            enforce_nonce_lte,
            verify_inputs.api_key_before_nonce,
            verify_inputs.nonce,
            NONCE_BITS,
        );
        let max_skip_nonce_cap = builder.constant_i64(MAX_SKIP_NONCE_CAP);
        builder.conditional_assert_lte(
            enforce_nonce_lte,
            verify_inputs.nonce,
            max_skip_nonce_cap,
            NONCE_BITS,
        );

        // Do not allow empty public keys when executing L2 transactions except for L2 change pubkey
        // transactions signed with the key in the tx. The key that must be present depends on the
        // api key's signing scheme.
        let is_change_pub_key =
            builder.or(self.is_l2_change_pub_key, self.is_l2_change_ecdsa_pub_key);
        let is_signed_with_new_pk =
            builder.and_not(is_change_pub_key, verify_inputs.revoke_with_old_key);
        let pk_check = builder.and_not(self.is_layer2, is_signed_with_new_pk);
        let is_schnorr_pk_zero = builder.is_zero_quintic_ext(verify_inputs.account_pk);
        let is_ecdsa_pk_zero = verify_inputs.account_ecdsa_pk.is_zero(builder);
        let is_pk_zero = builder.select_bool(
            verify_inputs.account_is_ecdsa,
            is_ecdsa_pk_zero,
            is_schnorr_pk_zero,
        );
        builder.conditional_assert_false(pk_check, is_pk_zero);

        // Verify transactions signature except for L2 change pubkey with empty new pubkey.
        let no_signature_check = builder.and(is_signed_with_new_pk, is_pk_zero);
        let signature_check = builder.and_not(self.is_layer2, no_signature_check);

        // If dead man's switch is supposed to be triggered for transaction initiator,
        // do not allow user to sending dms blocked transactions.
        // Protocol needs to queue internal cancel all transaction to clear the dead man's switch.
        let should_dms_be_triggered = verify_inputs
            .tx_sender_account_partial
            .should_dms_be_triggered(builder, verify_inputs.block_created_at);
        builder.conditional_assert_false(self.is_dms_blocked_tx, should_dms_be_triggered);

        // If transaction initiator is the treasury, transfer, withdraw, order and staking pool related transactions are allowed.
        let is_treasury = builder.is_equal_constant(
            verify_inputs.tx_sender_account_partial.account_index,
            TREASURY_ACCOUNT_INDEX as u64,
        );
        let is_valid_treasury_tx = builder.multi_or(&[
            self.is_l2_transfer,
            self.is_l2_withdraw,
            self.is_l2_create_order,
            self.is_l2_cancel_order,
            self.is_l2_cancel_all_orders,
            self.is_l2_modify_order,
            self.is_l2_create_staking_pool,
            self.is_l2_stake_assets,
            self.is_l2_unstake_assets,
            self.is_l2_create_sub_account,
        ]);
        let check_treasury_tx = builder.and(is_treasury, self.is_layer2);
        builder.conditional_assert_true(check_treasury_tx, is_valid_treasury_tx);

        // If transaction initiator is a treasury sub account, only l2 transfer to the treasury account is allowed.
        let is_treasury_sub_account = builder.is_equal_constant(
            verify_inputs.tx_sender_account_partial.account_type,
            TREASURY_SUB_ACCOUNT_TYPE as u64,
        );
        let is_valid_treasury_sub_account_tx = builder.multi_or(&[self.is_l2_transfer]);
        let check_treasury_sub_account_tx = builder.and(is_treasury_sub_account, self.is_layer2);
        builder.conditional_assert_true(
            check_treasury_sub_account_tx,
            is_valid_treasury_sub_account_tx,
        );

        // If sender is a staking pool, no L2 transactions are allowed.
        let is_staking_pool = builder.is_equal_constant(
            verify_inputs.tx_sender_account_partial.account_type,
            LIGHTER_STAKING_POOL_ACCOUNT_TYPE as u64,
        );
        let is_staking_pool_tx = builder.and(is_staking_pool, self.is_layer2);
        builder.assert_false(is_staking_pool_tx);

        // If sender is the insurance fund operator, only public pool related transactions,
        // transfers, withdrawals, config updates and market lifecycle transactions are allowed.
        let is_insurance_fund_operator = builder.is_equal_constant(
            verify_inputs.tx_sender_account_partial.account_index,
            INSURANCE_FUND_OPERATOR_ACCOUNT_INDEX as u64,
        );
        let is_valid_insurance_fund_operator_tx = builder.multi_or(&[
            self.is_l2_transfer,
            self.is_l2_withdraw,
            self.is_l2_burn_shares,
            self.is_l2_mint_shares,
            self.is_l2_create_public_pool,
            self.is_l2_update_public_pool,
            self.is_l2_update_market_config,
            self.is_l2_update_asset_config,
            self.is_l2_update_market_slot,
            self.is_l2_create_market,
            self.is_l2_settle_outcome,
            self.is_l2_update_market,
        ]);
        let check_insurance_fund_operator_tx =
            builder.and(is_insurance_fund_operator, self.is_layer2);
        builder.conditional_assert_true(
            check_insurance_fund_operator_tx,
            is_valid_insurance_fund_operator_tx,
        );

        // Reserved system account is not registered yet, no L2 transactions are allowed.
        let is_reserved_system_account = builder.is_equal_constant(
            verify_inputs.tx_sender_account_partial.account_index,
            RESERVED_SYSTEM_ACCOUNT_INDEX as u64,
        );
        let is_reserved_system_account_tx = builder.and(is_reserved_system_account, self.is_layer2);
        builder.assert_false(is_reserved_system_account_tx);

        // For sub-accounts, sub-account creation transactions are not allowed.
        let is_sub_account = builder.is_equal_constant(
            verify_inputs.tx_sender_account_partial.account_type,
            SUB_ACCOUNT_TYPE as u64,
        );
        let is_valid_sub_account_tx = builder.multi_or(&[
            self.is_l2_change_pub_key,
            self.is_l2_change_ecdsa_pub_key,
            self.is_l2_transfer,
            self.is_l2_withdraw,
            self.is_l2_create_order,
            self.is_l2_cancel_order,
            self.is_l2_cancel_all_orders,
            self.is_l2_modify_order,
            self.is_l2_burn_shares,
            self.is_l2_mint_shares,
            self.is_l2_update_leverage,
            self.is_l2_create_grouped_orders,
            self.is_l2_update_margin,
            self.is_l2_stake_assets,
            self.is_l2_unstake_assets,
            self.is_l2_update_account_config,
            self.is_l2_approve_integrator,
            self.is_l2_update_account_asset_config,
            self.is_l2_create_market,
            self.is_l2_settle_outcome,
            self.is_l2_update_market,
        ]);
        let check_sub_account_tx = builder.and(is_sub_account, self.is_layer2);
        builder.conditional_assert_true(check_sub_account_tx, is_valid_sub_account_tx);

        // For public pools and insurance funds, only position and api key management transactions are allowed. Also insurance fund can force access amount of shares from the pool.
        // Note that public pool and insurance fund accounts currently do not support isolated margin.
        let is_public_pool = builder.is_equal_constant(
            verify_inputs.tx_sender_account_partial.account_type,
            PUBLIC_POOL_ACCOUNT_TYPE as u64,
        );
        let is_insurance_fund = builder.is_equal_constant(
            verify_inputs.tx_sender_account_partial.account_type,
            INSURANCE_FUND_ACCOUNT_TYPE as u64,
        );
        let is_pool_account = builder.or(is_public_pool, is_insurance_fund);
        let is_frozen_status = builder.is_equal_constant(
            verify_inputs
                .tx_sender_account_partial
                .public_pool_info
                .status,
            FROZEN_PUBLIC_POOL as u64,
        );
        let is_frozen_pool = builder.and(is_pool_account, is_frozen_status); // Status == 1, is frozen
        let is_active_pool = builder.and_not(is_pool_account, is_frozen_status); // Status == 0, is active
        let is_valid_active_pool_tx = builder.multi_or(&[
            self.is_l2_change_pub_key,
            self.is_l2_change_ecdsa_pub_key,
            self.is_l2_create_order,
            self.is_l2_cancel_order,
            self.is_l2_cancel_all_orders,
            self.is_l2_modify_order,
            self.is_l2_update_leverage,
            self.is_l2_create_grouped_orders,
            self.is_l2_strategy_transfer,
        ]);
        let is_valid_frozen_pool_tx = builder.multi_or(&[
            self.is_l2_transfer,
            self.is_l2_change_pub_key,
            self.is_l2_change_ecdsa_pub_key,
        ]);

        let check_active_pool_tx = builder.and(is_active_pool, self.is_layer2);
        builder.conditional_assert_true(check_active_pool_tx, is_valid_active_pool_tx);
        let check_frozen_pool_tx = builder.and(is_frozen_pool, self.is_layer2);
        builder.conditional_assert_true(check_frozen_pool_tx, is_valid_frozen_pool_tx);

        signature_check
    }
}
