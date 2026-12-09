package main

import (
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math/big"
	"slices"
	"sort"
	"strings"
	"sync"

	g "github.com/elliottech/poseidon_crypto/field/goldilocks"
	p2 "github.com/elliottech/poseidon_crypto/hash/poseidon2_goldilocks_plonky2"
	eth "github.com/ethereum/go-ethereum/common"
)

func AddBig(x *big.Int, y *big.Int) *big.Int {
	return new(big.Int).Add(x, y)
}

func MulBig(factor1 *big.Int, factor2 *big.Int) *big.Int {
	return new(big.Int).Mul(factor1, factor2)
}

func DivBig(a, b *big.Int) *big.Int {
	return new(big.Int).Div(a, b)
}

func uint56ToBytes(val int64) []byte {
	result := make([]byte, 7)
	for i := 0; i < 7; i++ {
		result[i] = byte(val & 0xFF)
		val >>= 8
	}
	return result
}

func bigToU32Limbs(bi *big.Int, numLimbs uint8) []uint32 {
	littleEndianBytes := bi.Bytes()
	slices.Reverse(littleEndianBytes)

	if len(littleEndianBytes)%4 != 0 {
		littleEndianBytes = append(littleEndianBytes, make([]byte, 4-len(littleEndianBytes)%4)...)
	}
	if len(littleEndianBytes) < int(numLimbs*4) {
		littleEndianBytes = append(littleEndianBytes, make([]byte, int(numLimbs*4)-len(littleEndianBytes))...)
	}

	littleEndianBytes = littleEndianBytes[:numLimbs*4]

	var limbs []uint32
	for i := 0; i < len(littleEndianBytes); i += 4 {
		limb := uint32(littleEndianBytes[i]) |
			uint32(littleEndianBytes[i+1])<<8 |
			uint32(littleEndianBytes[i+2])<<16 |
			uint32(littleEndianBytes[i+3])<<24
		limbs = append(limbs, limb)
	}
	return limbs
}

func abs(x int64) int64 {
	if x > 0 {
		return x
	}
	return -x
}

func accountMerkleProofFromBytes(proof [][]byte) (res [AccountTreeHeight]p2.NumericalHashOut, err error) {
	if len(proof) != AccountTreeHeight {
		return res, fmt.Errorf("invalid account size")
	}

	res = [AccountTreeHeight]p2.NumericalHashOut{}
	for i := uint8(0); i < AccountTreeHeight; i++ {
		proof, err := p2.HashOutFromLittleEndianBytes(proof[i])
		if err != nil {
			return res, fmt.Errorf("failed to parse proof err: %w", err)
		}
		res[i] = proof.ToUint64Array()
	}
	return res, nil
}

func marketMerkleProofFromBytes(proof [][]byte) (res [MarketTreeHeight]p2.NumericalHashOut, err error) {
	if len(proof) != MarketTreeHeight {
		return res, fmt.Errorf("invalid market proof size %d", len(proof))
	}

	for i := 0; i < MarketTreeHeight; i++ {
		proof, err := p2.HashOutFromLittleEndianBytes(proof[i])
		if err != nil {
			return res, fmt.Errorf("failed to parse proof err: %w", err)
		}
		res[i] = proof.ToUint64Array()
	}
	return res, nil
}

// nilMarketMerkleProof is the proof of any leaf of an empty market tree
func nilMarketMerkleProof() [MarketTreeHeight]p2.NumericalHashOut {
	proof, err := newMarketTree().GetProof(0)
	if err != nil {
		panic("failed to get empty market tree proof, err:" + err.Error())
	}
	res, err := marketMerkleProofFromBytes(proof)
	if err != nil {
		panic(err)
	}
	return res
}

func bytesToDeltas(blobVersion uint16, compressedPubdata []byte) (
	marketDeltas []*PubdataMarketDeltaWitness, deltas map[int64]*PubdataAccountWitness, err error,
) {
	pdd := NewPubdataDecoder(compressedPubdata)
	marketDeltas = make([]*PubdataMarketDeltaWitness, 0)
	if blobVersion >= BlobVersionMarketDeltas {
		marketDeltaCount := pdd.DecompressTarget()
		for i := uint64(0); i < marketDeltaCount; i++ {
			limb := pdd.DecompressTarget()
			pdd.DecompressTarget() // public market index, not part of the market pub data leaf
			marketDelta := &PubdataMarketDeltaWitness{
				MarketIndex: int16(limb & ((1 << MarketIndexBits) - 1)), // nolint:gosec
			}
			if blobVersion >= BlobVersionBinaryOptions {
				marketDelta.Status = uint8((limb >> MarketIndexBits) & ((1 << MarketSlotStatusBits) - 1)) // nolint:gosec
				marketDelta.Price = uint32(limb >> (MarketIndexBits + MarketSlotStatusBits))              // nolint:gosec
				marketDelta.SettlementCap = uint32(pdd.DecompressTarget())                                // nolint:gosec
				marketDelta.QuoteExtensionMultiplier = int64(pdd.DecompressTarget())                      // nolint:gosec
			} else {
				// v1 packs a 1-bit active flag above the market index, which is the Active status
				marketDelta.Status = uint8((limb >> MarketIndexBits) & 1) // nolint:gosec
			}
			marketDeltas = append(marketDeltas, marketDelta)
		}
	}
	deltas = make(map[int64]*PubdataAccountWitness)
	lastAccountIndex := int64(0)
	isFirstIteration := true
	for pdd.GetRemainingLength() > 1 { // if only one half-byte is remaining, from byte-> half-byte conversion
		accountDelta := EmptyPubdataAccountWitness(0)
		{
			diff := pdd.DecompressTarget()
			if diff == 0 && !isFirstIteration {
				return marketDeltas, deltas, nil
			}
			accountDelta.AccountIndex = lastAccountIndex + int64(diff) // nolint:gosec
			isFirstIteration = false
		}

		val := pdd.DecompressTarget()
		hasL1Address := (val & 1) == 1
		hasPublicPoolInfo := (val & 2) == 2
		accountDelta.AccountType = uint8(val >> 2) // nolint:gosec

		if hasL1Address {
			l1Address := make([]byte, 20)
			val := pdd.DecompressTarget()
			copy(l1Address[0:7], uint56ToBytes(int64(val))[0:7]) // nolint:gosec
			val = pdd.DecompressTarget()
			copy(l1Address[7:14], uint56ToBytes(int64(val))[0:7]) // nolint:gosec
			val = pdd.DecompressTarget()
			copy(l1Address[14:20], uint56ToBytes(int64(val))[0:6]) // nolint:gosec
			slices.Reverse(l1Address)
			accountDelta.L1Address = eth.Bytes2Hex(l1Address)
		}

		if hasPublicPoolInfo {
			val := pdd.DecompressTarget()
			operatorShareAmountNeg, totalShareAmountNeg := val&1, (val>>1)&1
			totalShareAmountAbs := pdd.DecompressTarget()
			operatorShareAmountAbs := pdd.DecompressTarget()
			accountDelta.PublicPoolInfo = &PubdataPublicPoolInfoWitness{
				TotalShares:    int64(totalShareAmountAbs),    // nolint:gosec
				OperatorShares: int64(operatorShareAmountAbs), // nolint:gosec
			}
			if totalShareAmountNeg == 1 {
				accountDelta.PublicPoolInfo.TotalShares *= -1
			}
			if operatorShareAmountNeg == 1 {
				accountDelta.PublicPoolInfo.OperatorShares *= -1
			}
		}
		{
			positionCount := pdd.DecompressTarget()
			for i := uint64(0); i < positionCount; i++ {
				marketIndex := pdd.DecompressTarget()
				fundingAbs := pdd.DecompressTarget()
				val := pdd.DecompressTarget()
				fundingCarryBits := (marketIndex >> 8)
				marketIndex &= (1 << 8) - 1
				fundingAbs |= fundingCarryBits << 60
				fundingNeg, posDeltaNeg, posDeltaAbs := val&1, (val>>1)&1, val>>2            // nolint:gosec
				accountDelta.Positions[uint8(marketIndex)] = &PubdataAccountPositionWitness{ // nolint:gosec
					Position:                 int64(posDeltaAbs), // nolint:gosec
					LastFundingRatePrefixSum: int64(fundingAbs),  // nolint:gosec
				}
				if posDeltaNeg == 1 {
					accountDelta.Positions[uint8(marketIndex)].Position *= -1 // nolint:gosec
				}
				if fundingNeg == 1 {
					accountDelta.Positions[uint8(marketIndex)].LastFundingRatePrefixSum *= -1 // nolint:gosec
				}
			}

			binaryOptionsPositionCount := uint64(0)
			if blobVersion >= BlobVersionBinaryOptions {
				binaryOptionsPositionCount = pdd.DecompressTarget()
			}
			for i := uint64(0); i < binaryOptionsPositionCount; i++ {
				marketIndex := int16(pdd.DecompressTarget()) // nolint:gosec
				val := pdd.DecompressTarget()
				sizeDeltaNeg, sizeDelta := val&1, int64(val>>1) // nolint:gosec
				if sizeDeltaNeg == 1 {
					sizeDelta *= -1
				}
				accountDelta.BinaryOptionsPositions[marketIndex] = sizeDelta
			}
		}
		{
			assetCount := pdd.DecompressTarget()
			for i := uint64(0); i < assetCount; i++ {
				limb1 := pdd.DecompressTarget()
				assetIndex, isNeg, balanceLimb1 := int16(limb1&((1<<AssetIndexBits)-1)), (limb1>>AssetIndexBits)&1 == 1, limb1>>(AssetIndexBits+1)
				balanceLimb2 := pdd.DecompressTarget()
				balanceDelta := new(big.Int).SetUint64(balanceLimb2)
				balanceDelta.Lsh(balanceDelta, 48).Or(balanceDelta, new(big.Int).SetUint64(balanceLimb1))
				if isNeg {
					balanceDelta.Neg(balanceDelta)
				}
				accountDelta.AggregatedBalances[assetIndex] = balanceDelta
			}
		}
		{
			shareCount := pdd.DecompressTarget()
			for i := uint64(0); i < shareCount; i++ {
				shareDeltaNegAndPublicPoolIndexDiff := pdd.DecompressTarget()
				shareDeltaNeg := shareDeltaNegAndPublicPoolIndexDiff & 1
				publicPoolIndexDiff := shareDeltaNegAndPublicPoolIndexDiff >> 1
				shareDeltaAbs := pdd.DecompressTarget()
				accountDelta.PublicPoolShares = append(accountDelta.PublicPoolShares, &PubdataPublicPoolShareWitness{
					PublicPoolIndex: MaxAccountIndex - int64(publicPoolIndexDiff), // nolint:gosec
					ShareAmount:     int64(shareDeltaAbs),                         // nolint:gosec
				})
				if shareDeltaNeg == 1 {
					accountDelta.PublicPoolShares[len(accountDelta.PublicPoolShares)-1].ShareAmount *= -1
				}
			}
			// Sort pool shares for pub data tree, as they can be unsorted in deltas and we construct from deltas.
			sort.Slice(accountDelta.PublicPoolShares, func(i, j int) bool {
				return accountDelta.PublicPoolShares[i].PublicPoolIndex < accountDelta.PublicPoolShares[j].PublicPoolIndex
			})
		}
		deltas[accountDelta.AccountIndex] = accountDelta
		lastAccountIndex = accountDelta.AccountIndex
	}

	return marketDeltas, deltas, nil
}

func readInt64WithSignBytes(data []byte, offset int) (val int64) {
	sign, offset := data[offset], offset+1
	absoluteValue := binary.BigEndian.Uint64(data[offset:])
	if sign > 0 {
		return -int64(absoluteValue) //nolint:gosec
	}
	return int64(absoluteValue) //nolint:gosec
}

func getBlobBytes(blobBytes string) (
	blobVersion uint16, markPriceBytes, fundingBytes, quoteMultiplierBytes, deltaPubDataBytes []byte, err error,
) {
	blobData, err := hex.DecodeString(strings.TrimPrefix(blobBytes, "0x"))
	if err != nil {
		return 0, nil, nil, nil, nil, err
	}
	if len(blobData) != BlobBytesSize {
		return 0, nil, nil, nil, nil, fmt.Errorf("invalid blob data size: %d", len(blobData))
	}
	pubData := make([]byte, 0, BlobFilledBytesSize)
	for i := 0; i < BlobBytesSize; i++ {
		if i%32 != 0 {
			pubData = append(pubData, blobData[i])
		}
	}
	markPriceOffset := BlobVersionByteSize + BlobReservedBytesSize
	fundingOffset := markPriceOffset + BlobMarkPricesByteSize
	quoteMultiplierOffset := fundingOffset + BlobFundingsByteSize
	deltaOffset := quoteMultiplierOffset + BlobQuoteMultipliersByteSize
	blobVersion = binary.BigEndian.Uint16(pubData[BlobVersionIndex:])
	markPriceBytes = pubData[markPriceOffset:fundingOffset]
	fundingBytes = pubData[fundingOffset:quoteMultiplierOffset]
	quoteMultiplierBytes = pubData[quoteMultiplierOffset:deltaOffset]
	deltaPubDataBytes = pubData[deltaOffset:]

	return blobVersion, markPriceBytes, fundingBytes, quoteMultiplierBytes, deltaPubDataBytes, nil
}

func initializeAccountPubDataTree(input *BlobDataInput) (SparseMerkleTree, error) {
	hasher := &Hasher{
		pool: sync.Pool{
			New: func() interface{} {
				return p2.NewPoseidon2()
			},
		},
	}
	accountPubDataTree, _ := NewSparseMerkleTree(hasher, AccountTreeHeight, NilHash)

	// If desert input contains account pub data leaves, initialize the tree with them. Otherwise
	// initialize with empty data for treasury and insurance fund operator.
	version := Version(0)
	accountPubDataSMTItems := make([]Item, 0)

	for _, leaf := range input.InitialAccountPubDataLeaves {
		accountPubDataSMTItems = append(accountPubDataSMTItems, Item{
			Key: uint64(leaf.AccountIndex), // nolint:gosec
			Val: getPubDataLeafHash(leaf),
		})
	}

	if err := accountPubDataTree.MultiSetWithVersion(accountPubDataSMTItems, version); err != nil {
		return nil, fmt.Errorf("accountPubDataTree.MultiSetWithVersion error: %w", err)
	}
	if _, err := accountPubDataTree.Commit(&version); err != nil {
		return nil, fmt.Errorf("accountPubDataTree.Commit error: %w", err)
	}

	return accountPubDataTree, nil
}

// getBinaryOptionsPositionWitnesses carries one entry per binary options market slot for the main account, the
// non empty ones with the published state of their market and its market pub data proof.
// Public pools cannot trade binary options, so only the main account carries them.
func getBinaryOptionsPositionWitnesses(
	mainAccount *PubdataAccountWitness,
	marketPubDatas map[int16]*PubdataMarketWitness,
	marketPubDataTree SparseMerkleTree,
) [DesertBinaryOptionsPositions]*PubdataBinaryOptionsPositionWitness {
	var witnesses [DesertBinaryOptionsPositions]*PubdataBinaryOptionsPositionWitness
	for i := range witnesses {
		marketIndex := MinBinaryOptionsMarketIndex + int16(i) // nolint:gosec
		witness := EmptyPubdataBinaryOptionsPositionWitness()
		witnesses[i] = witness

		witness.Size = mainAccount.BinaryOptionsPositions[marketIndex]
		if witness.Size == 0 {
			continue
		}
		if market, exists := marketPubDatas[marketIndex]; exists {
			witness.PubdataMarketWitness = *market
		}

		marketProof, err := marketPubDataTree.GetProof(uint64(marketIndex)) // nolint:gosec
		if err != nil {
			panic(fmt.Sprintf("failed to get market pub data proof for market %d: %v", marketIndex, err))
		}
		if witness.MarketPubDataMerkleProof, err = marketMerkleProofFromBytes(marketProof); err != nil {
			panic(err)
		}
	}
	return witnesses
}

func getUsdcBalanceForWitness(
	accounts [DesertWitnessAccounts]*PubdataAccountWitness,
	publicMarketDetails [PositionListSize]*PubdataMarketDetailWitness,
	binaryOptionsPositions [DesertBinaryOptionsPositions]*PubdataBinaryOptionsPositionWitness,
) *big.Int {
	mainAccount := accounts[0]

	usdcBalance, exists := mainAccount.AggregatedBalances[USDCAssetIndex]
	if !exists {
		usdcBalance = big.NewInt(0)
	}

	extendedCollateral := MulBig(usdcBalance, USDCToCollateralMultiplierBig)
	positionsTavComponent := getPositionsTavComponent(mainAccount.Positions, publicMarketDetails)
	binaryOptionsTavComponent := getBinaryOptionsPositionsTavComponent(binaryOptionsPositions)
	publicPoolsTavComponent := getPublicPoolsTavComponent(accounts, publicMarketDetails)

	mainAccountTav := AddBig(
		AddBig(AddBig(extendedCollateral, positionsTavComponent), binaryOptionsTavComponent), publicPoolsTavComponent,
	)

	fmt.Println("Extended Collateral", extendedCollateral)
	fmt.Println("Positions TAV Component", positionsTavComponent)
	fmt.Println("Binary Options Positions TAV Component", binaryOptionsTavComponent)
	fmt.Println("Public Pools TAV Component", publicPoolsTavComponent)
	fmt.Println("Main Account TAV (extended)", mainAccountTav)

	if mainAccountTav.Sign() < 0 {
		fmt.Println("Main Account TAV is negative, returning 0")
		return big.NewInt(0)
	}

	// If main account is public pool, return only operator's share of the TAV.
	if isPoolAccountType(mainAccount.AccountType) && mainAccount.PublicPoolInfo.TotalShares != 0 {
		totalShares := new(big.Int).SetInt64(mainAccount.PublicPoolInfo.TotalShares)
		operatorShares := new(big.Int).SetInt64(mainAccount.PublicPoolInfo.OperatorShares)
		mainAccountTav = DivBig(MulBig(mainAccountTav, operatorShares), totalShares)

		fmt.Println("Main Account is public pool. Proportioned TAV (extended)", mainAccountTav)
	}

	return DivBig(mainAccountTav, USDCToCollateralMultiplierBig)
}

func isPoolAccountType(accountType uint8) bool {
	return accountType == PublicPool || accountType == InsuranceFund || accountType == StakingPool
}

func getAssetBalanceForWitness(accounts [DesertWitnessAccounts]*PubdataAccountWitness, assetIndex int16) *big.Int {
	mainAccount := accounts[0]

	balance, exists := mainAccount.AggregatedBalances[assetIndex]
	if !exists {
		balance = big.NewInt(0)
	}

	for i, poolShare := range mainAccount.PublicPoolShares {
		poolAccount := accounts[i+1]
		if poolShare.ShareAmount == 0 || poolAccount.PublicPoolInfo.TotalShares == 0 {
			continue
		}
		poolBalance, exists := poolAccount.AggregatedBalances[assetIndex]
		if !exists || poolBalance.Sign() < 0 {
			continue
		}
		balance = AddBig(balance, DivBig(
			MulBig(poolBalance, big.NewInt(poolShare.ShareAmount)),
			big.NewInt(poolAccount.PublicPoolInfo.TotalShares),
		))
	}

	if balance.Sign() < 0 {
		return big.NewInt(0)
	}

	if isPoolAccountType(mainAccount.AccountType) && mainAccount.PublicPoolInfo.TotalShares != 0 {
		totalShares := big.NewInt(mainAccount.PublicPoolInfo.TotalShares)
		operatorShares := big.NewInt(mainAccount.PublicPoolInfo.OperatorShares)
		balance = DivBig(MulBig(balance, operatorShares), totalShares)
	}

	return balance
}

func getPositionsTavComponent(
	positions map[uint8]*PubdataAccountPositionWitness,
	publicMarketDetails [PositionListSize]*PubdataMarketDetailWitness,
) *big.Int {
	positionNotionalsSum, fundingsSum := big.NewInt(0), big.NewInt(0)
	for marketIndex, position := range positions {
		if position.Position == 0 && position.LastFundingRatePrefixSum == 0 {
			continue
		}

		markPrice := publicMarketDetails[marketIndex].MarkPrice
		fundingRatePrefixSum := publicMarketDetails[marketIndex].FundingRatePrefixSum
		quoteMultiplier := publicMarketDetails[marketIndex].QuoteMultiplier

		positionNotional := big.NewInt(abs(position.Position) * int64(markPrice) * int64(quoteMultiplier))
		if position.Position <= 0 {
			positionNotional.Neg(positionNotional)
		}
		positionNotionalsSum = AddBig(positionNotionalsSum, positionNotional)

		fundingDelta := MulBig(
			MulBig(big.NewInt(position.Position), big.NewInt(int64(quoteMultiplier))),
			big.NewInt(position.LastFundingRatePrefixSum-fundingRatePrefixSum),
		)
		fundingsSum = AddBig(fundingsSum, fundingDelta)
	}
	positionNotionalsSumExtended := MulBig(positionNotionalsSum, USDCToCollateralMultiplierBig)

	return AddBig(positionNotionalsSumExtended, fundingsSum)
}

// getBinaryOptionsPositionsTavComponent values binary options positions like settlement does, in extended
// collateral units: YES positions pay the published price per share, NO positions the settlement cap minus
// the price. Active markets publish their default price, in settlement markets their settlement price.
// Expired markets publish no price and cannot hold positions, they contribute nothing.
func getBinaryOptionsPositionsTavComponent(
	binaryOptionsPositions [DesertBinaryOptionsPositions]*PubdataBinaryOptionsPositionWitness,
) *big.Int {
	payoutsSum := big.NewInt(0)
	for i, position := range binaryOptionsPositions {
		if position.Size == 0 || position.Status == ExpiredMarketStatus {
			continue
		}
		if position.Price > position.SettlementCap {
			panic(fmt.Sprintf("market %d publishes price %d above settlement cap %d",
				MinBinaryOptionsMarketIndex+int16(i), position.Price, position.SettlementCap))
		}

		payoutPricePerShare := int64(position.Price)
		if position.Size < 0 {
			payoutPricePerShare = int64(position.SettlementCap - position.Price)
		}
		payout := MulBig(
			MulBig(big.NewInt(abs(position.Size)), big.NewInt(payoutPricePerShare)),
			big.NewInt(position.QuoteExtensionMultiplier),
		)
		payoutsSum = AddBig(payoutsSum, payout)
	}
	return payoutsSum
}

func getPublicPoolsTavComponent(
	accounts [DesertWitnessAccounts]*PubdataAccountWitness,
	publicMarketDetails [PositionListSize]*PubdataMarketDetailWitness,
) *big.Int {
	poolValuesSum := big.NewInt(0)
	for i, poolShare := range accounts[0].PublicPoolShares {
		poolAccount := accounts[i+1]

		shareAmount := poolShare.ShareAmount
		if shareAmount == 0 {
			continue
		}

		poolPositionsTavComponent := getPositionsTavComponent(poolAccount.Positions, publicMarketDetails)

		poolUsdcBalance := big.NewInt(0)
		if balance, exists := poolAccount.AggregatedBalances[USDCAssetIndex]; exists {
			poolUsdcBalance = balance
		}
		poolExtendedCollateral := MulBig(poolUsdcBalance, USDCToCollateralMultiplierBig)
		poolValue := AddBig(poolPositionsTavComponent, poolExtendedCollateral)
		if poolValue.Sign() < 0 {
			poolValue = big.NewInt(0)
		}

		var bigShareAmount *big.Int
		if poolAccount.PublicPoolInfo.TotalShares == 0 {
			bigShareAmount = big.NewInt(0)
		} else {
			bigShareAmount = DivBig(
				MulBig(poolValue, big.NewInt(shareAmount)),
				MulBig(big.NewInt(poolAccount.PublicPoolInfo.TotalShares), USDCToCollateralMultiplierBig),
			)
		}

		poolValuesSum = AddBig(poolValuesSum, MulBig(bigShareAmount, USDCToCollateralMultiplierBig))
	}
	return poolValuesSum
}

func allPublicMarketDetailsHash(allMarketsInfoBefore [PositionListSize]*PubdataMarketDetailWitness) p2.HashOut {
	emptyMarket := &PubdataMarketDetailWitness{
		MarkPrice:            0,
		FundingRatePrefixSum: 0,
		QuoteMultiplier:      0,
	}
	elements := make([]g.GoldilocksField, 0)
	for bucketStart := 0; bucketStart < PositionListSize+1; bucketStart += PositionBucketSize {
		bucketElements := make([]g.GoldilocksField, 0)
		for j := 0; j < PositionBucketSize; j++ {
			marketIdx := bucketStart + j
			marketInfo := emptyMarket
			if marketIdx < PositionListSize && allMarketsInfoBefore[marketIdx] != nil {
				marketInfo = allMarketsInfoBefore[marketIdx]
			}
			bucketElements = append(bucketElements, getPublicMarketDetailsHashParameters(marketInfo)...)
		}
		bucketHash := p2.HashNoPad(bucketElements)
		elements = append(elements, bucketHash[:]...)
	}
	return p2.HashNoPad(elements)
}

func getPublicMarketDetailsHashParameters(marketInfo *PubdataMarketDetailWitness) []g.GoldilocksField {
	fundingRatePrefixSum := uint64(abs(marketInfo.FundingRatePrefixSum))
	fundingRatePrefixSumSign := g.ZeroF()
	if marketInfo.FundingRatePrefixSum > 0 {
		fundingRatePrefixSumSign = g.OneF()
	} else if marketInfo.FundingRatePrefixSum < 0 {
		fundingRatePrefixSumSign = g.NegOneF()
	}

	return []g.GoldilocksField{
		g.GoldilocksField(fundingRatePrefixSum & 0xFFFF),
		g.GoldilocksField((fundingRatePrefixSum >> 16) & 0xFFFF),
		g.GoldilocksField((fundingRatePrefixSum >> 32) & 0xFFFF),
		g.GoldilocksField((fundingRatePrefixSum >> 48) & 0xFFFF),
		fundingRatePrefixSumSign,
		g.GoldilocksField(marketInfo.MarkPrice),
		g.GoldilocksField(marketInfo.QuoteMultiplier),
	}
}
