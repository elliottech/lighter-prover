package solidity

import (
	"bytes"
	"fmt"
	"io"
	"regexp"

	plonk_bls12381 "github.com/consensys/gnark/backend/plonk/bls12-381"
)

// A call to an address without code succeeds and returns no data. On a chain without the
// EIP-2537 precompiles gnark's verifier would then read the call's input buffer as its result,
// so each call must also return the full output.
var precompileCalls = []struct {
	name       string
	outputSize string
	numCalls   int
	pattern    *regexp.Regexp
}{
	{"BLS12_MSM_G1", "0x80", 4, precompileCallPattern("BLS12_MSM_G1", "0x80")},
	{"BLS12_PAIR", "0x20", 1, precompileCallPattern("BLS12_PAIR", "0x20")},
}

func precompileCallPattern(name string, outputSize string) *regexp.Regexp {
	return regexp.MustCompile(
		`(l_success := staticcall\(gas\(\), ` + name + `, [^\n]*, ` + outputSize + `\)\n\s*)if iszero\(l_success\) ?\{`,
	)
}

const contractDeclaration = "contract PlonkVerifier {\n"

// Called by the proxy on deployment and on every change of its target.
const upgradableFunctions = `  function initialize(bytes calldata) external {}

  /// @notice Verifier contract upgrade. Can be external because Proxy contract intercepts illegal calls of this function.
  /// @param upgradeParameters Encoded representation of upgrade parameters
  function upgrade(bytes calldata upgradeParameters) external {}
`

// Writes the Solidity verifier of `vk`, with a returned data size check on every EIP-2537 call.
// `upgradable` adds the functions a verifier needs to be the target of a proxy.
func ExportVerifier(vk *plonk_bls12381.VerifyingKey, upgradable bool, w io.Writer) error {
	var buf bytes.Buffer
	if err := vk.ExportSolidity(&buf); err != nil {
		return err
	}

	contract := buf.Bytes()
	for _, call := range precompileCalls {
		numCalls := len(call.pattern.FindAll(contract, -1))
		if numCalls != call.numCalls {
			return fmt.Errorf("expected %d %s calls in the verifier template, found %d", call.numCalls, call.name, numCalls)
		}
		contract = call.pattern.ReplaceAll(
			contract,
			[]byte("${1}if or(iszero(l_success), iszero(eq(returndatasize(), "+call.outputSize+"))) {"),
		)
	}

	if upgradable {
		if bytes.Count(contract, []byte(contractDeclaration)) != 1 {
			return fmt.Errorf("expected one contract declaration in the verifier template")
		}
		contract = bytes.Replace(contract, []byte(contractDeclaration), []byte(contractDeclaration+upgradableFunctions), 1)
	}

	_, err := w.Write(contract)
	return err
}
