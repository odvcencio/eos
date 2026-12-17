//go:build notrain || wasm

package main

import (
	"fmt"
	"io"
)

func runTrain(args []string, stdout, stderr io.Writer) error {
	return fmt.Errorf("eos-nedo train/eval is disabled in wasm/notrain builds")
}

func runEval(args []string, stdout, stderr io.Writer) error {
	return fmt.Errorf("eos-nedo train/eval is disabled in wasm/notrain builds")
}
