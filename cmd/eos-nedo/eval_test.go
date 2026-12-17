//go:build !notrain && !wasm

package main

import (
	"bytes"
	"testing"
)

func TestRunEvalInvalidDevice(t *testing.T) {
	var stdout, stderr bytes.Buffer
	err := run([]string{"eval", "--model", "unused.mll", "--device", "bogus"}, &stdout, &stderr)
	if err == nil || !bytes.Contains([]byte(err.Error()), []byte("invalid --device")) || stdout.Len() != 0 {
		t.Fatalf("invalid eval device: output %q, error %v", stdout.String(), err)
	}
}
