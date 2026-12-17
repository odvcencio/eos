//go:build noscience

package main

import "fmt"

const verifyPhysicsUsage = "eos verify-physics [--json]"

func runVerifyPhysics(args []string) error {
	return fmt.Errorf("physics verification omitted: this binary was built with -tags noscience")
}
