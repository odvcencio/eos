package nedo_test

import (
	"testing"

	"m31labs.dev/eos/runtime/nedo"
)

// Measure the full self-contact path on a fixed, resting grid. Disable gravity
// and the learned optimizer so contact search costs are visible on their own.
func BenchmarkClothSelfContact(b *testing.B) {
	mesh, err := buildGridCloth(24, 24, 1.6, 1.6, 1, true, false)
	if err != nil {
		b.Fatal(err)
	}
	mat := nedo.DefaultClothMaterial()
	mat.EnableSelfContact = true
	mat.Gravity = [3]float32{}
	sim, err := nedo.NewClothSim(mesh, mat, nil)
	if err != nil {
		b.Fatal(err)
	}
	sim.Step(1.0/60, 1, 1, nil)
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		copy(sim.Positions, mesh.RestPositions)
		clear(sim.Velocities)
		clear(sim.PrevVelocities)
		sim.Step(1.0/60, 1, 1, nil)
	}
}

// Include the swept triangle projection even when no correction is needed.
func BenchmarkSweptClothStep(b *testing.B) {
	mesh, err := buildGridCloth(24, 24, 1.6, 1.6, 1, true, false)
	if err != nil {
		b.Fatal(err)
	}
	mat := nedo.DefaultClothMaterial()
	mat.Gravity = [3]float32{}
	mat.SelfContactRadius = .005
	sim, err := nedo.NewClothSim(mesh, mat, nil)
	if err != nil {
		b.Fatal(err)
	}
	sim.Step(1.0/60, 1, 1, nil)
	b.ReportAllocs()
	for b.Loop() {
		copy(sim.Positions, mesh.RestPositions)
		clear(sim.Velocities)
		clear(sim.PrevVelocities)
		sim.Step(1.0/60, 1, 1, nil)
	}
}
