package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"time"

	"m31labs.dev/eos/runtime/backends/cuda"
	"m31labs.dev/eos/runtime/nedo"
)

type simulationMesh struct {
	Positions []float32 `json:"positions"`
	Triangles []uint32  `json:"triangles"`
	Tets      []uint32  `json:"tets"`
	Pinned    []bool    `json:"pinned"`
}

func loadSimulationMesh(file string, side int) (simulationMesh, error) {
	var m simulationMesh
	if file != "" {
		raw, err := os.ReadFile(file)
		if err != nil {
			return m, err
		}
		dec := json.NewDecoder(bytes.NewReader(raw))
		dec.DisallowUnknownFields()
		if err := dec.Decode(&m); err != nil {
			return m, err
		}
		if dec.Decode(new(any)) != io.EOF {
			return m, errors.New("simulate: trailing mesh data")
		}
		if (len(m.Triangles) == 0) == (len(m.Tets) == 0) {
			return m, errors.New("simulate: supply triangles or tets, exclusively")
		}
		return m, nil
	}
	if side < 2 || side > 1024 {
		return m, errors.New("simulate: --side must be between 2 and 1024")
	}
	// Vertical square cloth with both upper corners anchored.
	m.Positions = make([]float32, 3*side*side)
	m.Pinned = make([]bool, side*side)
	m.Pinned[0], m.Pinned[side-1] = true, true
	m.Triangles = make([]uint32, 0, 6*(side-1)*(side-1))
	for i := range side * side {
		row, col := i/side, i%side
		m.Positions[3*i] = float32(col)/float32(side-1) - 0.5
		m.Positions[3*i+1] = 1.2 - float32(row)/float32(side-1)
		if row+1 < side && col+1 < side {
			a, b := uint32(i), uint32(i+side)
			m.Triangles = append(m.Triangles, a, b, a+1, a+1, b, b+1)
		}
	}
	return m, nil
}

func (m simulationMesh) sim(weights *nedo.Weights) (*nedo.DeformableSim, error) {
	if len(m.Tets) > 0 {
		mesh, err := nedo.NewTetMesh(m.Positions, m.Tets, m.Pinned)
		if err != nil {
			return nil, err
		}
		return nedo.NewTetSim(mesh, nedo.DefaultTetMaterial(), weights)
	}
	mesh, err := nedo.NewClothMesh(m.Positions, m.Triangles, m.Pinned)
	if err != nil {
		return nil, err
	}
	return nedo.NewClothSim(mesh, nedo.DefaultClothMaterial(), weights)
}

type simulationReport struct {
	Device               string         `json:"device"`
	LatentDim            int            `json:"latent_dim"`
	Vertices             int            `json:"vertices"`
	Steps                int            `json:"steps"`
	Warmup               int            `json:"warmup_steps"`
	DT                   float32        `json:"dt"`
	MeanStepMS           float64        `json:"mean_step_ms"`
	Last                 nedo.StepStats `json:"last_step"`
	PositionDigest       string         `json:"positions_sha256"`
	SelfContact          bool           `json:"self_contact,omitempty"`
	MeshCUDASubsteps     uint64         `json:"mesh_cuda_substeps,omitempty"`
	MeshFallbackSubsteps uint64         `json:"mesh_fallback_substeps,omitempty"`
	Positions            []float32      `json:"positions,omitempty"`
}

func runSimulate(args []string, stdout, stderr io.Writer) (err error) {
	fs := flag.NewFlagSet("simulate", flag.ContinueOnError)
	fs.SetOutput(stderr)
	model := fs.String("model", "", "NeDO .mll or .safetensors checkpoint")
	config := fs.String("config", "", "optional config.json for safetensors")
	device := fs.String("device", "cpu", "cpu or cuda (requires CUDA when selected)")
	file := fs.String("mesh", "", "JSON with flat positions, triangles or tets, and optional pinned mask")
	colliderPath := fs.String("colliders", "", "JSON array of analytical plane, sphere, capsule or box colliders")
	side := fs.Int("side", 32, "vertices per side of the built-in cloth")
	steps := fs.Int("steps", 10, "number of timed steps")
	warmup := fs.Int("warmup", 1, "additional untimed steps before measuring")
	iterations := fs.Int("iterations", 4, "solver iterations per substep")
	substeps := fs.Int("substeps", 1, "substeps per step")
	dt := fs.Float64("dt", 1.0/60, "seconds per step")
	positions := fs.Bool("positions", false, "include final positions in the JSON report")
	selfContact := fs.Bool("self-contact", false, "enable mesh self-contact for cloth")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 0 || *model == "" || (*device != "cpu" && *device != "cuda") {
		return errors.New("usage: eos-nedo simulate --model <path> [--device cpu|cuda] [--mesh file | --side N] [--colliders file] [--self-contact]")
	}
	if *file != "" {
		conflict := false
		fs.Visit(func(f *flag.Flag) {
			if f.Name == "side" {
				conflict = true
			}
		})
		if conflict {
			return errors.New("simulate: --side and --mesh are mutually exclusive")
		}
	}
	h := float32(*dt) / float32(*substeps)
	if *steps < 1 || *warmup < 0 || *iterations < 1 || *substeps < 1 || !(h > 0) || math.IsInf(float64(h), 0) || math.IsInf(float64(1/h/h), 0) || *dt > math.MaxFloat32 {
		return errors.New("simulate: expected positive step counts and finite positive dt, with nonnegative warmup")
	}
	mesh, err := loadSimulationMesh(*file, *side)
	if err != nil {
		return err
	}
	if *selfContact && len(mesh.Tets) > 0 {
		return errors.New("simulate: --self-contact is supported only for cloth")
	}
	colliders, err := loadColliders(*colliderPath)
	if err != nil {
		return fmt.Errorf("simulate: colliders: %w", err)
	}
	weights, err := loadModelAuto(*model, *config)
	if err != nil {
		return err
	}
	s, err := mesh.sim(weights)
	if err != nil {
		return err
	}
	if *selfContact {
		s.Material.EnableSelfContact = true
	}
	step := func() (nedo.StepStats, error) { return s.Step(float32(*dt), *substeps, *iterations, colliders), nil }
	meshStats := func() (uint64, uint64) { return 0, 0 }
	if *device == "cuda" {
		solver, e := cuda.NewNeDOSolver(s)
		if e != nil {
			return fmt.Errorf("simulate: CUDA solver: %w", e)
		}
		defer func() { err = errors.Join(err, solver.Close()) }()
		meshStats = solver.MeshContactStats
		step = func() (nedo.StepStats, error) { return solver.Step(float32(*dt), *substeps, *iterations, colliders) }
	}
	r := simulationReport{Device: *device, LatentDim: weights.Config.LatentDim, Vertices: s.NumVerts, DT: float32(*dt), Warmup: *warmup, Steps: *steps, SelfContact: *selfContact}
	for range *warmup {
		if _, err := step(); err != nil {
			return err
		}
	}
	beforeMeshCUDA, beforeMeshFallback := meshStats()
	start := time.Now()
	for range *steps {
		if r.Last, err = step(); err != nil {
			return err
		}
	}
	r.MeanStepMS = float64(time.Since(start)) / float64(time.Millisecond) / float64(*steps)
	meshCUDA, meshFallback := meshStats()
	r.MeshCUDASubsteps = meshCUDA - beforeMeshCUDA
	r.MeshFallbackSubsteps = meshFallback - beforeMeshFallback
	hash := sha256.New()
	var buf [4]byte
	for _, x := range s.Positions {
		if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
			return errors.New("simulate: nonfinite final position")
		}
		binary.LittleEndian.PutUint32(buf[:], math.Float32bits(x))
		hash.Write(buf[:])
	}
	r.PositionDigest = fmt.Sprintf("%x", hash.Sum(nil))
	if *positions {
		r.Positions = s.Positions
	}
	return writeJSON(stdout, r)
}
