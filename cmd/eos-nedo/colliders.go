package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"

	"m31labs.dev/eos/runtime/nedo"
)

type colliderJSON struct {
	Kind          string    `json:"kind"`
	Center        []float32 `json:"center"`
	P0            []float32 `json:"p0"`
	P1            []float32 `json:"p1"`
	Normal        []float32 `json:"normal"`
	Offset        *float32  `json:"offset"`
	HalfExtents   []float32 `json:"half_extents"`
	Radius        *float32  `json:"radius"`
	Stiffness     *float32  `json:"stiffness"`
	Friction      float32   `json:"friction"`
	ContactRadius float32   `json:"contact_radius"`
}

func colliderVec3(name string, v []float32) ([3]float32, error) {
	if len(v) != 3 {
		return [3]float32{}, fmt.Errorf("nedo: collider %s must have exactly 3 components", name)
	}
	return [3]float32{v[0], v[1], v[2]}, nil
}

func colliderFromJSON(c colliderJSON) (nedo.ColliderRecord, error) {
	var rec nedo.ColliderRecord
	if c.Stiffness == nil {
		return rec, errors.New("collider requires stiffness")
	}
	if *c.Stiffness < 0 || c.Friction < 0 || c.ContactRadius < 0 {
		return rec, errors.New("nedo: collider stiffness/friction/contact_radius must be nonnegative")
	}

	switch c.Kind {
	case "plane":
		if c.Offset == nil {
			return rec, errors.New("nedo: plane collider requires finite offset")
		}
		if c.Center != nil || c.P0 != nil || c.P1 != nil || c.HalfExtents != nil || c.Radius != nil {
			return rec, errors.New("nedo: plane collider does not accept center/p0/p1/half_extents/radius")
		}
		n, err := colliderVec3("normal", c.Normal)
		if err != nil {
			return rec, err
		}
		if length2 := n[0]*n[0] + n[1]*n[1] + n[2]*n[2]; !(length2 > 1e-24) || math.IsInf(float64(length2), 0) {
			return rec, errors.New("nedo: plane collider normal must be nonzero")
		}
		rec = nedo.NewPlaneCollider(n, *c.Offset, *c.Stiffness, c.Friction, c.ContactRadius)

	case "sphere":
		if c.Radius == nil || *c.Radius <= 0 {
			return rec, errors.New("nedo: sphere collider requires radius > 0")
		}
		if c.P0 != nil || c.P1 != nil || c.Normal != nil || c.HalfExtents != nil || c.Offset != nil {
			return rec, errors.New("nedo: sphere collider does not accept p0/p1/normal/half_extents/offset")
		}
		ctr, err := colliderVec3("center", c.Center)
		if err != nil {
			return rec, err
		}
		rec = nedo.NewSphereCollider(ctr, *c.Radius, *c.Stiffness, c.Friction, c.ContactRadius)

	case "capsule":
		if c.Radius == nil || *c.Radius <= 0 {
			return rec, errors.New("nedo: capsule collider requires radius > 0")
		}
		if c.Center != nil || c.Normal != nil || c.HalfExtents != nil || c.Offset != nil {
			return rec, errors.New("nedo: capsule collider does not accept center/normal/half_extents/offset")
		}
		p0, err := colliderVec3("p0", c.P0)
		if err != nil {
			return rec, err
		}
		p1, err := colliderVec3("p1", c.P1)
		if err != nil {
			return rec, err
		}
		rec = nedo.NewCapsuleCollider(p0, p1, *c.Radius, *c.Stiffness, c.Friction, c.ContactRadius)

	case "box":
		if c.Radius != nil && *c.Radius < 0 {
			return rec, errors.New("nedo: box collider radius (bevel) must be nonnegative")
		}
		if c.P0 != nil || c.P1 != nil || c.Normal != nil || c.Offset != nil {
			return rec, errors.New("nedo: box collider does not accept p0/p1/normal/offset")
		}
		ctr, err := colliderVec3("center", c.Center)
		if err != nil {
			return rec, err
		}
		half, err := colliderVec3("half_extents", c.HalfExtents)
		if err != nil {
			return rec, err
		}
		if half[0] < 0 || half[1] < 0 || half[2] < 0 {
			return rec, errors.New("nedo: box collider half_extents must be nonnegative")
		}
		bevel := float32(0)
		if c.Radius != nil {
			bevel = *c.Radius
		}
		rec = nedo.NewBoxCollider(ctr, half, bevel, *c.Stiffness, c.Friction, c.ContactRadius)

	default:
		return rec, fmt.Errorf("nedo: unknown collider kind %q", c.Kind)
	}
	return rec, nil
}

func loadColliders(path string) ([]nedo.ColliderRecord, error) {
	if path == "" {
		return nil, nil
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	// encoding/json silently converts null vector components to zero.
	// Check the tokens before decoding into the typed shape fields.
	scan := json.NewDecoder(bytes.NewReader(data))
	for {
		token, err := scan.Token()
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, err
		}
		if token == nil {
			return nil, errors.New("nedo: collider values must not be null")
		}
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	var input []colliderJSON
	if err := dec.Decode(&input); err != nil {
		return nil, err
	}
	if len(input) == 0 || dec.Decode(new(any)) != io.EOF {
		return nil, errors.New("expected one nonempty JSON array of colliders")
	}
	out := make([]nedo.ColliderRecord, len(input))
	for i, c := range input {
		rec, err := colliderFromJSON(c)
		if err != nil {
			return nil, fmt.Errorf("collider %d: %w", i, err)
		}
		out[i] = rec
	}
	return out, nil
}
