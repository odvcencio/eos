package physics

import (
	"math"
	"testing"
)

func relErr(got, want float64) float64 {
	if want == 0 {
		return math.Abs(got - want)
	}
	return math.Abs(got-want) / math.Abs(want)
}

func TestDimensionDerivedUnits(t *testing.T) {
	tests := []struct {
		name string
		got  Dimension
		want Dimension
	}{
		{"velocity", DimVelocity, DimLength.Div(DimTime)},
		{"force", DimForce, DimMass.Mul(DimLength).Div(DimTime.Pow(2))},
		{"pressure", DimPressure, DimForce.Div(DimLength.Pow(2))},
		{"energy", DimEnergy, DimForce.Mul(DimLength)},
		{"power", DimPower, DimEnergy.Div(DimTime)},
		{"voltage", DimVoltage, DimPower.Div(DimCurrent)},
		{"concentration", DimConcentration, DimAmount.Div(DimLength.Pow(3))},
		{"diffusivity", DimDiffusivity, DimLength.Pow(2).Div(DimTime)},
		{"viscosity", DimViscosity, DimPressure.Mul(DimTime)},
		{"permeability", DimPermeability, DimLength.Pow(2)},
		{"conductivity", DimConductivity, DimCurrent.Div(DimVoltage.Mul(DimLength))},
	}
	for _, tc := range tests {
		if !tc.got.Equal(tc.want) {
			t.Errorf("%s: got %s, want %s", tc.name, tc.got.String(), tc.want.String())
		}
		if tc.got != tc.want {
			t.Errorf("%s: got %v, want %v", tc.name, tc.got, tc.want)
		}
	}
	if !DimDimensionless.IsDimensionless() {
		t.Error("DimDimensionless should be dimensionless")
	}
	if DimLength.IsDimensionless() {
		t.Error("DimLength should not be dimensionless")
	}
	if !DimLength.Mul(DimLength).Div(DimLength.Pow(2)).IsDimensionless() {
		t.Error("L*L/L^2 should be dimensionless")
	}
	if !DimTime.Pow(-1).Equal(DimDimensionless.Div(DimTime)) {
		t.Error("Pow(-1) mismatch")
	}
	if !DimLength.Pow(0).IsDimensionless() {
		t.Error("Pow(0) should be dimensionless")
	}
	stringTests := []struct {
		dim  Dimension
		want string
	}{
		{DimDimensionless, "1"},
		{DimLength, "L"},
		{DimVelocity, "L T^-1"},
		{DimForce, "L M T^-2"},
		{DimPressure, "L^-1 M T^-2"},
		{DimConcentration, "L^-3 N"},
		{DimConductivity, "L^-3 M^-1 T^3 I^2"},
	}
	for _, tc := range stringTests {
		if got := tc.dim.String(); got != tc.want {
			t.Errorf("String(%v): got %q, want %q", tc.dim, got, tc.want)
		}
	}
}

func TestQuantityAddSubDimensionMismatch(t *testing.T) {
	length := NewQuantity(2, DimLength)
	otherLength := NewQuantity(3, DimLength)
	sum, err := length.Add(otherLength)
	if err != nil {
		t.Fatalf("Add same dimension: %v", err)
	}
	if sum.Value != 5 || !sum.Dim.Equal(DimLength) {
		t.Errorf("Add: got %+v, want value 5 length", sum)
	}
	diff, err := length.Sub(NewQuantity(5, DimLength))
	if err != nil {
		t.Fatalf("Sub same dimension: %v", err)
	}
	if diff.Value != -3 || !diff.Dim.Equal(DimLength) {
		t.Errorf("Sub: got %+v, want value -3 length", diff)
	}
	if _, err := length.Add(NewQuantity(1, DimTime)); err == nil {
		t.Error("Add dimension mismatch: expected error")
	}
	if _, err := length.Sub(NewQuantity(1, DimMass)); err == nil {
		t.Error("Sub dimension mismatch: expected error")
	}
	if _, err := length.Add(NewQuantity(math.NaN(), DimLength)); err == nil {
		t.Error("Add NaN: expected error")
	}
	if _, err := NewQuantity(math.Inf(1), DimLength).Sub(otherLength); err == nil {
		t.Error("Sub Inf: expected error")
	}
	if _, err := length.Sub(NewQuantity(math.Inf(-1), DimLength)); err == nil {
		t.Error("Sub -Inf: expected error")
	}
}

func TestQuantityMulDivUnits(t *testing.T) {
	area := NewQuantity(2, DimLength).Mul(NewQuantity(3, DimLength))
	if area.Value != 6 || !area.Dim.Equal(DimLength.Pow(2)) {
		t.Errorf("Mul: got %+v, want value 6 length^2", area)
	}
	quotient, err := area.Div(NewQuantity(2, DimLength))
	if err != nil {
		t.Fatalf("Div: %v", err)
	}
	if quotient.Value != 3 || !quotient.Dim.Equal(DimLength) {
		t.Errorf("Div: got %+v, want value 3 length", quotient)
	}
	if _, err := area.Div(NewQuantity(0, DimLength)); err == nil {
		t.Error("Div by zero: expected error")
	}
	if _, err := area.Div(NewQuantity(math.NaN(), DimLength)); err == nil {
		t.Error("Div by NaN: expected error")
	}
	if _, err := area.Div(NewQuantity(math.Inf(1), DimLength)); err == nil {
		t.Error("Div by Inf: expected error")
	}
}

func TestReferenceScalesValidate(t *testing.T) {
	valid := ReferenceScales{Length: 0.37, Mass: 2.1, Time: 0.53, Current: 1.7, Temp: 293, Amount: 0.84}
	if err := valid.Validate(); err != nil {
		t.Fatalf("valid scales rejected: %v", err)
	}
	badValues := []float64{0, -1, math.NaN(), math.Inf(1), math.Inf(-1)}
	fields := []struct {
		name   string
		mutate func(*ReferenceScales, float64)
	}{
		{"Length", func(r *ReferenceScales, v float64) { r.Length = v }},
		{"Mass", func(r *ReferenceScales, v float64) { r.Mass = v }},
		{"Time", func(r *ReferenceScales, v float64) { r.Time = v }},
		{"Current", func(r *ReferenceScales, v float64) { r.Current = v }},
		{"Temp", func(r *ReferenceScales, v float64) { r.Temp = v }},
		{"Amount", func(r *ReferenceScales, v float64) { r.Amount = v }},
	}
	for _, f := range fields {
		for _, bad := range badValues {
			scales := valid
			f.mutate(&scales, bad)
			if err := scales.Validate(); err == nil {
				t.Errorf("%s=%v: expected validation error", f.name, bad)
			}
			if _, err := scales.ToDimensionless(NewQuantity(1, DimPressure)); err == nil {
				t.Errorf("%s=%v: expected ToDimensionless error", f.name, bad)
			}
			if _, err := scales.FromDimensionless(1, DimPressure); err == nil {
				t.Errorf("%s=%v: expected FromDimensionless error", f.name, bad)
			}
		}
	}
}

func TestReferenceScalesFactorUnits(t *testing.T) {
	scales := ReferenceScales{Length: 2, Mass: 3, Time: 5, Current: 7, Temp: 11, Amount: 13}
	tests := []struct {
		name string
		dim  Dimension
		want float64
	}{
		{"dimensionless", DimDimensionless, 1},
		{"pressure", DimPressure, 3.0 / 2.0 / 25.0},
		{"concentration", DimConcentration, 13.0 / 8.0},
		{"diffusivity", DimDiffusivity, 4.0 / 5.0},
		{"viscosity", DimViscosity, 3.0 / 2.0 / 5.0},
		{"conductivity", DimConductivity, 49.0 * 125.0 / (8.0 * 3.0)},
		{"luminous ignored", Dimension{0, 0, 0, 0, 0, 0, 5}, 1},
	}
	for _, tc := range tests {
		if got := scales.Factor(tc.dim); relErr(got, tc.want) >= 1e-12 {
			t.Errorf("%s factor: got %v, want %v", tc.name, got, tc.want)
		}
	}
}

func TestReferenceScalesRoundTripDimensionless(t *testing.T) {
	scales := ReferenceScales{Length: 0.37, Mass: 2.1, Time: 0.53, Current: 1.7, Temp: 293, Amount: 0.84}
	dims := []Dimension{
		DimPressure,
		DimConcentration,
		DimDiffusivity,
		DimViscosity,
		DimForce,
		DimEnergy,
		DimConductivity,
		DimDimensionless,
	}
	values := []float64{123.456, -78.9, 1e-8, 0}
	for _, dim := range dims {
		for _, value := range values {
			q := NewQuantity(value, dim)
			dimensionless, err := scales.ToDimensionless(q)
			if err != nil {
				t.Fatalf("ToDimensionless(%s=%v): %v", dim.String(), value, err)
			}
			restored, err := scales.FromDimensionless(dimensionless, dim)
			if err != nil {
				t.Fatalf("FromDimensionless(%s): %v", dim.String(), err)
			}
			if !restored.Dim.Equal(dim) {
				t.Errorf("round-trip dim for %s: got %s", dim.String(), restored.Dim.String())
			}
			if relErr(restored.Value, value) >= 1e-12 {
				t.Errorf("round-trip %s value %v: got %v (dimensionless %v)", dim.String(), value, restored.Value, dimensionless)
			}
		}
	}
	if _, err := scales.ToDimensionless(NewQuantity(math.NaN(), DimPressure)); err == nil {
		t.Error("ToDimensionless NaN: expected error")
	}
	if _, err := scales.FromDimensionless(math.Inf(1), DimPressure); err == nil {
		t.Error("FromDimensionless Inf: expected error")
	}
}
