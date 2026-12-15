package physics

import (
	"fmt"
	"math"
	"strings"
)

// Dimension holds SI exponents.
type Dimension [7]int8

var (
	// DimDimensionless is dimensionless.
	DimDimensionless = Dimension{}
	// DimLength is length.
	DimLength = Dimension{1, 0, 0, 0, 0, 0, 0}
	// DimMass is mass.
	DimMass = Dimension{0, 1, 0, 0, 0, 0, 0}
	// DimTime is time.
	DimTime = Dimension{0, 0, 1, 0, 0, 0, 0}
	// DimCurrent is current.
	DimCurrent = Dimension{0, 0, 0, 1, 0, 0, 0}
	// DimTemperature is temperature.
	DimTemperature = Dimension{0, 0, 0, 0, 1, 0, 0}
	// DimAmount is amount.
	DimAmount = Dimension{0, 0, 0, 0, 0, 1, 0}
	// DimVelocity is length over time.
	DimVelocity = Dimension{1, 0, -1, 0, 0, 0, 0}
	// DimForce is mass times acceleration.
	DimForce = Dimension{1, 1, -2, 0, 0, 0, 0}
	// DimPressure is force per area.
	DimPressure = Dimension{-1, 1, -2, 0, 0, 0, 0}
	// DimEnergy is force times length.
	DimEnergy = Dimension{2, 1, -2, 0, 0, 0, 0}
	// DimPower is energy per time.
	DimPower = Dimension{2, 1, -3, 0, 0, 0, 0}
	// DimVoltage is power per current.
	DimVoltage = Dimension{2, 1, -3, -1, 0, 0, 0}
	// DimConcentration is amount per volume.
	DimConcentration = Dimension{-3, 0, 0, 0, 0, 1, 0}
	// DimDiffusivity is length squared per time.
	DimDiffusivity = Dimension{2, 0, -1, 0, 0, 0, 0}
	// DimViscosity is pressure times time.
	DimViscosity = Dimension{-1, 1, -1, 0, 0, 0, 0}
	// DimPermeability is length squared.
	DimPermeability = Dimension{2, 0, 0, 0, 0, 0, 0}
	// DimConductivity is electrical conductivity.
	DimConductivity = Dimension{-3, -1, 3, 2, 0, 0, 0}
)

// Mul returns product dimension.
func (d Dimension) Mul(other Dimension) Dimension {
	var result Dimension
	for i := range d {
		result[i] = d[i] + other[i]
	}
	return result
}

// Div returns quotient dimension.
func (d Dimension) Div(other Dimension) Dimension {
	var result Dimension
	for i := range d {
		result[i] = d[i] - other[i]
	}
	return result
}

// Pow raises dimension exponent-wise.
func (d Dimension) Pow(exp int8) Dimension {
	var result Dimension
	for i := range d {
		result[i] = int8(int(d[i]) * int(exp))
	}
	return result
}

// Equal reports dimension equality.
func (d Dimension) Equal(other Dimension) bool {
	return d == other
}

// IsDimensionless reports zero dimension.
func (d Dimension) IsDimensionless() bool {
	return d == Dimension{}
}

// String formats dimension exponents.
func (d Dimension) String() string {
	if d.IsDimensionless() {
		return "1"
	}
	symbols := [7]string{"L", "M", "T", "I", "Theta", "N", "J"}
	parts := make([]string, 0, len(d))
	for i, exp := range d {
		if exp == 0 {
			continue
		}
		if exp == 1 {
			parts = append(parts, symbols[i])
		} else {
			parts = append(parts, fmt.Sprintf("%s^%d", symbols[i], exp))
		}
	}
	return strings.Join(parts, " ")
}

// ReferenceScales holds SI scales.
type ReferenceScales struct {
	Length  float64
	Mass    float64
	Time    float64
	Current float64
	Temp    float64
	Amount  float64
}

// Validate checks scale positivity.
func (r ReferenceScales) Validate() error {
	scales := []struct {
		name  string
		value float64
	}{
		{"Length", r.Length},
		{"Mass", r.Mass},
		{"Time", r.Time},
		{"Current", r.Current},
		{"Temp", r.Temp},
		{"Amount", r.Amount},
	}
	for _, s := range scales {
		if !isFinite(s.value) || s.value <= 0 {
			return fmt.Errorf("%s scale must be finite and positive: %v", s.name, s.value)
		}
	}
	return nil
}

// Factor returns scale factor.
func (r ReferenceScales) Factor(d Dimension) float64 {
	scales := [6]float64{r.Length, r.Mass, r.Time, r.Current, r.Temp, r.Amount}
	result := 1.0
	for i := 0; i < 6; i++ {
		if d[i] != 0 {
			result *= math.Pow(scales[i], float64(d[i]))
		}
	}
	return result
}

// ToDimensionless divides by factor.
func (r ReferenceScales) ToDimensionless(q Quantity) (float64, error) {
	if err := r.Validate(); err != nil {
		return 0, err
	}
	if !isFinite(q.Value) {
		return 0, fmt.Errorf("quantity value must be finite: %v", q.Value)
	}
	factor := r.Factor(q.Dim)
	if !isFinite(factor) || factor == 0 {
		return 0, fmt.Errorf("invalid scale factor for dimension %s: %v", q.Dim.String(), factor)
	}
	result := q.Value / factor
	if !isFinite(result) {
		return 0, fmt.Errorf("dimensionless value must be finite: %v", result)
	}
	return result, nil
}

// FromDimensionless multiplies by factor.
func (r ReferenceScales) FromDimensionless(val float64, d Dimension) (Quantity, error) {
	if err := r.Validate(); err != nil {
		return Quantity{}, err
	}
	if !isFinite(val) {
		return Quantity{}, fmt.Errorf("dimensionless value must be finite: %v", val)
	}
	factor := r.Factor(d)
	if !isFinite(factor) {
		return Quantity{}, fmt.Errorf("invalid scale factor for dimension %s: %v", d.String(), factor)
	}
	result := NewQuantity(val*factor, d)
	if !isFinite(result.Value) {
		return Quantity{}, fmt.Errorf("quantity value must be finite: %v", result.Value)
	}
	return result, nil
}

// Quantity pairs value with dimension.
type Quantity struct {
	Value float64
	Dim   Dimension
}

// NewQuantity creates a quantity.
func NewQuantity(val float64, d Dimension) Quantity {
	return Quantity{Value: val, Dim: d}
}

// Add returns sum quantity.
func (q Quantity) Add(other Quantity) (Quantity, error) {
	if !q.Dim.Equal(other.Dim) {
		return Quantity{}, fmt.Errorf("dimension mismatch: %s vs %s", q.Dim.String(), other.Dim.String())
	}
	if !isFinite(q.Value) || !isFinite(other.Value) {
		return Quantity{}, fmt.Errorf("quantity values must be finite: %v, %v", q.Value, other.Value)
	}
	result := NewQuantity(q.Value+other.Value, q.Dim)
	if !isFinite(result.Value) {
		return Quantity{}, fmt.Errorf("quantity value must be finite: %v", result.Value)
	}
	return result, nil
}

// Sub returns difference quantity.
func (q Quantity) Sub(other Quantity) (Quantity, error) {
	if !q.Dim.Equal(other.Dim) {
		return Quantity{}, fmt.Errorf("dimension mismatch: %s vs %s", q.Dim.String(), other.Dim.String())
	}
	if !isFinite(q.Value) || !isFinite(other.Value) {
		return Quantity{}, fmt.Errorf("quantity values must be finite: %v, %v", q.Value, other.Value)
	}
	result := NewQuantity(q.Value-other.Value, q.Dim)
	if !isFinite(result.Value) {
		return Quantity{}, fmt.Errorf("quantity value must be finite: %v", result.Value)
	}
	return result, nil
}

// Mul returns product quantity.
func (q Quantity) Mul(other Quantity) Quantity {
	return NewQuantity(q.Value*other.Value, q.Dim.Mul(other.Dim))
}

// Div returns quotient quantity.
func (q Quantity) Div(other Quantity) (Quantity, error) {
	if !isFinite(q.Value) || !isFinite(other.Value) {
		return Quantity{}, fmt.Errorf("quantity values must be finite: %v, %v", q.Value, other.Value)
	}
	if other.Value == 0 {
		return Quantity{}, fmt.Errorf("division by zero quantity")
	}
	result := NewQuantity(q.Value/other.Value, q.Dim.Div(other.Dim))
	if !isFinite(result.Value) {
		return Quantity{}, fmt.Errorf("quantity value must be finite: %v", result.Value)
	}
	return result, nil
}

func isFinite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}
