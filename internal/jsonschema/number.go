package jsonschema

import (
	"cmp"
	"encoding/json"
	"math"
	"strconv"
	"strings"
)

// Decimal stores a number's significant digits and decimal point position without expanding its exponent.
type decimal struct {
	digits   string
	position int64
	negative bool
}

func parseDecimal(literal string) (decimal, bool) {
	mantissa, negative := strings.CutPrefix(literal, "-")
	var exponent string
	if index := strings.IndexAny(mantissa, "eE"); index >= 0 {
		mantissa, exponent = mantissa[:index], mantissa[index+1:]
	}
	whole, fraction, _ := strings.Cut(mantissa, ".")
	digits := whole + fraction
	significant := strings.TrimLeft(digits, "0")
	if significant == "" {
		return decimal{}, true
	}
	position := int64(len(whole) - (len(digits) - len(significant)))
	if exponent != "" {
		shift, err := strconv.ParseInt(exponent, 10, 64)
		if err != nil || position > 0 && shift > math.MaxInt64-position || position < 0 && shift < math.MinInt64-position {
			return decimal{}, false
		}
		position += shift
	}
	return decimal{digits: strings.TrimRight(significant, "0"), position: position, negative: negative}, true
}

func (d decimal) compare(other decimal) int {
	if d.negative != other.negative {
		if d.negative {
			return -1
		}
		return 1
	}
	if d.digits == "" || other.digits == "" {
		return cmp.Compare(len(d.digits), len(other.digits))
	}
	order := cmp.Or(cmp.Compare(d.position, other.position), strings.Compare(d.digits, other.digits))
	if d.negative {
		return -order
	}
	return order
}

func (d decimal) supported() bool {
	// The exact upper magnitude limit is 1e12.
	return d.position < 13 || d.position == 13 && d.digits == "1"
}

func (d decimal) isInteger() bool {
	return d.position >= int64(len(d.digits))
}

func parseSize(literal string, limit int) (int, bool) {
	approximate, err := strconv.ParseFloat(literal, 64)
	if err != nil || approximate < 0 || approximate > float64(limit) {
		return 0, false
	}
	value, ok := parseDecimal(literal)
	return int(approximate), ok && value.isInteger()
}

type numericLimit struct {
	literal string
	value   decimal
}

type numericBounds struct {
	lower, upper numericLimit
	min, max     float64
}

func compileNumericBounds(fields map[string]json.RawMessage, kind, path string) (*numericBounds, error) {
	bounds := &numericBounds{min: 0, max: 999}
	var err error
	if raw := fields["minimum"]; raw != nil {
		bounds.lower, bounds.min, err = parseNumericLimit(raw, pointer(path, "minimum"))
		if err != nil {
			return nil, err
		}
	}
	if raw := fields["maximum"]; raw != nil {
		bounds.upper, bounds.max, err = parseNumericLimit(raw, pointer(path, "maximum"))
		if err != nil {
			return nil, err
		}
	}
	if bounds.lower.literal != "" && bounds.upper.literal != "" && bounds.lower.value.compare(bounds.upper.value) > 0 {
		return nil, schemaError(path, "numeric bounds have no supported value")
	}
	if kind == "integer" {
		bounds.roundInward()
	}
	if bounds.lower.literal == "" {
		bounds.min = min(bounds.min, bounds.max)
	}
	if bounds.upper.literal == "" {
		bounds.max = max(bounds.max, bounds.min)
	}
	if bounds.min > bounds.max {
		return nil, schemaError(path, "numeric bounds have no supported value")
	}
	return bounds, nil
}

func parseNumericLimit(raw json.RawMessage, path string) (numericLimit, float64, error) {
	literal := string(raw)
	approximate, err := strconv.ParseFloat(literal, 64)
	if err != nil || math.Abs(approximate) > 1e12 {
		return numericLimit{}, 0, schemaError(path, "expected a finite number within +/-1e12")
	}
	value, ok := parseDecimal(literal)
	if !ok || !value.supported() {
		return numericLimit{}, 0, schemaError(path, "expected a number within +/-1e12 and a supported decimal exponent")
	}
	return numericLimit{literal: literal, value: value}, approximate, nil
}

func (b *numericBounds) roundInward() {
	b.min, b.max = math.Ceil(b.min), math.Floor(b.max)
	// A rounded float can land on an integer on the wrong side of its exact limit.
	if candidate, _ := parseDecimal(strconv.FormatInt(int64(b.min), 10)); b.lower.literal != "" && candidate.compare(b.lower.value) < 0 {
		b.min++
	}
	if candidate, _ := parseDecimal(strconv.FormatInt(int64(b.max), 10)); b.upper.literal != "" && candidate.compare(b.upper.value) > 0 {
		b.max--
	}
}

func (b *numericBounds) accepts(value decimal) bool {
	return (b.lower.literal == "" || value.compare(b.lower.value) >= 0) &&
		(b.upper.literal == "" || value.compare(b.upper.value) <= 0)
}

func (b *numericBounds) sampleNumber(next uint64) string {
	fraction := float64(next%10001) / 10000
	value := min(b.max, max(b.min, b.min+(b.max-b.min)*fraction))
	literal := strconv.FormatFloat(value, 'g', -1, 64)
	if value != b.min && value != b.max {
		return literal
	}
	// At the endpoints the shortest float serialization can round outside the schema.
	candidate, _ := parseDecimal(literal)
	if b.lower.literal != "" && candidate.compare(b.lower.value) < 0 {
		return b.lower.literal
	}
	if b.upper.literal != "" && candidate.compare(b.upper.value) > 0 {
		return b.upper.literal
	}
	return literal
}
