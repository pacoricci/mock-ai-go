package jsonschema

import (
	"context"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
	"unicode/utf8"
)

func (n *node) readValues(fields map[string]json.RawMessage, path string) error {
	constant, hasConstant := fields["const"]
	enum, hasEnum := fields["enum"]
	if !hasConstant && !hasEnum {
		return nil
	}
	if n.kind == "object" || n.kind == "array" {
		return schemaError(path, "const and enum support primitive values only")
	}
	var seen map[any]bool
	if hasEnum {
		if json.Unmarshal(enum, &n.values) != nil || len(n.values) == 0 || len(n.values) > 256 {
			return schemaError(pointer(path, "enum"), "expected 1 to 256 values")
		}
		seen = make(map[any]bool, len(n.values))
		for _, raw := range n.values {
			value, ok := n.readValue(raw)
			if !ok {
				return schemaError(pointer(path, "enum"), "value violates type or bounds")
			}
			if seen[value] {
				return schemaError(pointer(path, "enum"), "duplicate value")
			}
			seen[value] = true
		}
	}
	if hasConstant {
		value, ok := n.readValue(constant)
		if !ok {
			return schemaError(pointer(path, "const"), "value violates type or bounds")
		}
		if hasEnum && !seen[value] {
			return schemaError(pointer(path, "const"), "constant is absent from enum")
		}
		n.values = []json.RawMessage{constant}
	}
	return nil
}

// ReadValue validates a parsed JSON literal and returns a comparable primitive key.
func (n *node) readValue(raw json.RawMessage) (any, bool) {
	switch raw[0] {
	case 'n':
		return nil, n.kind == "null" || n.nullable
	case 't', 'f':
		return raw[0] == 't', n.kind == "boolean"
	case '"':
		var value string
		if n.kind != "string" || json.Unmarshal(raw, &value) != nil {
			return nil, false
		}
		size := utf8.RuneCountInString(value)
		return value, size >= n.minSize && size <= n.maxSize
	case '-', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9':
		if n.numbers == nil {
			return nil, false
		}
		value, ok := parseDecimal(string(raw))
		return value, ok && value.supported() && (n.kind != "integer" || value.isInteger()) && n.numbers.accepts(value)
	default:
		return nil, false
	}
}

// Generate returns a fresh JSON document in schema property order. next is owned
// by the caller, is called synchronously, and must yield deterministic random bits.
// Generation is cancellable and bounded to one MiB of encoded output.
func (s *Schema) Generate(ctx context.Context, next func() uint64) ([]byte, error) {
	if s == nil || s.root == nil || next == nil {
		return nil, schemaError("#", "missing compiled schema or random source")
	}
	g := generator{ctx: ctx, next: next}
	if err := g.value(s.root); err != nil {
		return nil, err
	}
	return g.output, nil
}

type generator struct {
	ctx    context.Context
	next   func() uint64
	output []byte
}

func (g *generator) append(value string) error {
	if len(value) > maxOutputBytes-len(g.output) {
		return schemaError("#", "generated document exceeds 1 MiB")
	}
	g.output = append(g.output, value...)
	return nil
}

func (g *generator) value(n *node) error {
	if err := g.ctx.Err(); err != nil {
		return err
	}
	if len(n.values) > 0 {
		return g.append(string(n.values[g.next()%uint64(len(n.values))]))
	}
	if len(n.branches) > 0 {
		return g.value(n.branches[g.next()%uint64(len(n.branches))])
	}
	if n.kind == "null" || n.nullable && g.next()%2 == 0 {
		return g.append("null")
	}
	switch n.kind {
	case "object":
		return g.object(n)
	case "array":
		return g.array(n)
	case "string":
		value := fmt.Sprintf("mock_%016x", g.next())
		if len(value) < n.minSize {
			value += strings.Repeat("x", n.minSize-len(value))
		}
		value = value[:min(len(value), n.maxSize)]
		encoded, _ := json.Marshal(value)
		return g.append(string(encoded))
	case "integer":
		value := int64(n.numbers.min) + int64(g.next()%uint64(n.numbers.max-n.numbers.min+1))
		return g.append(strconv.FormatInt(value, 10))
	case "number":
		return g.append(n.numbers.sampleNumber(g.next()))
	case "boolean":
		return g.append(strconv.FormatBool(g.next()%2 == 0))
	default:
		return schemaError("#", "unsupported compiled type")
	}
}

func (g *generator) object(n *node) error {
	if err := g.append("{"); err != nil {
		return err
	}
	for index, p := range n.properties {
		if index > 0 {
			if err := g.append(","); err != nil {
				return err
			}
		}
		if err := g.append(p.key); err != nil {
			return err
		}
		if err := g.value(p.node); err != nil {
			return err
		}
	}
	return g.append("}")
}

func (g *generator) array(n *node) error {
	if err := g.append("["); err != nil {
		return err
	}
	count := min(n.maxSize, max(1, n.minSize))
	for index := range count {
		if index > 0 {
			if err := g.append(","); err != nil {
				return err
			}
		}
		if err := g.value(n.items); err != nil {
			return err
		}
	}
	return g.append("]")
}
