package jsonschema_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math/big"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/pacoricci/mock-ai-go/internal/jsonschema"
)

const orderSchema = `{
 "type":"object","additionalProperties":false,"required":["id","lines","note","state"],
 "properties":{
   "id":{"type":"integer","minimum":4.2,"maximum":7.8},
   "lines":{"type":"array","minItems":2,"maxItems":3,"items":{"$ref":"#/$defs/line"}},
   "note":{"type":["string","null"],"minLength":2,"maxLength":8},
   "state":{"anyOf":[{"type":"string","enum":["ready","München 世界"]},{"type":"null"}]}
 },
 "$defs":{"line":{"type":"object","additionalProperties":false,"required":["sku","price"],"properties":{
   "sku":{"type":"string","const":"SKU-42"},"price":{"type":"number","minimum":1.5,"maximum":2.5}
 }}}
}`

func TestGenerateSupportedSchema(t *testing.T) {
	t.Parallel()
	schema, err := jsonschema.Compile([]byte(orderSchema), true)
	if err != nil {
		t.Fatal(err)
	}
	for seed := range uint64(30) {
		state := seed
		raw, err := schema.Generate(context.Background(), func() uint64 { state = state*6364136223846793005 + 1; return state })
		if err != nil {
			t.Fatal(err)
		}
		var result struct {
			ID    int `json:"id"`
			Lines []struct {
				SKU   string  `json:"sku"`
				Price float64 `json:"price"`
			} `json:"lines"`
			Note  *string `json:"note"`
			State *string `json:"state"`
		}
		decoder := json.NewDecoder(strings.NewReader(string(raw)))
		decoder.DisallowUnknownFields()
		if err := decoder.Decode(&result); err != nil {
			t.Fatal(err)
		}
		if result.ID < 5 || result.ID > 7 || len(result.Lines) < 2 || len(result.Lines) > 3 {
			t.Fatalf("bounds violated: %s", raw)
		}
		for _, line := range result.Lines {
			if line.SKU != "SKU-42" || line.Price < 1.5 || line.Price > 2.5 {
				t.Fatalf("line violates schema: %s", raw)
			}
		}
		if result.Note != nil && (len(*result.Note) < 2 || len(*result.Note) > 8) {
			t.Fatalf("note violates schema: %s", raw)
		}
		if result.State != nil && *result.State != "ready" && *result.State != "München 世界" {
			t.Fatalf("state violates schema: %s", raw)
		}
		if !strings.HasPrefix(string(raw), `{"id":`) || strings.Index(string(raw), `"lines":`) > strings.Index(string(raw), `"note":`) {
			t.Fatalf("schema property order lost: %s", raw)
		}
	}
}

func TestRejectUnsupportedAndContradictorySchemas(t *testing.T) {
	t.Parallel()
	cases := map[string]string{
		"null required entry":       `{"type":"object","properties":{"":{"type":"string"}},"required":[null],"additionalProperties":false}`,
		"invalid pointer escape":    `{"type":"object","properties":{"x":{"$ref":"#/$defs/a~2"}},"required":["x"],"additionalProperties":false,"$defs":{"a~2":{"type":"string"}}}`,
		"missing type":              `{}`,
		"root array":                `{"type":"array","items":{"type":"string"}}`,
		"strict properties":         `{"type":"object","properties":{"x":{"type":"string"}},"additionalProperties":false}`,
		"strict additional":         `{"type":"object","required":[],"properties":{}}`,
		"unknown required":          `{"type":"object","required":["x"],"additionalProperties":false}`,
		"recursive":                 `{"type":"object","required":["x"],"additionalProperties":false,"properties":{"x":{"$ref":"#/$defs/node"}},"$defs":{"node":{"$ref":"#/$defs/node"}}}`,
		"duplicate schema keyword":  `{"type":"integer","type":"object"}`,
		"escaped duplicate keyword": `{"typ\u0065":"integer","type":"object"}`,
		"duplicate definition":      `{"type":"object","$defs":{"x":{"type":"array"},"x":{"type":"string"}}}`,
		"extra document":            `{"type":"object"}{}`,
	}
	for name, property := range map[string]string{
		"duplicate enum":              `{"type":"number","enum":[1,1.0]}`,
		"equivalent decimal enum":     `{"type":"number","enum":[0.001,100e-5]}`,
		"decimal const enum conflict": `{"type":"number","enum":[0.1],"const":0.10000000000000001}`,
		"precise const bound":         `{"type":"number","minimum":0.10000000000000001,"const":0.1}`,
		"precise integer type":        `{"type":"integer","const":4.00000000000000001}`,
		"underflowed integer const":   `{"type":"integer","const":1e-400}`,
		"precise magnitude":           `{"type":"number","enum":[1000000000000.00001]}`,
		"precise reversed bounds":     `{"type":"number","minimum":0.10000000000000002,"maximum":0.10000000000000001}`,
		"const conceals invalid enum": `{"type":"string","const":"valid","enum":["valid",42]}`,
		"pattern":                     `{"type":"string","pattern":"[0-9]+"}`,
		"format":                      `{"type":"string","format":"date-time"}`,
		"string bounds":               `{"type":"string","minLength":4,"maxLength":3}`,
		"noninteger length":           `{"type":"string","minLength":1.00000000000000001}`,
		"size limit":                  `{"type":"array","minItems":257,"items":{"type":"null"}}`,
		"numeric bounds":              `{"type":"integer","minimum":5,"maximum":4}`,
		"empty integer interval":      `{"type":"integer","minimum":0.1,"maximum":0.9}`,
		"enum type":                   `{"type":"integer","enum":["oops"]}`,
		"enum bounds":                 `{"type":"integer","minimum":2,"enum":[1,2]}`,
		"const enum conflict":         `{"type":"string","enum":["a"],"const":"b"}`,
		"empty enum":                  `{"type":"string","enum":[]}`,
		"null enum":                   `{"type":"string","enum":[null]}`,
		"no items":                    `{"type":"array"}`,
		"missing ref":                 `{"$ref":"#/$defs/missing"}`,
		"external ref":                `{"$ref":"https://example.com/schema"}`,
		"ref sibling":                 `{"$ref":"#/$defs/x","type":"string"}`,
		"anyOf sibling":               `{"anyOf":[{"type":"string"}],"minLength":2}`,
		"wrong keyword":               `{"type":"string","minimum":2}`,
		"null bound":                  `{"type":"integer","minimum":null}`,
		"duplicate property":          `{"type":"object","properties":{"a":{"type":"string"},"a":{"type":"string"}},"required":["a"],"additionalProperties":false}`,
	} {
		cases[name] = fmt.Sprintf(`{"type":"object","required":["x"],"additionalProperties":false,"properties":{"x":%s}}`, property)
	}
	for name, raw := range cases {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			_, err := jsonschema.Compile([]byte(raw), true)
			var schemaError *jsonschema.Error
			if !errors.As(err, &schemaError) || !strings.HasPrefix(schemaError.Path, "#") {
				t.Fatalf("expected schema error, got %v", err)
			}
		})
	}
}

func TestGenerateOneSidedIntegerBounds(t *testing.T) {
	t.Parallel()
	schema, err := jsonschema.Compile([]byte(`{"type":"object","properties":{
		"credit":{"type":"integer","maximum":-0.5},
		"order":{"type":"integer","minimum":999.5},
		"stock":{"type":"integer","minimum":4.00000000000000001},
		"balance":{"type":"integer","maximum":8.99999999999999999},
		"small":{"type":"integer","maximum":-1e-400}
	}}`), false)
	if err != nil {
		t.Fatal(err)
	}
	result, err := schema.Generate(context.Background(), func() uint64 { return 0 })
	if err != nil || string(result) != `{"credit":-1,"order":1000,"stock":5,"balance":0,"small":-1}` {
		t.Fatalf("minimum sampled integers: %s, %v", result, err)
	}
	result, err = schema.Generate(context.Background(), func() uint64 { return 8 })
	if err != nil || string(result) != `{"credit":-1,"order":1000,"stock":13,"balance":8,"small":-1}` {
		t.Fatalf("maximum bounded integer and interior sample: %s, %v", result, err)
	}
}

func TestGenerateExactDecimalBounds(t *testing.T) {
	t.Parallel()
	const lowerLiteral, upperLiteral = "-0.30000000000000001", "0.10000000000000001"
	schema, err := jsonschema.Compile(fmt.Appendf(nil, `{"type":"object","properties":{
		"interval":{"type":"number","minimum":%s,"maximum":%s},
		"narrow":{"type":"number","minimum":0.10000000000000001,"maximum":0.10000000000000002},
		"tiny":{"type":"number","minimum":1e-1000000000,"maximum":2e-1000000000},
		"precise_enum":{"type":"number","enum":[0.1,0.10000000000000001]}
	}}`, lowerLiteral, upperLiteral), false)
	if err != nil {
		t.Fatal(err)
	}
	lower, _ := new(big.Rat).SetString(lowerLiteral)
	upper, _ := new(big.Rat).SetString(upperLiteral)
	for _, seed := range []uint64{0, 1, 5017, 9999, 10000} {
		raw, err := schema.Generate(context.Background(), func() uint64 { return seed })
		if err != nil {
			t.Fatal(err)
		}
		var output map[string]json.Number
		if err := json.Unmarshal(raw, &output); err != nil {
			t.Fatal(err)
		}
		interval, ok := new(big.Rat).SetString(output["interval"].String())
		if !ok || interval.Cmp(lower) < 0 || interval.Cmp(upper) > 0 {
			t.Fatalf("generated number is out of bounds: %s", raw)
		}
		if output["narrow"] != "0.10000000000000001" && output["narrow"] != "0.10000000000000002" {
			t.Fatalf("rounded narrow interval: %s", raw)
		}
		if output["tiny"] != "1e-1000000000" && output["tiny"] != "2e-1000000000" {
			t.Fatalf("rounded tiny interval: %s", raw)
		}
		wantEnum := []json.Number{"0.1", "0.10000000000000001"}[seed%2]
		if output["precise_enum"] != wantEnum {
			t.Fatalf("generated enum %s, want %s", output["precise_enum"], wantEnum)
		}
	}
}

func TestGenerationLimitsAndCancellation(t *testing.T) {
	t.Parallel()
	property := `{"type":"string","minLength":4096}`
	for range 3 {
		property = `{"type":"array","minItems":256,"items":` + property + `}`
	}
	schema, err := jsonschema.Compile([]byte(`{"type":"object","properties":{"x":`+property+`}}`), false)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := schema.Generate(context.Background(), func() uint64 { return 1 }); err == nil {
		t.Fatal("oversized output succeeded")
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := schema.Generate(ctx, func() uint64 { return 1 }); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled generation: %v", err)
	}
	if _, err := jsonschema.Compile([]byte(strings.Repeat(" ", 65537)), false); err == nil {
		t.Fatal("oversized schema succeeded")
	}
}

func TestNonStrictOptionalAndScalarConstants(t *testing.T) {
	t.Parallel()
	schema, err := jsonschema.Compile([]byte(`{"type":"object","properties":{"empty":{"type":"string","maxLength":0},"count":{"type":"integer","enum":[10000],"const":10000},"flag":{"type":"boolean","const":false},"nothing":{"type":["string","null"],"const":null}}}`), false)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := schema.Generate(context.Background(), func() uint64 { return 1 })
	if err != nil {
		t.Fatal(err)
	}
	if string(raw) != `{"empty":"","count":10000,"flag":false,"nothing":null}` {
		t.Fatalf("unexpected constants: %s", raw)
	}
}

func TestSchemaOwnershipAndEscapedReferences(t *testing.T) {
	t.Parallel()
	raw := []byte(`{"type":"object","properties":{"first":{"$ref":"#/$defs/a~1b~0c"}},"$defs":{"a/b~c":{"type":"string","const":"owned"}}}`)
	schema, err := jsonschema.Compile(raw, false)
	if err != nil {
		t.Fatal(err)
	}
	clear(raw)
	for range 4 {
		t.Run("concurrent generation", func(t *testing.T) {
			t.Parallel()
			result, err := schema.Generate(context.Background(), func() uint64 { return 1 })
			if err != nil || string(result) != `{"first":"owned"}` {
				t.Fatalf("schema retained caller storage: %s, %v", result, err)
			}
		})
	}
	if _, err := jsonschema.Compile([]byte(`{"type":"object","$defs":{"unused":{"type":"string","pattern":".*"}}}`), false); err == nil {
		t.Fatal("unsupported unused definition accepted")
	}
}

func TestReferenceURIFragmentsAndArrayIndices(t *testing.T) {
	t.Parallel()
	const template = `{"type":"object","properties":{"item":{"$ref":%q}},"$defs":{"résumé 1/2":{
		"anyOf":[{"type":"null"},{"type":"string","const":"résumé"}]
	}}}`
	ref := "#/%24defs/r%C3%A9sum%C3%A9%201~12/anyOf/1"
	schema, err := jsonschema.Compile(fmt.Appendf(nil, template, ref), false)
	if err != nil {
		t.Fatal(err)
	}
	result, err := schema.Generate(context.Background(), func() uint64 { return 0 })
	if err != nil || string(result) != `{"item":"résumé"}` {
		t.Fatalf("reference resolved incorrectly: %s, %v", result, err)
	}
	for _, invalidRef := range []string{
		"#/$defs/résumé 1~12/anyOf/01",
		"#/$defs/résumé 1~12/anyOf/+1",
		"#/$defs/résumé 1~12/anyOf/2",
		"#/$defs/résumé% 1~12/anyOf/1",
		"#/$defs/%FF",
	} {
		if _, err := jsonschema.Compile(fmt.Appendf(nil, template, invalidRef), false); err == nil {
			t.Errorf("invalid reference %q accepted", invalidRef)
		}
	}
}

func TestCompileRejectsInvalidUTF8(t *testing.T) {
	t.Parallel()
	raw := []byte(`{"type":"object","properties":{"name":{"type":"string","const":"` + "\xff" + `"}}}`)
	if _, err := jsonschema.Compile(raw, false); err == nil {
		t.Fatal("invalid UTF-8 in constant accepted")
	}
}

func TestCompileReturnsStableDiagnostic(t *testing.T) {
	t.Parallel()
	raw := []byte(`{"type":"object","properties":{"label":{"type":"string","minLength":-1,"maxLength":-1}}}`)
	for range 100 {
		_, err := jsonschema.Compile(raw, false)
		var diagnostic *jsonschema.Error
		if !errors.As(err, &diagnostic) || diagnostic.Path != "#/properties/label/minLength" {
			t.Fatalf("unexpected validation diagnostic: %v", err)
		}
	}
}

func TestGenerateSchemaWithEscapedMembersAndNestedValues(t *testing.T) {
	t.Parallel()
	raw := []byte(" \n\t" + `{
		"type" : "object",
		"properties" : {
			"member\"\\{}" : {
				"anyOf" : [ {"type":"string","const":"[]{}\"\\"}, {"type":"null"} ]
			},
			"enabled" : { "type" : "boolean", "const" : true },
			"price" : { "type" : "number", "minimum" : -1.25e2, "maximum" : 0 },
			"rows" : { "type" : "array", "minItems" : 2e0, "maxItems" : 2.0, "items" : { "type" : "integer", "const" : 3 } }
		},
		"examples" : [{"literal":"[\\\"]"},true,-1e2,null]
	}` + "\r\n ")
	schema, err := jsonschema.Compile(raw, false)
	if err != nil {
		t.Fatal(err)
	}
	result, err := schema.Generate(context.Background(), func() uint64 { return 0 })
	if err != nil || string(result) != `{"member\"\\{}":"[]{}\"\\","enabled":true,"price":-125,"rows":[3,3]}` {
		t.Fatalf("generated document: %s, %v", result, err)
	}
}

func FuzzCompileAndGenerate(f *testing.F) {
	f.Add(orderSchema, true)
	f.Add(`{"type":"object","properties":{"x":{"type":"string","enum":["世界",null]}}}`, false)
	f.Add(" \n"+`{"type":"object","properties":{"a\"{\\b":[{"type":"string"}]} , "examples":[{"complex":["[\\\"]",5,null]}]}`+"\t ", false)
	f.Add(`{"type":"object","$defs":{"recursive":{"$ref":"#/$defs/recursive"}}}`, false)
	f.Fuzz(func(t *testing.T, raw string, strict bool) {
		schema, err := jsonschema.Compile([]byte(raw), strict)
		if err != nil {
			return
		}
		output, err := schema.Generate(context.Background(), func() uint64 { return 7 })
		if err == nil && (!utf8.Valid(output) || !json.Valid(output)) {
			t.Fatalf("successful generation produced invalid JSON: %q", output)
		}
	})
}
