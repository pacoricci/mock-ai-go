// Package jsonschema compiles a bounded JSON Schema subset for deterministic mock output.
package jsonschema

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/url"
	"strconv"
	"strings"
	"unicode/utf8"
)

const (
	maxSchemaBytes = 64 << 10
	maxNodes       = 4096
	maxDepth       = 32
	maxItems       = 256
	maxString      = 4096
	maxOutputBytes = 1 << 20
)

// Error identifies an invalid or unsupported schema at a JSON Pointer path.
type Error struct {
	// Path is the JSON Pointer to the offending part of the schema.
	Path string
	// Message describes the unsupported or invalid input.
	Message string
}

// Error returns the schema path and diagnostic message.
func (e *Error) Error() string { return e.Path + ": " + e.Message }

// Schema is an immutable compiled schema, safe for concurrent generation.
type Schema struct {
	root *node
}

type property struct {
	key  string
	node *node
}

type node struct {
	kind       string
	nullable   bool
	properties []property
	items      *node
	branches   []*node
	values     []json.RawMessage
	numbers    *numericBounds
	minSize    int
	maxSize    int
}

type compiler struct {
	definitions map[string]json.RawMessage
	strict      bool
	nodes       int
	active      map[string]bool
	targets     map[string]json.RawMessage
}

// Compile builds a self-contained immutable plan. Strict schemas require every object
// property to be required and additionalProperties to be false. Recursive refs,
// unsupported constraints, and schemas exceeding the documented bounds fail.
func Compile(raw json.RawMessage, strict bool) (*Schema, error) {
	if len(raw) > maxSchemaBytes {
		return nil, schemaError("#", "schema exceeds 64 KiB")
	}
	if !utf8.Valid(raw) {
		return nil, schemaError("#", "schema must be valid UTF-8")
	}
	if !json.Valid(raw) {
		return nil, schemaError("#", "invalid JSON schema")
	}
	c := compiler{strict: strict}
	n, err := c.compile(bytes.Clone(raw), "#", 0)
	if err != nil {
		return nil, err
	}
	if n.kind != "object" || n.nullable || len(n.branches) != 0 {
		return nil, schemaError("#", "root must be an object")
	}
	return &Schema{root: n}, nil
}

func schemaError(path, message string) error { return &Error{Path: path, Message: message} }

func pointer(path, key string) string {
	return path + "/" + strings.ReplaceAll(strings.ReplaceAll(key, "~", "~0"), "/", "~1")
}

// ReadObject reads members in declaration order from an already validated JSON document.
func readObject(raw json.RawMessage, path string) (map[string]json.RawMessage, []string, error) {
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 || raw[0] != '{' {
		return nil, nil, schemaError(path, "expected an object")
	}
	fields := make(map[string]json.RawMessage)
	var names []string
	for raw = bytes.TrimSpace(raw[1:]); raw[0] != '}'; {
		end := stringEnd(raw, 0)
		name := string(raw[1 : end-1])
		if strings.ContainsRune(name, '\\') {
			if err := json.Unmarshal(raw[:end], &name); err != nil {
				return nil, nil, schemaError(path, "invalid object member name")
			}
		}
		if fields[name] != nil {
			return nil, nil, schemaError(pointer(path, name), "duplicate member")
		}
		raw = bytes.TrimSpace(raw[end:])
		raw = bytes.TrimSpace(raw[1:])
		end = valueEnd(raw)
		fields[name] = raw[:end]
		names = append(names, name)
		raw = bytes.TrimSpace(raw[end:])
		if raw[0] == ',' {
			raw = bytes.TrimSpace(raw[1:])
		}
	}
	return fields, names, nil
}

func stringEnd(raw []byte, start int) int {
	for index := start + 1; ; index++ {
		switch raw[index] {
		case '\\':
			index++
		case '"':
			return index + 1
		}
	}
}

func valueEnd(raw []byte) int {
	switch raw[0] {
	case '"':
		return stringEnd(raw, 0)
	case '{', '[':
		depth := 1
		for index := 1; ; index++ {
			switch raw[index] {
			case '"':
				index = stringEnd(raw, index) - 1
			case '{', '[':
				depth++
			case '}', ']':
				depth--
				if depth == 0 {
					return index + 1
				}
			}
		}
	default:
		return bytes.IndexAny(raw, ",]} \t\r\n")
	}
}

func (c *compiler) compile(raw json.RawMessage, path string, depth int) (*node, error) {
	c.nodes++
	if depth > maxDepth || c.nodes > maxNodes {
		return nil, schemaError(path, "schema exceeds depth 32 or 4096 expanded nodes")
	}
	fields, names, err := readObject(raw, path)
	if err != nil {
		return nil, err
	}
	for _, key := range names {
		switch key {
		case "type", "properties", "required", "additionalProperties", "items", "enum", "const",
			"anyOf", "$ref", "$defs", "minimum", "maximum", "minLength", "maxLength", "minItems", "maxItems",
			"title", "description", "default", "examples", "$schema":
		default:
			return nil, schemaError(pointer(path, key), "unsupported keyword")
		}
	}
	if rawDefs, exists := fields["$defs"]; exists {
		defPath := pointer(path, "$defs")
		definitions, names, err := readObject(rawDefs, defPath)
		if err != nil {
			return nil, err
		}
		if depth == 0 {
			c.definitions = definitions
		}
		for _, name := range names {
			if _, err := c.compile(definitions[name], pointer(defPath, name), depth+1); err != nil {
				return nil, err
			}
		}
	}
	if rawRef, exists := fields["$ref"]; exists {
		return c.reference(names, rawRef, path, depth)
	}
	if branches, exists := fields["anyOf"]; exists {
		return c.union(names, branches, path, depth)
	}
	n := &node{}
	if err := n.readType(fields["type"], path); err != nil {
		return nil, err
	}
	if err := checkKeywords(names, n.kind, path); err != nil {
		return nil, err
	}
	switch n.kind {
	case "object":
		err = c.object(n, fields, path, depth)
	case "array":
		n.minSize, n.maxSize, err = sizeBounds(fields, "minItems", "maxItems", maxItems, path)
		if err == nil {
			n.items, err = c.compile(fields["items"], pointer(path, "items"), depth+1)
		}
	case "string":
		n.minSize, n.maxSize, err = sizeBounds(fields, "minLength", "maxLength", maxString, path)
	case "integer", "number":
		n.numbers, err = compileNumericBounds(fields, n.kind, path)
	}
	if err != nil {
		return nil, err
	}
	if err := n.readValues(fields, path); err != nil {
		return nil, err
	}
	return n, nil
}

func (n *node) readType(raw json.RawMessage, path string) error {
	if err := json.Unmarshal(raw, &n.kind); err != nil {
		var kinds []string
		if err := json.Unmarshal(raw, &kinds); err != nil || len(kinds) != 2 || kinds[0] == kinds[1] || kinds[0] != "null" && kinds[1] != "null" {
			return schemaError(pointer(path, "type"), "expected a type or one type plus null")
		}
		n.nullable = true
		n.kind = kinds[0]
		if n.kind == "null" {
			n.kind = kinds[1]
		}
	}
	switch n.kind {
	case "object", "array", "string", "integer", "number", "boolean", "null":
		return nil
	default:
		return schemaError(pointer(path, "type"), "unsupported or missing type")
	}
}

func checkKeywords(names []string, kind, path string) error {
	for _, key := range names {
		var expected string
		switch key {
		case "properties", "required", "additionalProperties":
			expected = "object"
		case "items", "minItems", "maxItems":
			expected = "array"
		case "minLength", "maxLength":
			expected = "string"
		case "minimum", "maximum":
			if kind == "integer" {
				continue
			}
			expected = "number"
		}
		if expected != "" && kind != expected {
			return schemaError(pointer(path, key), "keyword does not match type")
		}
	}
	return nil
}

func (c *compiler) object(n *node, fields map[string]json.RawMessage, path string, depth int) error {
	var additional bool
	if raw, exists := fields["additionalProperties"]; exists {
		if string(raw) == "null" || json.Unmarshal(raw, &additional) != nil {
			return schemaError(pointer(path, "additionalProperties"), "expected a boolean")
		}
	} else {
		additional = true
	}
	if c.strict && additional {
		return schemaError(pointer(path, "additionalProperties"), "strict objects require false")
	}
	var required map[string]bool
	if raw, exists := fields["required"]; exists {
		var names []*string
		if json.Unmarshal(raw, &names) != nil || names == nil {
			return schemaError(pointer(path, "required"), "expected an array of property names")
		}
		required = make(map[string]bool, len(names))
		for _, name := range names {
			if name == nil {
				return schemaError(pointer(path, "required"), "property names must be strings")
			}
			if required[*name] {
				return schemaError(pointer(path, "required"), "duplicate required property")
			}
			required[*name] = true
		}
	}
	propertiesPath := pointer(path, "properties")
	var properties map[string]json.RawMessage
	var names []string
	if raw := fields["properties"]; raw != nil {
		var err error
		properties, names, err = readObject(raw, propertiesPath)
		if err != nil {
			return err
		}
		if len(names) > 256 {
			return schemaError(propertiesPath, "more than 256 properties")
		}
	}
	for _, name := range names {
		if c.strict && !required[name] {
			return schemaError(pointer(path, "required"), "strict objects require every property")
		}
		child, err := c.compile(properties[name], pointer(propertiesPath, name), depth+1)
		if err != nil {
			return err
		}
		key, _ := json.Marshal(name)
		n.properties = append(n.properties, property{key: string(key) + ":", node: child})
	}
	for name := range required {
		if properties[name] == nil {
			return schemaError(pointer(path, "required"), "unknown required property")
		}
	}
	return nil
}

func sizeBounds(fields map[string]json.RawMessage, minKey, maxKey string, limit int, path string) (int, int, error) {
	minimum, maximum := 0, limit
	for _, bound := range []struct {
		key   string
		value *int
	}{{minKey, &minimum}, {maxKey, &maximum}} {
		if raw := fields[bound.key]; raw != nil {
			value, ok := parseSize(string(raw), limit)
			if !ok {
				return 0, 0, schemaError(pointer(path, bound.key), fmt.Sprintf("expected integer between 0 and %d", limit))
			}
			*bound.value = value
		}
	}
	if minimum > maximum {
		return 0, 0, schemaError(path, "minimum exceeds maximum")
	}
	return minimum, maximum, nil
}

func (c *compiler) reference(names []string, raw json.RawMessage, path string, depth int) (*node, error) {
	if err := standalone(names, "$ref", path); err != nil {
		return nil, err
	}
	var ref string
	refPath := pointer(path, "$ref")
	if json.Unmarshal(raw, &ref) != nil || !strings.HasPrefix(ref, "#") {
		return nil, schemaError(refPath, "only local #/$defs/ references are supported")
	}
	fragment, err := url.PathUnescape(ref[1:])
	if err != nil || !utf8.ValidString(fragment) {
		return nil, schemaError(refPath, "invalid URI fragment escape")
	}
	if !strings.HasPrefix(fragment, "/$defs/") {
		return nil, schemaError(refPath, "only local #/$defs/ references are supported")
	}
	if c.active[fragment] {
		return nil, schemaError(refPath, "recursive references are unsupported")
	}
	target, err := c.resolve(fragment, refPath)
	if err != nil {
		return nil, err
	}
	if c.active == nil {
		c.active = make(map[string]bool)
	}
	c.active[fragment] = true
	n, err := c.compile(target, "#"+fragment, depth+1)
	delete(c.active, fragment)
	return n, err
}

func (c *compiler) resolve(fragment, path string) (json.RawMessage, error) {
	if target := c.targets[fragment]; target != nil {
		return target, nil
	}
	var resolved json.RawMessage
	for index, part := range strings.Split(strings.TrimPrefix(fragment, "/$defs/"), "/") {
		for index := 0; index < len(part); index++ {
			if part[index] == '~' {
				if index+1 == len(part) || part[index+1] != '0' && part[index+1] != '1' {
					return nil, schemaError(path, "invalid JSON Pointer escape")
				}
				index++
			}
		}
		part = strings.ReplaceAll(strings.ReplaceAll(part, "~1", "/"), "~0", "~")
		if index == 0 {
			resolved = c.definitions[part]
		} else {
			resolved = pointerChild(resolved, part)
		}
		if resolved == nil {
			return nil, schemaError(path, "reference target does not exist")
		}
	}
	if c.targets == nil {
		c.targets = make(map[string]json.RawMessage)
	}
	c.targets[fragment] = resolved
	return resolved, nil
}

func pointerChild(raw json.RawMessage, key string) json.RawMessage {
	if len(raw) == 0 {
		return nil
	}
	switch raw[0] {
	case '{':
		var object map[string]json.RawMessage
		if json.Unmarshal(raw, &object) == nil {
			return object[key]
		}
	case '[':
		var array []json.RawMessage
		index, err := strconv.Atoi(key)
		if err == nil && index >= 0 && strconv.Itoa(index) == key && json.Unmarshal(raw, &array) == nil && index < len(array) {
			return array[index]
		}
	}
	return nil
}

func (c *compiler) union(names []string, raw json.RawMessage, path string, depth int) (*node, error) {
	if err := standalone(names, "anyOf", path); err != nil {
		return nil, err
	}
	var branches []json.RawMessage
	if json.Unmarshal(raw, &branches) != nil || len(branches) == 0 || len(branches) > 256 {
		return nil, schemaError(pointer(path, "anyOf"), "expected 1 to 256 branches")
	}
	n := &node{}
	for index, rawBranch := range branches {
		branch, err := c.compile(rawBranch, fmt.Sprintf("%s/anyOf/%d", path, index), depth+1)
		if err != nil {
			return nil, err
		}
		n.branches = append(n.branches, branch)
	}
	return n, nil
}

func standalone(names []string, keyword, path string) error {
	for _, key := range names {
		switch key {
		case keyword, "$defs", "title", "description", "default", "examples", "$schema":
		default:
			return schemaError(pointer(path, key), "constraints alongside "+keyword+" are unsupported")
		}
	}
	return nil
}
