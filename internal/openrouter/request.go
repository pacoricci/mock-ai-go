package openrouter

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"slices"
	"unicode/utf8"

	"github.com/pacoricci/mock-ai-go/internal/decision"
)

const (
	maxRequestBytes     = 1 << 20
	maxIdentifierLength = 256
)

type decodedRequest struct {
	modelID  string
	decision decision.Request
}

func decodeDecisionsRequest(data []byte) (decodedRequest, error) {
	fields, err := decodeSingleObject(data)
	if err != nil {
		return decodedRequest{}, err
	}

	var (
		modelID      string
		hasModel     bool
		rawState     json.RawMessage
		hasState     bool
		rawQuestions json.RawMessage
		hasQuestions bool
		rawAssets    json.RawMessage
		hasAssets    bool
	)

	for _, name := range slices.Sorted(maps.Keys(fields)) {
		raw := bytes.TrimSpace(fields[name])
		switch name {
		case "model":
			hasModel = true
			if err := json.Unmarshal(raw, &modelID); err != nil || isNullJSON(raw) {
				return decodedRequest{}, fmt.Errorf("model must be a string")
			}
		case "state":
			hasState = true
			rawState = raw
		case "questions":
			hasQuestions = true
			rawQuestions = raw
		case "assets":
			if !isNullJSON(raw) {
				hasAssets = true
				rawAssets = raw
			}
		case "provider":
			if err := validateOptionalObject("provider", raw); err != nil {
				return decodedRequest{}, err
			}
		case "trace":
			if err := validateOptionalObject("trace", raw); err != nil {
				return decodedRequest{}, err
			}
		case "session_id":
			if err := validateOptionalBoundedString("session_id", raw, maxIdentifierLength); err != nil {
				return decodedRequest{}, err
			}
		case "user":
			if err := validateOptionalBoundedString("user", raw, maxIdentifierLength); err != nil {
				return decodedRequest{}, err
			}
		default:
			return decodedRequest{}, fmt.Errorf("unsupported parameter: %s", name)
		}
	}

	if !hasModel || modelID == "" {
		return decodedRequest{}, fmt.Errorf("model is required")
	}
	if !hasState {
		return decodedRequest{}, fmt.Errorf("state is required")
	}
	if !hasQuestions {
		return decodedRequest{}, fmt.Errorf("questions is required")
	}

	questions, err := decodeQuestions(rawQuestions)
	if err != nil {
		return decodedRequest{}, err
	}

	var assets map[string]decision.ImageAsset
	if hasAssets {
		assets, err = decodeAssets(rawAssets)
		if err != nil {
			return decodedRequest{}, err
		}
	}

	return decodedRequest{
		modelID: modelID,
		decision: decision.Request{
			State:     rawState,
			Questions: questions,
			Assets:    assets,
		},
	}, nil
}

func decodeQuestions(raw json.RawMessage) (map[string]decision.Question, error) {
	if isNullJSON(raw) {
		return nil, fmt.Errorf("questions must be an object")
	}
	rawMap, err := decodeSingleObject(raw)
	if err != nil {
		return nil, fmt.Errorf("questions must be an object")
	}

	questions := make(map[string]decision.Question, len(rawMap))
	for _, key := range slices.Sorted(maps.Keys(rawMap)) {
		q, err := decodeQuestion(key, rawMap[key])
		if err != nil {
			return nil, err
		}
		questions[key] = q
	}
	return questions, nil
}

func decodeQuestion(key string, raw json.RawMessage) (decision.Question, error) {
	trimmed := bytes.TrimSpace(raw)
	if isNullJSON(trimmed) {
		return decision.Question{}, fmt.Errorf("questions.%s must be an object", key)
	}
	fields, err := decodeSingleObject(trimmed)
	if err != nil {
		return decision.Question{}, fmt.Errorf("questions.%s must be an object", key)
	}

	var (
		qType           string
		hasType         bool
		rawInstructions json.RawMessage
		hasInstructions bool
		rawCriteria     json.RawMessage
		hasCriteria     bool
	)

	for _, name := range slices.Sorted(maps.Keys(fields)) {
		val := bytes.TrimSpace(fields[name])
		switch name {
		case "type":
			hasType = true
			if err := json.Unmarshal(val, &qType); err != nil || isNullJSON(val) {
				return decision.Question{}, fmt.Errorf("questions.%s.type must be a string", key)
			}
		case "instructions":
			hasInstructions = true
			rawInstructions = val
		case "criteria":
			hasCriteria = true
			rawCriteria = val
		default:
			return decision.Question{}, fmt.Errorf("questions.%s contains unsupported field %q", key, name)
		}
	}

	if !hasType || qType == "" {
		return decision.Question{}, fmt.Errorf("questions.%s.type is required", key)
	}

	question := decision.Question{
		Type:            decision.QuestionType(qType),
		HasInstructions: hasInstructions,
		Instructions:    rawInstructions,
		HasCriteria:     hasCriteria,
	}

	switch question.Type {
	case decision.QuestionTypeNoul:
		if hasCriteria && !isNullJSON(rawCriteria) {
			criteria, err := decodeNoulCriteria(key, rawCriteria)
			if err != nil {
				return decision.Question{}, err
			}
			question.NoulCriteria = criteria
		}
	case decision.QuestionTypeChoice:
		if hasCriteria {
			if isNullJSON(rawCriteria) {
				return decision.Question{}, fmt.Errorf("questions.%s.criteria must be an object", key)
			}
			choiceMap, err := decodeSingleObject(rawCriteria)
			if err != nil {
				return decision.Question{}, fmt.Errorf("questions.%s.criteria must be an object", key)
			}
			question.ChoiceCriteria = choiceMap
		}
	case decision.QuestionTypeScore:
		if hasCriteria {
			if isNullJSON(rawCriteria) {
				return decision.Question{}, fmt.Errorf("questions.%s.criteria must be an array", key)
			}
			var levels []json.RawMessage
			if err := json.Unmarshal(rawCriteria, &levels); err != nil {
				return decision.Question{}, fmt.Errorf("questions.%s.criteria must be an array", key)
			}
			question.ScoreCriteria = levels
		}
	case decision.QuestionTypeBox:
		// Validation of instructions and absence of criteria is handled by decision.Model.
	default:
		return decision.Question{}, fmt.Errorf("questions.%s.type %q is unsupported; expected noul, choice, score, or box", key, qType)
	}

	return question, nil
}

func decodeNoulCriteria(key string, raw json.RawMessage) (*decision.NoulCriteria, error) {
	fields, err := decodeSingleObject(raw)
	if err != nil {
		return nil, fmt.Errorf("questions.%s.criteria must be an object", key)
	}
	criteria := &decision.NoulCriteria{}
	for _, name := range slices.Sorted(maps.Keys(fields)) {
		val := bytes.TrimSpace(fields[name])
		switch name {
		case "true":
			criteria.HasTrue = true
			criteria.True = val
		case "false":
			criteria.HasFalse = true
			criteria.False = val
		default:
			return nil, fmt.Errorf("questions.%s.criteria contains unsupported field %q", key, name)
		}
	}
	return criteria, nil
}

func decodeAssets(raw json.RawMessage) (map[string]decision.ImageAsset, error) {
	rawMap, err := decodeSingleObject(raw)
	if err != nil {
		return nil, fmt.Errorf("assets must be an object")
	}

	assets := make(map[string]decision.ImageAsset, len(rawMap))
	for _, key := range slices.Sorted(maps.Keys(rawMap)) {
		trimmed := bytes.TrimSpace(rawMap[key])
		if isNullJSON(trimmed) {
			return nil, fmt.Errorf("assets.%s must be an object", key)
		}
		fields, err := decodeSingleObject(trimmed)
		if err != nil {
			return nil, fmt.Errorf("assets.%s must be an object", key)
		}

		var asset decision.ImageAsset
		for _, field := range slices.Sorted(maps.Keys(fields)) {
			val := bytes.TrimSpace(fields[field])
			switch field {
			case "type":
				if isNullJSON(val) || json.Unmarshal(val, &asset.Type) != nil {
					return nil, fmt.Errorf("assets.%s.type must be a string", key)
				}
			case "format":
				if isNullJSON(val) || json.Unmarshal(val, &asset.Format) != nil {
					return nil, fmt.Errorf("assets.%s.format must be a string", key)
				}
			case "data_base64":
				if isNullJSON(val) || json.Unmarshal(val, &asset.DataBase64) != nil {
					return nil, fmt.Errorf("assets.%s.data_base64 must be a string", key)
				}
			default:
				return nil, fmt.Errorf("assets.%s contains unsupported field %q", key, field)
			}
		}
		assets[key] = asset
	}
	return assets, nil
}

func validateOptionalObject(name string, raw json.RawMessage) error {
	if isNullJSON(raw) {
		return nil
	}
	if _, err := decodeSingleObject(raw); err != nil {
		return fmt.Errorf("%s must be an object", name)
	}
	return nil
}

func validateOptionalBoundedString(name string, raw json.RawMessage, maxLen int) error {
	if isNullJSON(raw) {
		return nil
	}
	var value string
	if err := json.Unmarshal(raw, &value); err != nil {
		return fmt.Errorf("%s must be a string", name)
	}
	if utf8.RuneCountInString(value) > maxLen {
		return fmt.Errorf("%s must not exceed %d characters", name, maxLen)
	}
	return nil
}

func decodeSingleObject(data []byte) (map[string]json.RawMessage, error) {
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 {
		return nil, fmt.Errorf("request body must not be empty")
	}
	if trimmed[0] != '{' {
		return nil, fmt.Errorf("JSON value must be an object")
	}
	decoder := json.NewDecoder(bytes.NewReader(trimmed))
	var obj map[string]json.RawMessage
	if err := decoder.Decode(&obj); err != nil {
		return nil, fmt.Errorf("invalid JSON object")
	}
	if err := decoder.Decode(&struct{}{}); err != io.EOF {
		return nil, fmt.Errorf("request body must contain a single JSON object")
	}
	if obj == nil {
		return nil, fmt.Errorf("JSON value must be an object")
	}
	return obj, nil
}

func isNullJSON(raw json.RawMessage) bool {
	return bytes.Equal(bytes.TrimSpace(raw), []byte("null"))
}
