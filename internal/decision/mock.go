package decision

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/pacoricci/mock-ai-go/internal/model"
)

const (
	basisPointsScale  = 10000
	tokensPerImage    = 256
	hashDomain        = "mock-ai-go/decisions/v1\x00"
	boxMinEdgeBP      = 200
	boxMaxEdgeStartBP = 7000
	boxMinSpanBP      = 1000
	boxMaxSpanBP      = 8500
	boxMaxEndBP       = 9800
	boxMinConfBP      = 5000
	boxMaxConfBP      = 9900
)

// MockModel is an immutable, stateless decision generator safe for concurrent use.
type MockModel struct {
	info model.Info
}

// NewMockModel constructs a decision model with a valid UTF-8 identifier.
// An empty ID selects DefaultModelID.
func NewMockModel(id string) (*MockModel, error) {
	if id == "" {
		id = DefaultModelID
	}
	if strings.TrimSpace(id) == "" {
		return nil, fmt.Errorf("decision model ID must not be blank")
	}
	if !utf8.ValidString(id) {
		return nil, fmt.Errorf("decision model ID must be valid UTF-8")
	}
	return &MockModel{
		info: model.Info{
			ID:   id,
			Kind: model.KindDecision,
		},
	}, nil
}

// Info returns the metadata identifying this decision model.
func (m *MockModel) Info() model.Info { return m.info }

type preparedQuestion struct {
	key            string
	question       Question
	canonicalBytes []byte
	choiceKeys     []string
	scoreLegends   []json.RawMessage
}

// Decide validates the entire request before generating deterministic answers.
// Each answer depends only on the model ID, canonical state, canonical assets,
// question key, and canonical question definition.
func (m *MockModel) Decide(ctx context.Context, req Request) (Result, error) {
	if err := ctx.Err(); err != nil {
		return Result{}, err
	}

	var stringRefs []string
	canonicalState, err := validateAndCanonicalizeValue("state", req.State, false, &stringRefs)
	if err != nil {
		return Result{}, err
	}

	if len(req.Questions) == 0 || len(req.Questions) > MaxQuestions {
		return Result{}, &ValidationError{
			Param:   "questions",
			Message: fmt.Sprintf("questions must contain between 1 and %d entries", MaxQuestions),
		}
	}

	questionKeys := slices.Sorted(maps.Keys(req.Questions))
	prepared := make([]preparedQuestion, 0, len(questionKeys))
	totalQuestionBytes := 0
	for _, key := range questionKeys {
		if !isValidQuestionKey(key) {
			return Result{}, &ValidationError{
				Param:   "questions." + key,
				Message: fmt.Sprintf("question key %q must be 1-%d ASCII letters, digits, underscores, or hyphens", key, MaxQuestionKeyLength),
			}
		}
		pq, prepErr := prepareQuestion(key, req.Questions[key], &stringRefs)
		if prepErr != nil {
			return Result{}, prepErr
		}
		totalQuestionBytes += len(pq.canonicalBytes)
		prepared = append(prepared, pq)
	}

	canonicalAssets, err := validateAndCanonicalizeAssets(req.Assets, stringRefs)
	if err != nil {
		return Result{}, err
	}

	answers := make(map[string]Answer, len(prepared))
	for _, pq := range prepared {
		if err := ctx.Err(); err != nil {
			return Result{}, err
		}
		answers[pq.key] = m.evaluateQuestion(canonicalState, canonicalAssets, pq)
	}

	textBytes := len(canonicalState) + totalQuestionBytes
	inputTokens := max(1, (textBytes+3)/4+len(req.Assets)*tokensPerImage)

	return Result{
		Answers: answers,
		Usage: Usage{
			InputTokens:  inputTokens,
			OutputTokens: 0,
			Cost:         0,
		},
	}, nil
}

func isValidQuestionKey(key string) bool {
	if key == "" || len(key) > MaxQuestionKeyLength {
		return false
	}
	for i := 0; i < len(key); i++ {
		c := key[i]
		isLetter := (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
		isDigit := c >= '0' && c <= '9'
		if !isLetter && !isDigit && c != '_' && c != '-' {
			return false
		}
	}
	return true
}

func prepareQuestion(key string, q Question, stringRefs *[]string) (preparedQuestion, error) {
	paramPrefix := "questions." + key
	pq := preparedQuestion{
		key:      key,
		question: q,
	}

	var buf bytes.Buffer
	buf.WriteString(`{"type":`)
	writeJSONString(&buf, string(q.Type))

	switch q.Type {
	case QuestionTypeNoul:
		if q.HasInstructions {
			canonInstr, err := validateAndCanonicalizeValue(paramPrefix+".instructions", q.Instructions, true, stringRefs)
			if err != nil {
				return preparedQuestion{}, err
			}
			buf.WriteString(`,"instructions":`)
			buf.Write(canonInstr)
		}
		if q.HasCriteria && q.NoulCriteria != nil {
			buf.WriteString(`,"criteria":{`)
			wrote := false
			if q.NoulCriteria.HasFalse {
				canonFalse, err := validateAndCanonicalizeValue(paramPrefix+".criteria.false", q.NoulCriteria.False, true, stringRefs)
				if err != nil {
					return preparedQuestion{}, err
				}
				buf.WriteString(`"false":`)
				buf.Write(canonFalse)
				wrote = true
			}
			if q.NoulCriteria.HasTrue {
				canonTrue, err := validateAndCanonicalizeValue(paramPrefix+".criteria.true", q.NoulCriteria.True, true, stringRefs)
				if err != nil {
					return preparedQuestion{}, err
				}
				if wrote {
					buf.WriteByte(',')
				}
				buf.WriteString(`"true":`)
				buf.Write(canonTrue)
			}
			buf.WriteByte('}')
		}

	case QuestionTypeChoice:
		if q.HasInstructions {
			canonInstr, err := validateAndCanonicalizeValue(paramPrefix+".instructions", q.Instructions, true, stringRefs)
			if err != nil {
				return preparedQuestion{}, err
			}
			buf.WriteString(`,"instructions":`)
			buf.Write(canonInstr)
		}
		if !q.HasCriteria || len(q.ChoiceCriteria) == 0 || len(q.ChoiceCriteria) > MaxChoices {
			return preparedQuestion{}, &ValidationError{
				Param:   paramPrefix + ".criteria",
				Message: fmt.Sprintf("choice question %q criteria must be an object with 1-%d entries", key, MaxChoices),
			}
		}
		choiceKeys := slices.Sorted(maps.Keys(q.ChoiceCriteria))
		buf.WriteString(`,"criteria":{`)
		for i, choiceKey := range choiceKeys {
			if choiceKey == "" {
				return preparedQuestion{}, &ValidationError{
					Param:   paramPrefix + ".criteria",
					Message: fmt.Sprintf("choice question %q criteria keys must not be empty", key),
				}
			}
			canonVal, err := validateAndCanonicalizeValue(paramPrefix+".criteria."+choiceKey, q.ChoiceCriteria[choiceKey], true, stringRefs)
			if err != nil {
				return preparedQuestion{}, err
			}
			if i > 0 {
				buf.WriteByte(',')
			}
			writeJSONString(&buf, choiceKey)
			buf.WriteByte(':')
			buf.Write(canonVal)
		}
		buf.WriteByte('}')
		pq.choiceKeys = choiceKeys

	case QuestionTypeScore:
		if q.HasInstructions {
			canonInstr, err := validateAndCanonicalizeValue(paramPrefix+".instructions", q.Instructions, true, stringRefs)
			if err != nil {
				return preparedQuestion{}, err
			}
			buf.WriteString(`,"instructions":`)
			buf.Write(canonInstr)
		}
		if !q.HasCriteria || len(q.ScoreCriteria) == 0 || len(q.ScoreCriteria) > MaxScoreLevels {
			return preparedQuestion{}, &ValidationError{
				Param:   paramPrefix + ".criteria",
				Message: fmt.Sprintf("score question %q criteria must be an array with 1-%d entries", key, MaxScoreLevels),
			}
		}
		legends := make([]json.RawMessage, len(q.ScoreCriteria))
		buf.WriteString(`,"criteria":[`)
		for i, rawLevel := range q.ScoreCriteria {
			canonLevel, err := validateAndCanonicalizeValue(fmt.Sprintf("%s.criteria[%d]", paramPrefix, i), rawLevel, false, stringRefs)
			if err != nil {
				return preparedQuestion{}, err
			}
			if i > 0 {
				buf.WriteByte(',')
			}
			buf.Write(canonLevel)
			legends[i] = slices.Clone(canonLevel)
		}
		buf.WriteByte(']')
		pq.scoreLegends = legends

	case QuestionTypeBox:
		if q.HasCriteria {
			return preparedQuestion{}, &ValidationError{
				Param:   paramPrefix + ".criteria",
				Message: fmt.Sprintf("box question %q must not include criteria", key),
			}
		}
		if !q.HasInstructions {
			return preparedQuestion{}, &ValidationError{
				Param:   paramPrefix + ".instructions",
				Message: fmt.Sprintf("box question %q requires instructions", key),
			}
		}
		canonInstr, err := validateAndCanonicalizeValue(paramPrefix+".instructions", q.Instructions, false, stringRefs)
		if err != nil {
			return preparedQuestion{}, err
		}
		buf.WriteString(`,"instructions":`)
		buf.Write(canonInstr)

	default:
		return preparedQuestion{}, &ValidationError{
			Param:   paramPrefix + ".type",
			Message: fmt.Sprintf("question %q has unsupported type %q; expected noul, choice, score, or box", key, q.Type),
		}
	}

	buf.WriteByte('}')
	pq.canonicalBytes = buf.Bytes()
	return pq, nil
}

func validateAndCanonicalizeAssets(assets map[string]ImageAsset, stringRefs []string) ([]byte, error) {
	if len(assets) == 0 {
		return nil, nil
	}
	if len(assets) > MaxAssets {
		return nil, &ValidationError{
			Param:   "assets",
			Message: fmt.Sprintf("assets must not contain more than %d entries", MaxAssets),
		}
	}

	keys := slices.Sorted(maps.Keys(assets))
	var buf bytes.Buffer
	buf.WriteByte('{')
	for i, key := range keys {
		if strings.TrimSpace(key) == "" {
			return nil, &ValidationError{
				Param:   "assets",
				Message: "asset keys must not be empty or whitespace",
			}
		}
		asset := assets[key]
		if asset.Type != "" && asset.Type != "image" {
			return nil, &ValidationError{
				Param:   "assets." + key + ".type",
				Message: fmt.Sprintf("asset %q type must be \"image\"", key),
			}
		}
		switch asset.Format {
		case "png", "jpg", "jpeg":
		default:
			return nil, &ValidationError{
				Param:   "assets." + key + ".format",
				Message: fmt.Sprintf("asset %q format must be png, jpg, or jpeg", key),
			}
		}
		if !isStrictStdBase64(asset.DataBase64) {
			return nil, &ValidationError{
				Param:   "assets." + key + ".data_base64",
				Message: fmt.Sprintf("asset %q data_base64 must be non-empty standard padded base64 without whitespace or data URI prefix", key),
			}
		}
		referenced := false
		for _, text := range stringRefs {
			if strings.Contains(text, key) {
				referenced = true
				break
			}
		}
		if !referenced {
			return nil, &ValidationError{
				Param:   "assets." + key,
				Message: fmt.Sprintf("asset %q is not referenced in state, instructions, or criteria", key),
			}
		}

		if i > 0 {
			buf.WriteByte(',')
		}
		writeJSONString(&buf, key)
		buf.WriteString(`:{"format":`)
		writeJSONString(&buf, asset.Format)
		buf.WriteString(`,"data_base64":`)
		writeJSONString(&buf, asset.DataBase64)
		buf.WriteByte('}')
	}
	buf.WriteByte('}')
	return buf.Bytes(), nil
}

func isStrictStdBase64(s string) bool {
	if s == "" || len(s)%4 != 0 {
		return false
	}
	padding := 0
	for i := 0; i < len(s); i++ {
		c := s[i]
		isAlphaNum := (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')
		if isAlphaNum || c == '+' || c == '/' {
			if padding > 0 {
				return false
			}
			continue
		}
		if c == '=' {
			padding++
			if padding > 2 || i < len(s)-2 {
				return false
			}
			continue
		}
		return false
	}
	_, err := base64.StdEncoding.DecodeString(s)
	return err == nil
}

func validateAndCanonicalizeValue(param string, raw json.RawMessage, allowNull bool, stringRefs *[]string) ([]byte, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return nil, &ValidationError{Param: param, Message: param + " is required"}
	}

	decoder := json.NewDecoder(bytes.NewReader(trimmed))
	decoder.UseNumber()
	var parsed any
	if err := decoder.Decode(&parsed); err != nil {
		return nil, &ValidationError{Param: param, Message: fmt.Sprintf("%s contains invalid JSON", param)}
	}
	if err := decoder.Decode(&struct{}{}); err != io.EOF {
		return nil, &ValidationError{Param: param, Message: fmt.Sprintf("%s must contain a single JSON value", param)}
	}

	switch parsed.(type) {
	case nil:
		if !allowNull {
			return nil, &ValidationError{Param: param, Message: fmt.Sprintf("%s must be a string, object, or array", param)}
		}
		return []byte("null"), nil
	case string, map[string]any, []any:
	default:
		if allowNull {
			return nil, &ValidationError{Param: param, Message: fmt.Sprintf("%s must be a string, object, array, or null", param)}
		}
		return nil, &ValidationError{Param: param, Message: fmt.Sprintf("%s must be a string, object, or array", param)}
	}

	if err := checkDepthAndCollectStrings(param, parsed, 0, stringRefs); err != nil {
		return nil, err
	}

	var buf bytes.Buffer
	writeCanonicalJSON(&buf, parsed)
	return buf.Bytes(), nil
}

func checkDepthAndCollectStrings(param string, value any, depth int, stringRefs *[]string) error {
	switch v := value.(type) {
	case string:
		*stringRefs = append(*stringRefs, v)
		return nil
	case map[string]any:
		nextDepth := depth + 1
		if nextDepth > MaxNestingDepth {
			return &ValidationError{
				Param:   param,
				Message: fmt.Sprintf("%s exceeds maximum nesting depth of %d", param, MaxNestingDepth),
			}
		}
		for _, k := range slices.Sorted(maps.Keys(v)) {
			if err := checkDepthAndCollectStrings(param, v[k], nextDepth, stringRefs); err != nil {
				return err
			}
		}
		return nil
	case []any:
		nextDepth := depth + 1
		if nextDepth > MaxNestingDepth {
			return &ValidationError{
				Param:   param,
				Message: fmt.Sprintf("%s exceeds maximum nesting depth of %d", param, MaxNestingDepth),
			}
		}
		for _, item := range v {
			if err := checkDepthAndCollectStrings(param, item, nextDepth, stringRefs); err != nil {
				return err
			}
		}
		return nil
	default:
		return nil
	}
}

func writeCanonicalJSON(buf *bytes.Buffer, value any) {
	switch v := value.(type) {
	case nil:
		buf.WriteString("null")
	case bool:
		if v {
			buf.WriteString("true")
		} else {
			buf.WriteString("false")
		}
	case json.Number:
		buf.WriteString(v.String())
	case string:
		writeJSONString(buf, v)
	case []any:
		buf.WriteByte('[')
		for i, item := range v {
			if i > 0 {
				buf.WriteByte(',')
			}
			writeCanonicalJSON(buf, item)
		}
		buf.WriteByte(']')
	case map[string]any:
		buf.WriteByte('{')
		for i, k := range slices.Sorted(maps.Keys(v)) {
			if i > 0 {
				buf.WriteByte(',')
			}
			writeJSONString(buf, k)
			buf.WriteByte(':')
			writeCanonicalJSON(buf, v[k])
		}
		buf.WriteByte('}')
	}
}

func writeJSONString(buf *bytes.Buffer, s string) {
	encoded, _ := json.Marshal(s)
	buf.Write(encoded)
}

type hashStream struct {
	block  [sha256.Size + 8]byte
	digest [sha256.Size]byte
	index  uint64
	offset int
}

func newHashStream(modelID string, canonicalState, canonicalAssets []byte, questionKey string, canonicalQuestion []byte) *hashStream {
	h := sha256.New()
	_, _ = h.Write([]byte(hashDomain))
	writeLenPrefixed(h, []byte(modelID))
	writeLenPrefixed(h, canonicalState)
	writeLenPrefixed(h, canonicalAssets)
	writeLenPrefixed(h, []byte(questionKey))
	writeLenPrefixed(h, canonicalQuestion)

	stream := &hashStream{offset: sha256.Size}
	h.Sum(stream.block[:0])
	return stream
}

func writeLenPrefixed(w io.Writer, data []byte) {
	var size [8]byte
	binary.LittleEndian.PutUint64(size[:], uint64(len(data)))
	_, _ = w.Write(size[:])
	_, _ = w.Write(data)
}

func (s *hashStream) nextUint64() uint64 {
	if s.offset >= sha256.Size {
		binary.LittleEndian.PutUint64(s.block[sha256.Size:], s.index)
		s.digest = sha256.Sum256(s.block[:])
		s.index++
		s.offset = 0
	}
	v := binary.LittleEndian.Uint64(s.digest[s.offset:])
	s.offset += 8
	return v
}

// nextUnitOpen returns a deterministic float64 strictly in (0, 1).
func (s *hashStream) nextUnitOpen() float64 {
	// Use top 53 bits for full IEEE-754 mantissa precision without hitting 0 or 1.
	bits := s.nextUint64() >> 11
	return (float64(bits) + 0.5) / float64(uint64(1)<<53)
}

func (s *hashStream) nextRangeInt(low, high int) int {
	if high <= low {
		return low
	}
	span := uint64(high - low + 1)
	return low + int(s.nextUint64()%span)
}

func (m *MockModel) evaluateQuestion(canonicalState, canonicalAssets []byte, pq preparedQuestion) Answer {
	rng := newHashStream(m.info.ID, canonicalState, canonicalAssets, pq.key, pq.canonicalBytes)

	switch pq.question.Type {
	case QuestionTypeNoul:
		value := round4(float64(rng.nextRangeInt(0, basisPointsScale)) / basisPointsScale)
		return Answer{
			Type: QuestionTypeNoul,
			Noul: &value,
		}

	case QuestionTypeChoice:
		return evaluateChoice(rng, pq.choiceKeys)

	case QuestionTypeScore:
		return evaluateScore(rng, pq.scoreLegends)

	case QuestionTypeBox:
		return evaluateBox(rng)

	default:
		return Answer{Type: pq.question.Type}
	}
}

func evaluateChoice(rng *hashStream, keys []string) Answer {
	count := len(keys)
	if count == 1 {
		conf := 1.0
		return Answer{
			Type:          QuestionTypeChoice,
			Choice:        keys[0],
			Probabilities: map[string]float64{keys[0]: 1.0},
			Confidence:    &conf,
		}
	}

	favored := rng.nextRangeInt(0, count-1)
	weights := make([]float64, count)
	for i := range count {
		weights[i] = -math.Log(rng.nextUnitOpen())
	}
	weights[favored] *= 2.5

	bps := normalizeBasisPoints(weights)
	probs := make(map[string]float64, count)
	bestIdx := 0
	for i, key := range keys {
		probs[key] = float64(bps[i]) / basisPointsScale
		if bps[i] > bps[bestIdx] {
			bestIdx = i
		}
	}
	conf := normalizedConfidence(bps)
	return Answer{
		Type:          QuestionTypeChoice,
		Choice:        keys[bestIdx],
		Probabilities: probs,
		Confidence:    &conf,
	}
}

func evaluateScore(rng *hashStream, legends []json.RawMessage) Answer {
	count := len(legends)
	legendMap := make(map[string]json.RawMessage, count)
	for i, raw := range legends {
		legendMap[strconv.Itoa(i)] = slices.Clone(raw)
	}
	if count == 1 {
		score := 0.0
		conf := 1.0
		return Answer{
			Type:          QuestionTypeScore,
			Score:         &score,
			Probabilities: map[string]float64{"0": 1.0},
			Legend:        legendMap,
			Confidence:    &conf,
		}
	}

	center := rng.nextUnitOpen() * float64(count-1)
	sigma := 0.35 + rng.nextUnitOpen()*0.80
	weights := make([]float64, count)
	for i := range count {
		delta := (float64(i) - center) / sigma
		jitter := 0.7 + 0.6*rng.nextUnitOpen()
		weights[i] = math.Exp(-0.5*delta*delta) * jitter
	}

	bps := normalizeBasisPoints(weights)
	probs := make(map[string]float64, count)
	expected := 0.0
	for i, bp := range bps {
		p := float64(bp) / basisPointsScale
		probs[strconv.Itoa(i)] = p
		expected += float64(i) * p
	}
	score := math.Min(float64(count-1), math.Max(0, round4(expected)))
	conf := normalizedConfidence(bps)

	return Answer{
		Type:          QuestionTypeScore,
		Score:         &score,
		Probabilities: probs,
		Legend:        legendMap,
		Confidence:    &conf,
	}
}

func evaluateBox(rng *hashStream) Answer {
	topBP := rng.nextRangeInt(boxMinEdgeBP, boxMaxEdgeStartBP)
	maxHeightBP := min(boxMaxSpanBP, boxMaxEndBP-topBP)
	heightBP := rng.nextRangeInt(boxMinSpanBP, maxHeightBP)
	bottomBP := topBP + heightBP

	leftBP := rng.nextRangeInt(boxMinEdgeBP, boxMaxEdgeStartBP)
	maxWidthBP := min(boxMaxSpanBP, boxMaxEndBP-leftBP)
	widthBP := rng.nextRangeInt(boxMinSpanBP, maxWidthBP)
	rightBP := leftBP + widthBP

	conf := float64(rng.nextRangeInt(boxMinConfBP, boxMaxConfBP)) / basisPointsScale
	return Answer{
		Type: QuestionTypeBox,
		Box: &BoundingBox{
			Top:    float64(topBP) / basisPointsScale,
			Bottom: float64(bottomBP) / basisPointsScale,
			Left:   float64(leftBP) / basisPointsScale,
			Right:  float64(rightBP) / basisPointsScale,
		},
		Confidence: &conf,
	}
}

// normalizeBasisPoints converts positive weights to non-negative integers
// summing to basisPointsScale using the largest-remainder method.
func normalizeBasisPoints(weights []float64) []int {
	total := 0.0
	for _, w := range weights {
		total += w
	}
	bps := make([]int, len(weights))
	if total <= 0 {
		base := basisPointsScale / len(weights)
		rem := basisPointsScale - base*len(weights)
		for i := range bps {
			bps[i] = base
			if i < rem {
				bps[i]++
			}
		}
		return bps
	}

	type remainder struct {
		index int
		frac  float64
	}
	rems := make([]remainder, len(weights))
	assigned := 0
	for i, w := range weights {
		exact := (w / total) * basisPointsScale
		floor := int(math.Floor(exact))
		bps[i] = floor
		assigned += floor
		rems[i] = remainder{index: i, frac: exact - float64(floor)}
	}
	slices.SortFunc(rems, func(a, b remainder) int {
		if a.frac > b.frac {
			return -1
		}
		if a.frac < b.frac {
			return 1
		}
		return a.index - b.index
	})
	for i := 0; i < basisPointsScale-assigned; i++ {
		bps[rems[i].index]++
	}
	return bps
}

func normalizedConfidence(bps []int) float64 {
	if len(bps) <= 1 {
		return 1.0
	}
	entropy := 0.0
	for _, bp := range bps {
		if bp == 0 {
			continue
		}
		p := float64(bp) / basisPointsScale
		entropy -= p * math.Log(p)
	}
	maxEntropy := math.Log(float64(len(bps)))
	conf := 1.0 - entropy/maxEntropy
	return math.Min(1.0, math.Max(0.0, round4(conf)))
}

func round4(v float64) float64 {
	return math.Round(v*basisPointsScale) / basisPointsScale
}
