// Package decision generates deterministic synthetic structured decisions.
package decision

import (
	"context"
	"encoding/json"

	"github.com/pacoricci/mock-ai-go/internal/model"
)

const (
	// DefaultModelID identifies the default synthetic decision model.
	DefaultModelID = "mock-decision-model"
	// MaxQuestions bounds the number of questions per decision request.
	MaxQuestions = 256
	// MaxQuestionKeyLength bounds the byte length of each question key.
	MaxQuestionKeyLength = 64
	// MaxChoices bounds the number of options in a choice question.
	MaxChoices = 255
	// MaxScoreLevels bounds the number of levels in a score question.
	MaxScoreLevels = 255
	// MaxAssets bounds the number of image assets per decision request.
	MaxAssets = 64
	// MaxNestingDepth bounds JSON object and array nesting in state, instructions, and criteria.
	MaxNestingDepth = 64
)

// ValidationError describes an invalid decision request parameter.
type ValidationError struct {
	Param   string
	Message string
}

// Error returns the validation failure description.
func (e *ValidationError) Error() string { return e.Message }

// QuestionType identifies a supported System One / Decisions question primitive.
type QuestionType string

const (
	// QuestionTypeNoul evaluates a binary yes/no condition and returns a probability.
	QuestionTypeNoul QuestionType = "noul"
	// QuestionTypeChoice selects one option from an unordered set of categories.
	QuestionTypeChoice QuestionType = "choice"
	// QuestionTypeScore rates the state along an ordered rubric scale.
	QuestionTypeScore QuestionType = "score"
	// QuestionTypeBox locates a target bounding box inside an image.
	QuestionTypeBox QuestionType = "box"
)

// ImageAsset holds a base64-encoded PNG or JPEG image referenced by key.
type ImageAsset struct {
	Type       string
	Format     string
	DataBase64 string
}

// NoulCriteria holds optional true/false guidance for a noul question.
type NoulCriteria struct {
	HasTrue  bool
	True     json.RawMessage
	HasFalse bool
	False    json.RawMessage
}

// Question defines one typed decision question.
type Question struct {
	Type            QuestionType
	HasInstructions bool
	Instructions    json.RawMessage
	HasCriteria     bool
	NoulCriteria    *NoulCriteria
	ChoiceCriteria  map[string]json.RawMessage
	ScoreCriteria   []json.RawMessage
}

// Request contains the state, questions, and optional image assets for evaluation.
type Request struct {
	State     json.RawMessage
	Questions map[string]Question
	Assets    map[string]ImageAsset
}

// BoundingBox represents normalized image coordinates from the top-left corner.
type BoundingBox struct {
	Top    float64
	Bottom float64
	Left   float64
	Right  float64
}

// Answer contains the synthetic result for one decision question.
type Answer struct {
	Type          QuestionType
	Noul          *float64
	Choice        string
	Score         *float64
	Probabilities map[string]float64
	Legend        map[string]json.RawMessage
	Box           *BoundingBox
	Confidence    *float64
}

// Usage reports synthetic token accounting and credit cost for a decision request.
type Usage struct {
	InputTokens  int
	OutputTokens int
	Cost         float64
}

// Result contains caller-owned decision answers and token usage.
type Result struct {
	Answers map[string]Answer
	Usage   Usage
}

// Model evaluates structured decisions for a single decision model.
// Implementations must be safe for concurrent calls. Callers must not mutate
// Request fields until Decide returns. Returned Result values are caller-owned
// and may be mutated freely.
type Model interface {
	Info() model.Info
	Decide(ctx context.Context, req Request) (Result, error)
}
