// Package openrouter implements the OpenRouter Decisions and System One HTTP APIs.
package openrouter

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"sync/atomic"
	"unicode/utf8"

	"github.com/pacoricci/mock-ai-go/internal/decision"
)

const (
	idNamespaceRandomBytes = 16
	providerName           = "mock-ai-go"
)

// ErrNilDecisionRegistry indicates that the OpenRouter handler has no decision model registry.
var ErrNilDecisionRegistry = errors.New("OpenRouter handler decision registry is nil")

// Handler serves stateless OpenRouter Decisions and System One requests.
// Models must support concurrent calls.
type Handler struct {
	models      *decision.Registry
	idNamespace string
	sequence    atomic.Uint64
}

// NewHandler constructs an OpenRouter Decisions / System One HTTP handler.
func NewHandler(models *decision.Registry) (*Handler, error) {
	if models == nil {
		return nil, ErrNilDecisionRegistry
	}
	namespace, err := generateIDNamespace()
	if err != nil {
		return nil, fmt.Errorf("create OpenRouter ID namespace: %w", err)
	}
	return &Handler{models: models, idNamespace: namespace}, nil
}

func generateIDNamespace() (string, error) {
	payload := make([]byte, idNamespaceRandomBytes)
	if _, err := rand.Read(payload); err != nil {
		return "", fmt.Errorf("generate ID namespace: %w", err)
	}
	return hex.EncodeToString(payload), nil
}

func (h *Handler) responseID(sequence uint64) string {
	return fmt.Sprintf("gen-dec-mock-%s-%x", h.idNamespace, sequence)
}

type apiErrorEnvelope struct {
	Error apiErrorData `json:"error"`
}

type apiErrorData struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

type decisionsResponse struct {
	ID       string         `json:"id"`
	Model    string         `json:"model"`
	Provider string         `json:"provider"`
	Answers  map[string]any `json:"answers"`
	Usage    decisionsUsage `json:"usage"`
}

type decisionsUsage struct {
	InputTokens  int     `json:"input_tokens"`
	OutputTokens int     `json:"output_tokens"`
	Cost         float64 `json:"cost"`
}

type noulAnswerWire struct {
	Type decision.QuestionType `json:"type"`
	Noul float64               `json:"noul"`
}

type choiceAnswerWire struct {
	Type          decision.QuestionType `json:"type"`
	Choice        string                `json:"choice"`
	Probabilities map[string]float64    `json:"probabilities"`
	Confidence    float64               `json:"confidence"`
}

type scoreAnswerWire struct {
	Type          decision.QuestionType      `json:"type"`
	Score         float64                    `json:"score"`
	Probabilities map[string]float64         `json:"probabilities"`
	Legend        map[string]json.RawMessage `json:"legend"`
	Confidence    float64                    `json:"confidence"`
}

type boundingBoxWire struct {
	Top    float64 `json:"top"`
	Bottom float64 `json:"bottom"`
	Left   float64 `json:"left"`
	Right  float64 `json:"right"`
}

type boxAnswerWire struct {
	Type       decision.QuestionType `json:"type"`
	Box        boundingBoxWire       `json:"box"`
	Confidence float64               `json:"confidence"`
}

// ServeHTTP validates and serves a Decisions or System One HTTP request.
func (h *Handler) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if !isSupportedPath(r.URL.Path) {
		writeError(w, http.StatusNotFound, "Unknown Decisions endpoint")
		return
	}
	if r.Method != http.MethodPost {
		w.Header().Set("Allow", http.MethodPost)
		writeError(w, http.StatusMethodNotAllowed, "Use POST "+r.URL.Path)
		return
	}

	data, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxRequestBytes))
	if err != nil {
		var limit *http.MaxBytesError
		if errors.As(err, &limit) {
			writeError(w, http.StatusRequestEntityTooLarge, "Request exceeds the mock's 1 MiB body limit")
		} else {
			writeError(w, http.StatusBadRequest, "Cannot read request body")
		}
		return
	}
	if !utf8.Valid(data) {
		writeError(w, http.StatusBadRequest, "Request body must be valid UTF-8")
		return
	}

	decoded, err := decodeDecisionsRequest(data)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}

	decisionModel, found := h.models.Get(decoded.modelID)
	if !found {
		writeError(w, http.StatusNotFound, fmt.Sprintf("The model %q does not exist", decoded.modelID))
		return
	}

	result, err := decisionModel.Decide(r.Context(), decoded.decision)
	if err != nil {
		if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
			return
		}
		var valErr *decision.ValidationError
		if errors.As(err, &valErr) {
			writeError(w, http.StatusBadRequest, valErr.Message)
			return
		}
		writeError(w, http.StatusInternalServerError, "Decision evaluation failed")
		return
	}

	wireAnswers := make(map[string]any, len(result.Answers))
	for key, ans := range result.Answers {
		wireAnswers[key] = toWireAnswer(ans)
	}

	sequence := h.sequence.Add(1)
	writeJSON(w, http.StatusOK, decisionsResponse{
		ID:       h.responseID(sequence),
		Model:    decoded.modelID,
		Provider: providerName,
		Answers:  wireAnswers,
		Usage: decisionsUsage{
			InputTokens:  result.Usage.InputTokens,
			OutputTokens: result.Usage.OutputTokens,
			Cost:         result.Usage.Cost,
		},
	})
}

func isSupportedPath(path string) bool {
	switch path {
	case "/api/alpha/decisions", "/api/v1/systemone", "/alpha/decisions", "/v1/systemone":
		return true
	default:
		return false
	}
}

func toWireAnswer(ans decision.Answer) any {
	switch ans.Type {
	case decision.QuestionTypeNoul:
		var val float64
		if ans.Noul != nil {
			val = *ans.Noul
		}
		return noulAnswerWire{
			Type: decision.QuestionTypeNoul,
			Noul: val,
		}
	case decision.QuestionTypeChoice:
		var conf float64
		if ans.Confidence != nil {
			conf = *ans.Confidence
		}
		return choiceAnswerWire{
			Type:          decision.QuestionTypeChoice,
			Choice:        ans.Choice,
			Probabilities: ans.Probabilities,
			Confidence:    conf,
		}
	case decision.QuestionTypeScore:
		var score, conf float64
		if ans.Score != nil {
			score = *ans.Score
		}
		if ans.Confidence != nil {
			conf = *ans.Confidence
		}
		return scoreAnswerWire{
			Type:          decision.QuestionTypeScore,
			Score:         score,
			Probabilities: ans.Probabilities,
			Legend:        ans.Legend,
			Confidence:    conf,
		}
	case decision.QuestionTypeBox:
		var box boundingBoxWire
		if ans.Box != nil {
			box = boundingBoxWire{
				Top:    ans.Box.Top,
				Bottom: ans.Box.Bottom,
				Left:   ans.Box.Left,
				Right:  ans.Box.Right,
			}
		}
		var conf float64
		if ans.Confidence != nil {
			conf = *ans.Confidence
		}
		return boxAnswerWire{
			Type:       decision.QuestionTypeBox,
			Box:        box,
			Confidence: conf,
		}
	default:
		return map[string]any{"type": ans.Type}
	}
}

func writeJSON(w http.ResponseWriter, status int, value any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(value)
}

func writeError(w http.ResponseWriter, status int, message string) {
	writeJSON(w, status, apiErrorEnvelope{
		Error: apiErrorData{
			Code:    status,
			Message: message,
		},
	})
}
