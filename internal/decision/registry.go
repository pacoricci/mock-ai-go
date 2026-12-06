package decision

import (
	"errors"
	"fmt"
	"reflect"
	"strings"
	"unicode/utf8"

	"github.com/pacoricci/mock-ai-go/internal/model"
)

var (
	// ErrNilModel indicates that a registry received a nil decision model.
	ErrNilModel = errors.New("decision model is nil")
	// ErrEmptyModelID indicates that a decision model has no usable identifier.
	ErrEmptyModelID = errors.New("decision model ID is empty")
	// ErrInvalidModelID indicates that a decision model identifier is not valid UTF-8.
	ErrInvalidModelID = errors.New("decision model ID must be valid UTF-8")
)

// Registry is an immutable collection of decision models indexed by ID.
// It is safe for concurrent reads after construction.
type Registry struct {
	models map[string]Model
	order  []model.Info
}

// NewRegistry constructs a registry and rejects invalid or duplicate models.
func NewRegistry(models ...Model) (*Registry, error) {
	byID := make(map[string]Model, len(models))
	order := make([]model.Info, 0, len(models))

	for _, decisionModel := range models {
		value := reflect.ValueOf(decisionModel)
		if decisionModel == nil || (value.Kind() == reflect.Pointer && value.IsNil()) {
			return nil, ErrNilModel
		}

		info := decisionModel.Info()
		if strings.TrimSpace(info.ID) == "" {
			return nil, ErrEmptyModelID
		}
		if !utf8.ValidString(info.ID) {
			return nil, ErrInvalidModelID
		}
		if info.Kind != model.KindDecision {
			return nil, fmt.Errorf("model %q has kind %q, want %q", info.ID, info.Kind, model.KindDecision)
		}
		if _, exists := byID[info.ID]; exists {
			return nil, fmt.Errorf("duplicate decision model ID %q", info.ID)
		}

		byID[info.ID] = decisionModel
		order = append(order, info)
	}

	return &Registry{models: byID, order: order}, nil
}

// Get returns the decision model registered with id.
func (r *Registry) Get(id string) (Model, bool) {
	decisionModel, ok := r.models[id]
	return decisionModel, ok
}

// List returns metadata for all registered decision models in registration order.
// Callers own the returned slice and may modify it freely.
func (r *Registry) List() []model.Info {
	listed := make([]model.Info, len(r.order))
	copy(listed, r.order)
	return listed
}
