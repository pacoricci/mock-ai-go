package chat

import (
	"errors"
	"fmt"
	"reflect"
	"strings"
	"unicode/utf8"

	"github.com/pacoricci/mock-ai-go/internal/model"
)

var (
	// ErrNilModel indicates that a registry received a nil model.
	ErrNilModel = errors.New("chat model is nil")
	// ErrEmptyModelID indicates that a model has no usable identifier.
	ErrEmptyModelID = errors.New("chat model ID is empty")
	// ErrInvalidModelID indicates that a model identifier is not valid UTF-8.
	ErrInvalidModelID = errors.New("chat model ID must be valid UTF-8")
)

// Registry is an immutable collection of chat models indexed by ID.
// It is safe for concurrent reads after construction.
type Registry struct {
	models map[string]Model
	order  []model.Info
}

// NewRegistry constructs a registry and rejects invalid or duplicate models.
func NewRegistry(models ...Model) (*Registry, error) {
	byID := make(map[string]Model, len(models))
	order := make([]model.Info, 0, len(models))

	for _, chatModel := range models {
		value := reflect.ValueOf(chatModel)
		if chatModel == nil || (value.Kind() == reflect.Pointer && value.IsNil()) {
			return nil, ErrNilModel
		}

		info := chatModel.Info()
		if strings.TrimSpace(info.ID) == "" {
			return nil, ErrEmptyModelID
		}
		if !utf8.ValidString(info.ID) {
			return nil, ErrInvalidModelID
		}
		if info.Kind != model.KindChat {
			return nil, fmt.Errorf("model %q has kind %q, want %q", info.ID, info.Kind, model.KindChat)
		}
		if _, exists := byID[info.ID]; exists {
			return nil, fmt.Errorf("duplicate chat model ID %q", info.ID)
		}

		byID[info.ID] = chatModel
		order = append(order, info)
	}

	return &Registry{models: byID, order: order}, nil
}

// Get returns the chat model registered with id.
func (r *Registry) Get(id string) (Model, bool) {
	chatModel, ok := r.models[id]
	return chatModel, ok
}

// List returns metadata for all registered chat models in registration order.
// Callers own the returned slice and may modify it freely.
func (r *Registry) List() []model.Info {
	listed := make([]model.Info, len(r.order))
	copy(listed, r.order)
	return listed
}
