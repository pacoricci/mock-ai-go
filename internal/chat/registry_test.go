package chat

import (
	"context"
	"errors"
	"reflect"
	"testing"

	"github.com/pacoricci/mock-ai-go/internal/model"
)

func TestRegistry(t *testing.T) {
	t.Parallel()

	first := stubModel{info: model.Info{ID: "mock-chat-model", Kind: model.KindChat}}
	second := stubModel{info: model.Info{ID: "gpt-4o-mock", Kind: model.KindChat}}
	registry, err := NewRegistry(first, second)
	if err != nil {
		t.Fatalf("NewRegistry() error = %v", err)
	}

	got, ok := registry.Get("mock-chat-model")
	if !ok {
		t.Fatal("Get() did not find registered model")
	}
	if got.Info() != first.Info() {
		t.Fatalf("Get().Info() = %#v, want %#v", got.Info(), first.Info())
	}
	if _, ok := registry.Get("missing"); ok {
		t.Fatal("Get() found an unregistered model")
	}

	listed := registry.List()
	want := []model.Info{first.Info(), second.Info()}
	if !reflect.DeepEqual(listed, want) {
		t.Fatalf("List() = %#v, want %#v", listed, want)
	}
	listed[0].ID = "mutated"
	if !reflect.DeepEqual(registry.List(), want) {
		t.Fatal("mutating List() result affected the registry")
	}
}

func TestRegistryRejectsInvalidModels(t *testing.T) {
	t.Parallel()

	valid := stubModel{info: model.Info{ID: "duplicate", Kind: model.KindChat}}

	tests := []struct {
		name   string
		models []Model
		isErr  error
	}{
		{name: "nil", models: []Model{nil}, isErr: ErrNilModel},
		{name: "nil pointer", models: []Model{(*MockModel)(nil)}, isErr: ErrNilModel},
		{name: "empty ID", models: []Model{stubModel{info: model.Info{Kind: model.KindChat}}}, isErr: ErrEmptyModelID},
		{name: "invalid UTF-8 ID", models: []Model{stubModel{info: model.Info{ID: "model-\xff", Kind: model.KindChat}}}, isErr: ErrInvalidModelID},
		{name: "duplicate ID", models: []Model{valid, valid}},
		{name: "wrong kind", models: []Model{stubModel{info: model.Info{ID: "embedding", Kind: "embedding"}}}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			_, err := NewRegistry(tt.models...)
			if err == nil {
				t.Fatal("NewRegistry() error = nil, want non-nil")
			}
			if tt.isErr != nil && !errors.Is(err, tt.isErr) {
				t.Fatalf("NewRegistry() error = %v, want %v", err, tt.isErr)
			}
		})
	}
}

type stubModel struct {
	info model.Info
}

func (m stubModel) Info() model.Info {
	return m.info
}

func (stubModel) PlanTools(context.Context, ToolRequest) (ToolPlan, error) {
	return ToolPlan{UseText: true}, nil
}

func (stubModel) Complete(context.Context, Request) (Response, error) {
	return Response{}, nil
}

func (stubModel) Stream(context.Context, Request, Emit) (Usage, error) {
	return Usage{}, nil
}

func (stubModel) StreamTools(context.Context, Request, ToolPlan, ToolEmit) error { return nil }
