package decision_test

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/pacoricci/mock-ai-go/internal/decision"
	"github.com/pacoricci/mock-ai-go/internal/model"
)

type stubDecisionModel struct {
	info model.Info
}

func (s stubDecisionModel) Info() model.Info { return s.info }

func (s stubDecisionModel) Decide(_ context.Context, _ decision.Request) (decision.Result, error) {
	return decision.Result{}, nil
}

func TestNewRegistryRejectsInvalidModels(t *testing.T) {
	var typedNil *decision.MockModel
	valid, err := decision.NewMockModel("typesafe/jev-1.14")
	if err != nil {
		t.Fatalf("NewMockModel() error = %v", err)
	}

	tests := []struct {
		name    string
		models  []decision.Model
		wantErr error
		wantMsg string
	}{
		{
			name:    "nil interface",
			models:  []decision.Model{nil},
			wantErr: decision.ErrNilModel,
		},
		{
			name:    "typed nil pointer",
			models:  []decision.Model{typedNil},
			wantErr: decision.ErrNilModel,
		},
		{
			name:    "empty ID",
			models:  []decision.Model{stubDecisionModel{info: model.Info{ID: "  ", Kind: model.KindDecision}}},
			wantErr: decision.ErrEmptyModelID,
		},
		{
			name:    "invalid UTF-8 ID",
			models:  []decision.Model{stubDecisionModel{info: model.Info{ID: string([]byte{0xff}), Kind: model.KindDecision}}},
			wantErr: decision.ErrInvalidModelID,
		},
		{
			name:    "wrong kind",
			models:  []decision.Model{stubDecisionModel{info: model.Info{ID: "chat-model", Kind: model.KindChat}}},
			wantMsg: "has kind",
		},
		{
			name:    "duplicate ID",
			models:  []decision.Model{valid, valid},
			wantMsg: "duplicate decision model ID",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, regErr := decision.NewRegistry(tt.models...)
			if regErr == nil {
				t.Fatal("NewRegistry() error = nil, want non-nil")
			}
			if tt.wantErr != nil && !errors.Is(regErr, tt.wantErr) {
				t.Fatalf("NewRegistry() error = %v, want %v", regErr, tt.wantErr)
			}
			if tt.wantMsg != "" && !strings.Contains(regErr.Error(), tt.wantMsg) {
				t.Fatalf("NewRegistry() error = %q, want substring %q", regErr.Error(), tt.wantMsg)
			}
		})
	}
}

func TestRegistryGetAndListPreserveOrderAndOwnership(t *testing.T) {
	first, err := decision.NewMockModel("typesafe/jev-1.14")
	if err != nil {
		t.Fatal(err)
	}
	second, err := decision.NewMockModel("google/gemini-decision-1")
	if err != nil {
		t.Fatal(err)
	}

	registry, err := decision.NewRegistry(first, second)
	if err != nil {
		t.Fatalf("NewRegistry() error = %v", err)
	}

	got, ok := registry.Get("typesafe/jev-1.14")
	if !ok || got.Info().ID != "typesafe/jev-1.14" {
		t.Fatalf("Get(first) = (%v, %t), want found", got, ok)
	}
	if _, ok := registry.Get("missing"); ok {
		t.Fatal("Get(missing) = true, want false")
	}

	listed := registry.List()
	if len(listed) != 2 || listed[0].ID != "typesafe/jev-1.14" || listed[1].ID != "google/gemini-decision-1" {
		t.Fatalf("List() = %+v", listed)
	}
	listed[0].ID = "mutated"
	if registry.List()[0].ID != "typesafe/jev-1.14" {
		t.Fatal("List() returned shared slice")
	}
}
