package openai

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/pacoricci/mock-ai-go/internal/chat"
	"github.com/pacoricci/mock-ai-go/internal/model"
)

func TestModelsEndpointsListAndGet(t *testing.T) {
	t.Parallel()

	first, err := chat.NewMockModel("gpt-4o-mock", chat.MockOptions{
		DefaultCompletionTokens: 8, MaxCompletionTokens: 64, StreamTokensPerChunk: 2,
	})
	if err != nil {
		t.Fatal(err)
	}
	second, err := chat.NewMockModel("org/claude-mock", chat.MockOptions{
		DefaultCompletionTokens: 8, MaxCompletionTokens: 64, StreamTokensPerChunk: 2,
	})
	if err != nil {
		t.Fatal(err)
	}
	registry, err := chat.NewRegistry(first, second)
	if err != nil {
		t.Fatal(err)
	}
	handler, err := NewHandler(registry, ResponseStoreOptions{
		TTL: time.Hour, MaxEntries: 10, MaxBytes: 1 << 20,
	}, model.Info{ID: "mock-embedding-model", Kind: model.KindEmbedding})
	if err != nil {
		t.Fatal(err)
	}

	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, "/v1/models", nil))
	if recorder.Code != http.StatusOK {
		t.Fatalf("GET /v1/models status = %d, body = %s", recorder.Code, recorder.Body.String())
	}
	var list modelListResponse
	if err := json.Unmarshal(recorder.Body.Bytes(), &list); err != nil {
		t.Fatal(err)
	}
	wantIDs := []string{"gpt-4o-mock", "org/claude-mock", "mock-embedding-model"}
	if list.Object != "list" || len(list.Data) != len(wantIDs) {
		t.Fatalf("model list = %+v", list)
	}
	for index, wantID := range wantIDs {
		item := list.Data[index]
		if item.ID != wantID || item.Object != "model" || item.OwnedBy != modelOwner || item.Created <= 0 {
			t.Fatalf("list.Data[%d] = %+v, want ID %q", index, item, wantID)
		}
	}

	for _, id := range wantIDs {
		recorder := httptest.NewRecorder()
		handler.ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, "/v1/models/"+id, nil))
		if recorder.Code != http.StatusOK {
			t.Fatalf("GET /v1/models/%s status = %d, body = %s", id, recorder.Code, recorder.Body.String())
		}
		var item modelObject
		if err := json.Unmarshal(recorder.Body.Bytes(), &item); err != nil {
			t.Fatal(err)
		}
		if item.ID != id || item.Object != "model" || item.OwnedBy != modelOwner {
			t.Fatalf("GET /v1/models/%s = %+v", id, item)
		}
	}

	missing := httptest.NewRecorder()
	handler.ServeHTTP(missing, httptest.NewRequest(http.MethodGet, "/v1/models/does-not-exist", nil))
	if missing.Code != http.StatusNotFound {
		t.Fatalf("GET missing model status = %d, body = %s", missing.Code, missing.Body.String())
	}
	var apiErr errorResponse
	if err := json.Unmarshal(missing.Body.Bytes(), &apiErr); err != nil {
		t.Fatal(err)
	}
	if apiErr.Error.Type != "invalid_request_error" || pointerValue(apiErr.Error.Param) != "model" || pointerValue(apiErr.Error.Code) != "model_not_found" {
		t.Fatalf("missing model error = %+v", apiErr.Error)
	}

	wrongMethod := httptest.NewRecorder()
	handler.ServeHTTP(wrongMethod, httptest.NewRequest(http.MethodPost, "/v1/models", nil))
	if wrongMethod.Code != http.StatusMethodNotAllowed {
		t.Fatalf("POST /v1/models status = %d, want 405", wrongMethod.Code)
	}
}

func TestNewHandlerRejectsInvalidExtraModels(t *testing.T) {
	t.Parallel()

	chatModel, err := chat.NewMockModel("mock-chat-model", chat.MockOptions{
		DefaultCompletionTokens: 8, MaxCompletionTokens: 64, StreamTokensPerChunk: 2,
	})
	if err != nil {
		t.Fatal(err)
	}
	registry, err := chat.NewRegistry(chatModel)
	if err != nil {
		t.Fatal(err)
	}
	store := ResponseStoreOptions{TTL: time.Hour, MaxEntries: 10, MaxBytes: 1 << 20}
	for _, extra := range []model.Info{
		{ID: " ", Kind: model.KindEmbedding},
		{ID: "bad-\xff", Kind: model.KindEmbedding},
		{ID: "mock-chat-model", Kind: model.KindEmbedding},
	} {
		if _, err := NewHandler(registry, store, extra); err == nil {
			t.Fatalf("NewHandler() accepted invalid extra model %+v", extra)
		}
	}
}
