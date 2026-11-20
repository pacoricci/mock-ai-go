package openai

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/pacoricci/mock-ai-go/internal/chat"
)

func TestChatCompletionTokenErrorsIdentifySuppliedField(t *testing.T) {
	t.Parallel()

	chatModel, err := chat.NewMockModel("mock", chat.MockOptions{
		DefaultCompletionTokens: 8, MaxCompletionTokens: 16, StreamTokensPerChunk: 4,
	})
	if err != nil {
		t.Fatal(err)
	}
	handler := newTestHandler(t, chatModel)
	for _, param := range []string{"max_tokens", "max_completion_tokens"} {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/stream=%v", param, stream), func(t *testing.T) {
				body := fmt.Sprintf(`{"model":"mock","messages":[{"role":"user","content":"Hello"}],%q:20,"stream":%t}`, param, stream)
				recorder := httptest.NewRecorder()
				handler.ServeHTTP(recorder, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body)))
				if recorder.Code != http.StatusBadRequest {
					t.Fatalf("status = %d, body = %s", recorder.Code, recorder.Body.String())
				}
				var result errorResponse
				if err := json.Unmarshal(recorder.Body.Bytes(), &result); err != nil {
					t.Fatal(err)
				}
				if pointerValue(result.Error.Param) != param || pointerValue(result.Error.Code) != "limit_exceeded" {
					t.Fatalf("error = %+v, want limit_exceeded for %s", result.Error, param)
				}
			})
		}
	}
}

func TestChatTextStreamCanceledOnLastDeltaDoesNotComplete(t *testing.T) {
	t.Parallel()

	chatModel, err := chat.NewMockModel("mock", chat.MockOptions{
		DefaultCompletionTokens: 4, MaxCompletionTokens: 16, StreamTokensPerChunk: 4,
	})
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	writer := &cancelToolWriter{ResponseRecorder: httptest.NewRecorder(), cancel: cancel, marker: `"delta":{"content":`}
	body := `{"model":"mock","messages":[{"role":"user","content":"Hello"}],"stream":true,"stream_options":{"include_usage":true}}`
	request := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body)).WithContext(ctx)
	newTestHandler(t, chatModel).ServeHTTP(writer, request)

	result := writer.Body.String()
	if ctx.Err() != context.Canceled || !strings.Contains(result, writer.marker) || strings.Contains(result, "[DONE]") ||
		strings.Contains(result, `"finish_reason":"stop"`) || strings.Contains(result, `"completion_tokens"`) {
		t.Fatalf("canceled stream was not stopped: %s", result)
	}
}
