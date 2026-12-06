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

func TestChatCompletionContentPartsAgreeWithStringContent(t *testing.T) {
	t.Parallel()

	chatModel, err := chat.NewMockModel("mock", chat.MockOptions{
		DefaultCompletionTokens: 8, MaxCompletionTokens: 32, StreamTokensPerChunk: 4,
	})
	if err != nil {
		t.Fatal(err)
	}
	handler := newTestHandler(t, chatModel)

	stringBody := `{"model":"mock","seed":42,"messages":[{"role":"system","content":"Be concise."},{"role":"user","content":"Hello, café 世界"},{"role":"assistant","content":"Sure"},{"role":"user","content":"Continue"}]}`
	partsBody := `{"model":"mock","seed":42,"messages":[
		{"role":"system","content":[{"type":"text","text":"Be "},{"type":"text","text":"concise."}]},
		{"role":"user","content":[{"type":"text","text":"Hello, "},{"type":"image_url","image_url":{"url":"https://example.com/a.png"}},{"type":"text","text":"café 世界"}]},
		{"role":"assistant","content":[{"type":"refusal","refusal":"Sure"}]},
		{"role":"user","content":[{"type":"text","text":"Continue"}]}
	]}`

	firstRecorder := httptest.NewRecorder()
	handler.ServeHTTP(firstRecorder, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(stringBody)))
	if firstRecorder.Code != http.StatusOK {
		t.Fatalf("string body status = %d, body = %s", firstRecorder.Code, firstRecorder.Body.String())
	}
	secondRecorder := httptest.NewRecorder()
	handler.ServeHTTP(secondRecorder, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(partsBody)))
	if secondRecorder.Code != http.StatusOK {
		t.Fatalf("parts body status = %d, body = %s", secondRecorder.Code, secondRecorder.Body.String())
	}

	var first, second chatCompletionResponse
	if err := json.Unmarshal(firstRecorder.Body.Bytes(), &first); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(secondRecorder.Body.Bytes(), &second); err != nil {
		t.Fatal(err)
	}
	if pointerValue(first.Choices[0].Message.Content) != pointerValue(second.Choices[0].Message.Content) || first.Usage != second.Usage {
		t.Fatalf("content parts diverged from string content: first=%+v second=%+v", first, second)
	}

	toolString := `{"model":"mock","seed":7,"tool_choice":"none","messages":[{"role":"user","content":"Weather?"},{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"weather","arguments":"{}"}}]},{"role":"tool","tool_call_id":"call_1","content":"sunny"}]}`
	toolParts := strings.Replace(toolString, `"content":"sunny"`, `"content":[{"type":"text","text":"sun"},{"type":"text","text":"ny"}]`, 1)
	toolFirst := httptest.NewRecorder()
	handler.ServeHTTP(toolFirst, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(toolString)))
	toolSecond := httptest.NewRecorder()
	handler.ServeHTTP(toolSecond, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(toolParts)))
	if toolFirst.Code != http.StatusOK || toolSecond.Code != http.StatusOK {
		t.Fatalf("tool replay statuses = %d / %d", toolFirst.Code, toolSecond.Code)
	}
	if err := json.Unmarshal(toolFirst.Body.Bytes(), &first); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(toolSecond.Body.Bytes(), &second); err != nil {
		t.Fatal(err)
	}
	if pointerValue(first.Choices[0].Message.Content) != pointerValue(second.Choices[0].Message.Content) || first.Usage != second.Usage {
		t.Fatalf("tool content parts diverged from string content: first=%+v second=%+v", first, second)
	}
}

func TestChatCompletionContentPartsValidation(t *testing.T) {
	t.Parallel()

	chatModel, err := chat.NewMockModel("mock", chat.MockOptions{
		DefaultCompletionTokens: 8, MaxCompletionTokens: 32, StreamTokensPerChunk: 4,
	})
	if err != nil {
		t.Fatal(err)
	}
	handler := newTestHandler(t, chatModel)

	tests := []struct {
		name    string
		content string
		param   string
	}{
		{name: "number content", content: `42`, param: "messages.0.content"},
		{name: "object content", content: `{"type":"text","text":"hi"}`, param: "messages.0.content"},
		{name: "string item in array", content: `["hi"]`, param: "messages.0.content"},
		{name: "null item in array", content: `[null]`, param: "messages.0.content.0.type"},
		{name: "missing type", content: `[{"text":"hi"}]`, param: "messages.0.content.0.type"},
		{name: "missing text field", content: `[{"type":"text"}]`, param: "messages.0.content.0.text"},
		{name: "missing refusal field", content: `[{"type":"refusal"}]`, param: "messages.0.content.0.refusal"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			body := fmt.Sprintf(`{"model":"mock","messages":[{"role":"user","content":%s}]}`, tt.content)
			recorder := httptest.NewRecorder()
			handler.ServeHTTP(recorder, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body)))
			if recorder.Code != http.StatusBadRequest {
				t.Fatalf("status = %d, body = %s", recorder.Code, recorder.Body.String())
			}
			var result errorResponse
			if err := json.Unmarshal(recorder.Body.Bytes(), &result); err != nil {
				t.Fatal(err)
			}
			if pointerValue(result.Error.Param) != tt.param || pointerValue(result.Error.Code) != "invalid_value" {
				t.Fatalf("error = %+v, want param %q invalid_value", result.Error, tt.param)
			}
		})
	}
}
