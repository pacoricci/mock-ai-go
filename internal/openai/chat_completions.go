package openai

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"

	"github.com/pacoricci/mock-ai-go/internal/chat"
)

type chatCompletionRequest struct {
	ResponseFormat      json.RawMessage              `json:"response_format"`
	Model               string                       `json:"model"`
	Messages            []chatCompletionInputMessage `json:"messages"`
	MaxCompletionTokens *int                         `json:"max_completion_tokens"`
	MaxTokens           *int                         `json:"max_tokens"`
	Seed                *int64                       `json:"seed"`
	Stream              bool                         `json:"stream"`
	StreamOptions       *chatCompletionStreamOptions `json:"stream_options"`
	Tools               []chatFunctionTool           `json:"tools"`
	ToolChoice          json.RawMessage              `json:"tool_choice"`
	ParallelToolCalls   *bool                        `json:"parallel_tool_calls"`
	Functions           json.RawMessage              `json:"functions"`
	FunctionCall        json.RawMessage              `json:"function_call"`
}

type chatCompletionInputMessage struct {
	Role       string          `json:"role"`
	Content    json.RawMessage `json:"content"`
	ToolCalls  []chatToolCall  `json:"tool_calls,omitempty"`
	ToolCallID string          `json:"tool_call_id,omitempty"`
}

type chatContentPart struct {
	Type    string  `json:"type"`
	Text    *string `json:"text"`
	Refusal *string `json:"refusal"`
}

type normalizedChatMessage struct {
	Role       string
	Text       string
	HasContent bool
	ToolCalls  []chatToolCall
	ToolCallID string
}

type chatCompletionStreamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

type chatCompletionMessage struct {
	Role       string         `json:"role"`
	Content    *string        `json:"content"`
	ToolCalls  []chatToolCall `json:"tool_calls,omitempty"`
	ToolCallID string         `json:"tool_call_id,omitempty"`
}

type chatCompletionResponse struct {
	ID      string                 `json:"id"`
	Object  string                 `json:"object"`
	Created int64                  `json:"created"`
	Model   string                 `json:"model"`
	Choices []chatCompletionChoice `json:"choices"`
	Usage   chatCompletionUsage    `json:"usage"`
}

type chatCompletionChoice struct {
	Index        int                   `json:"index"`
	Message      chatCompletionMessage `json:"message"`
	Logprobs     any                   `json:"logprobs"`
	FinishReason string                `json:"finish_reason"`
}

type chatCompletionUsage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

func (h *Handler) createChatCompletion(w http.ResponseWriter, r *http.Request) {
	request, ok := decodeJSONRequest[chatCompletionRequest](w, r)
	if !ok {
		return
	}
	messages, ok := validateChatCompletionRequest(w, request)
	if !ok {
		return
	}

	chatModel, found := h.resolveChatModel(w, request.Model)
	if !found {
		return
	}

	format, formatError := normalizeChatFormat(request.ResponseFormat)
	if formatError != nil {
		writeResponseRequestError(w, formatError)
		return
	}
	generation, requestError := bindTextGeneration(chatModel, format)
	if requestError != nil {
		writeResponseRequestError(w, requestError)
		return
	}
	domainRequest := toDomainRequest(request, messages)
	toolRequest, requestError, err := prepareChatTools(request, messages, domainRequest)
	if requestError != nil {
		writeResponseRequestError(w, requestError)
		return
	}
	if err != nil {
		writeChatModelError(w, request, err)
		return
	}
	plan, err := chatModel.PlanTools(r.Context(), toolRequest)
	if err != nil {
		if !errors.Is(err, context.Canceled) && !errors.Is(err, context.DeadlineExceeded) {
			writeChatModelError(w, request, err)
		}
		return
	}
	domainRequest = toolRequest.Request
	if !plan.UseText {
		if request.Stream {
			h.streamChatTools(w, r, request, domainRequest, chatModel, plan)
		} else {
			h.completeChatTools(w, request, plan)
		}
		return
	}
	requestError, err = generation.prepare(r.Context(), domainRequest, format)
	if requestError != nil {
		writeResponseRequestError(w, requestError)
		return
	}
	if err != nil {
		if !errors.Is(err, context.Canceled) && !errors.Is(err, context.DeadlineExceeded) {
			writeChatModelError(w, request, err)
		}
		return
	}
	if request.Stream {
		h.streamChatCompletion(w, r, request, domainRequest, generation)
		return
	}
	h.completeChatCompletion(w, r, request, domainRequest, generation)
}

func (h *Handler) completeChatCompletion(
	w http.ResponseWriter,
	r *http.Request,
	request chatCompletionRequest,
	domainRequest chat.Request,
	chatModel textGeneration,
) {
	completion, err := chatModel.Complete(r.Context(), domainRequest)
	if err != nil {
		if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
			return
		}
		writeChatModelError(w, request, err)
		return
	}

	response := chatCompletionResponse{
		ID:      h.chatCompletionID(h.sequence.Add(1)),
		Object:  "chat.completion",
		Created: h.now().Unix(),
		Model:   request.Model,
		Choices: []chatCompletionChoice{{
			Index: 0,
			Message: chatCompletionMessage{
				Role:    "assistant",
				Content: stringPointer(completion.Content),
			},
			Logprobs:     nil,
			FinishReason: chatModel.finishReason(),
		}},
		Usage: toAPIUsage(completion.Usage),
	}

	_ = writeJSON(w, response)
}

func validateChatCompletionRequest(w http.ResponseWriter, request chatCompletionRequest) ([]normalizedChatMessage, bool) {
	if strings.TrimSpace(request.Model) == "" {
		writeError(w, http.StatusBadRequest, "Missing required parameter: model", "invalid_request_error", stringPointer("model"), nil)
		return nil, false
	}
	if len(request.Messages) == 0 {
		writeError(w, http.StatusBadRequest, "Missing required parameter: messages", "invalid_request_error", stringPointer("messages"), nil)
		return nil, false
	}
	messages, requestError := normalizeChatMessages(request.Messages)
	if requestError != nil {
		writeResponseRequestError(w, requestError)
		return nil, false
	}
	if request.MaxCompletionTokens != nil && *request.MaxCompletionTokens <= 0 {
		writeError(w, http.StatusBadRequest, "max_completion_tokens must be positive", "invalid_request_error", stringPointer("max_completion_tokens"), stringPointer("invalid_value"))
		return nil, false
	}
	if request.MaxTokens != nil && *request.MaxTokens <= 0 {
		writeError(w, http.StatusBadRequest, "max_tokens must be positive", "invalid_request_error", stringPointer("max_tokens"), stringPointer("invalid_value"))
		return nil, false
	}
	if request.MaxCompletionTokens != nil && request.MaxTokens != nil {
		writeError(w, http.StatusBadRequest, "max_completion_tokens and max_tokens cannot both be set", "invalid_request_error", stringPointer("max_completion_tokens"), stringPointer("invalid_value"))
		return nil, false
	}
	if request.StreamOptions != nil && !request.Stream {
		writeError(w, http.StatusBadRequest, "stream_options requires stream=true", "invalid_request_error", stringPointer("stream_options"), stringPointer("invalid_value"))
		return nil, false
	}

	return messages, true
}

func normalizeChatMessages(messages []chatCompletionInputMessage) ([]normalizedChatMessage, *responseRequestError) {
	normalized := make([]normalizedChatMessage, len(messages))
	for index, message := range messages {
		if strings.TrimSpace(message.Role) == "" {
			return nil, newResponseRequestError("Message role must not be empty", fmt.Sprintf("messages.%d.role", index), "")
		}
		text, hasContent, requestError := decodeChatMessageContent(message.Content, index)
		if requestError != nil {
			return nil, requestError
		}
		normalized[index] = normalizedChatMessage{
			Role:       message.Role,
			Text:       text,
			HasContent: hasContent,
			ToolCalls:  message.ToolCalls,
			ToolCallID: message.ToolCallID,
		}
	}
	return normalized, nil
}

func decodeChatMessageContent(raw json.RawMessage, index int) (string, bool, *responseRequestError) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return "", false, nil
	}
	param := fmt.Sprintf("messages.%d.content", index)
	if trimmed[0] == '"' {
		var content string
		if err := json.Unmarshal(trimmed, &content); err != nil {
			return "", false, newResponseRequestError("Message content must be a string, an array, or null", param, "invalid_value")
		}
		return content, true, nil
	}
	if trimmed[0] != '[' {
		return "", false, newResponseRequestError("Message content must be a string, an array, or null", param, "invalid_value")
	}

	var parts []chatContentPart
	if err := json.Unmarshal(trimmed, &parts); err != nil {
		return "", false, newResponseRequestError("Message content must contain valid content parts", param, "invalid_value")
	}
	var content strings.Builder
	for partIndex, part := range parts {
		if strings.TrimSpace(part.Type) == "" {
			partParam := fmt.Sprintf("%s.%d.type", param, partIndex)
			return "", false, newResponseRequestError("Content part type is required", partParam, "invalid_value")
		}
		switch part.Type {
		case "text":
			if part.Text == nil {
				partParam := fmt.Sprintf("%s.%d.text", param, partIndex)
				return "", false, newResponseRequestError("Text content is required", partParam, "invalid_value")
			}
			content.WriteString(*part.Text)
		case "refusal":
			if part.Refusal == nil {
				partParam := fmt.Sprintf("%s.%d.refusal", param, partIndex)
				return "", false, newResponseRequestError("Refusal content is required", partParam, "invalid_value")
			}
			content.WriteString(*part.Refusal)
		}
	}
	return content.String(), true, nil
}

func toDomainRequest(request chatCompletionRequest, messages []normalizedChatMessage) chat.Request {
	domainRequest := chat.Request{
		Messages: make([]chat.Message, len(messages)),
		Seed:     request.Seed,
	}
	if request.MaxCompletionTokens != nil {
		domainRequest.MaxCompletionTokens = *request.MaxCompletionTokens
	} else if request.MaxTokens != nil {
		domainRequest.MaxCompletionTokens = *request.MaxTokens
	}
	for index, message := range messages {
		domainRequest.Messages[index] = chat.Message{
			Role:    message.Role,
			Content: message.Text,
		}
	}
	return domainRequest
}

func toAPIUsage(usage chat.Usage) chatCompletionUsage {
	return chatCompletionUsage{
		PromptTokens:     usage.PromptTokens,
		CompletionTokens: usage.CompletionTokens,
		TotalTokens:      usage.TotalTokens,
	}
}

func writeChatModelError(w http.ResponseWriter, request chatCompletionRequest, err error) {
	tokenParam := "max_completion_tokens"
	if request.MaxTokens != nil {
		tokenParam = "max_tokens"
	}
	writeModelError(w, err, tokenParam, "The chat model failed to create a completion")
}
