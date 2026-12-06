package app

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net"
	"net/http"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/pacoricci/mock-ai-go/internal/config"
)

func TestStartExposesResolvedAddressesAndServesHTTP(t *testing.T) {
	server, err := Start(io.Discard, config.Config{
		Name:                    "test-app",
		HTTPAddress:             "127.0.0.1:0",
		PPROFAddress:            "127.0.0.1:0",
		ModelID:                 "mock-chat-model",
		DefaultCompletionTokens: 8,
		MaxCompletionTokens:     64,
		MinTextTokens:           4,
		MaxTextTokens:           6,
		StreamTokensPerChunk:    2,
		ResponseStoreTTL:        time.Hour,
		ResponseStoreMaxEntries: 1_000,
		ResponseStoreMaxBytes:   8 << 20,
	})
	if err != nil {
		t.Fatalf("Start() error = %v", err)
	}
	if strings.HasSuffix(server.HTTPAddress(), ":0") || strings.HasSuffix(server.DiagnosticsAddress(), ":0") {
		t.Fatalf("resolved addresses = %q, %q", server.HTTPAddress(), server.DiagnosticsAddress())
	}

	client := &http.Client{Transport: &http.Transport{DisableKeepAlives: true}}
	health, err := client.Get("http://" + server.HTTPAddress() + "/healthz")
	if err != nil {
		t.Fatalf("GET healthz: %v", err)
	}
	_ = health.Body.Close()
	if health.StatusCode != http.StatusOK {
		t.Fatalf("GET healthz status = %d", health.StatusCode)
	}
	response, err := client.Get("http://" + server.HTTPAddress() + "/openapi.yaml")
	if err != nil {
		t.Fatalf("GET OpenAPI document: %v", err)
	}
	_ = response.Body.Close()
	if response.StatusCode != http.StatusOK {
		t.Fatalf("GET OpenAPI status = %d", response.StatusCode)
	}
	completion, err := client.Post("http://"+server.HTTPAddress()+"/v1/chat/completions", "application/json",
		strings.NewReader(`{"model":"mock-chat-model","messages":[{"role":"user","content":"Hello"}],"seed":42}`))
	if err != nil {
		t.Fatal(err)
	}
	var result struct {
		Choices []struct {
			Message struct{ Content string }
		}
	}
	decodeErr := json.NewDecoder(completion.Body).Decode(&result)
	_ = completion.Body.Close()
	if decodeErr != nil {
		t.Fatal(decodeErr)
	}
	if completion.StatusCode != http.StatusOK || len(result.Choices) != 1 {
		t.Fatalf("completion status %d, result %+v", completion.StatusCode, result)
	}
	if count := len(strings.Fields(result.Choices[0].Message.Content)); count < 4 || count > 6 {
		t.Fatalf("app text length = %d, want 4..6", count)
	}

	shutdownContext, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	if err := server.Shutdown(shutdownContext); err != nil {
		t.Fatalf("Shutdown() error = %v", err)
	}
	select {
	case err := <-server.Done():
		if err != nil {
			t.Fatalf("Done() error = %v", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("server did not report shutdown")
	}
}

func TestRun(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	output := notifyingWriter{ready: make(chan struct{})}
	errors := make(chan error, 1)

	go func() {
		errors <- Run(ctx, &output, config.Config{
			Name:                    "test-app",
			HTTPAddress:             "127.0.0.1:0",
			ModelID:                 "mock-chat-model",
			DefaultCompletionTokens: 8,
			MaxCompletionTokens:     64,
			StreamTokensPerChunk:    2,
			ResponseStoreTTL:        time.Hour,
			ResponseStoreMaxEntries: 1_000,
			ResponseStoreMaxBytes:   8 << 20,
		})
	}()

	select {
	case <-output.ready:
		cancel()
	case <-time.After(3 * time.Second):
		t.Fatal("Run() did not start the HTTP server")
	}

	select {
	case err := <-errors:
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("Run() did not stop the HTTP server")
	}

	if got := output.String(); !strings.HasPrefix(got, "test-app listening on 127.0.0.1:") {
		t.Fatalf("Run() output = %q", got)
	}
}

func TestShutdownStopsAcceptingDiagnosticsWhileHTTPDrains(t *testing.T) {
	server, err := Start(io.Discard, config.Config{
		Name:                    "test-app",
		HTTPAddress:             "127.0.0.1:0",
		PPROFAddress:            "127.0.0.1:0",
		ModelID:                 "mock-chat-model",
		DefaultCompletionTokens: 2,
		MaxCompletionTokens:     64,
		StreamTokensPerChunk:    1,
		StreamDelay:             10 * time.Second,
		ResponseStoreTTL:        time.Hour,
		ResponseStoreMaxEntries: 1_000,
		ResponseStoreMaxBytes:   8 << 20,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		_ = server.Shutdown(ctx)
	})

	streamContext, cancelStream := context.WithTimeout(t.Context(), 6*time.Second)
	defer cancelStream()
	request, err := http.NewRequestWithContext(streamContext, http.MethodPost,
		"http://"+server.HTTPAddress()+"/v1/chat/completions",
		strings.NewReader(`{"model":"mock-chat-model","messages":[{"role":"user","content":"Hello"}],"stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	client := &http.Client{}
	stream, err := client.Do(request)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = stream.Body.Close() }()
	if stream.Header.Get("Content-Type") != "text/event-stream" {
		t.Fatalf("expected an open event stream, got %s", stream.Status)
	}

	shutdownContext, cancelShutdown := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancelShutdown()
	shutdownDone := make(chan error, 1)
	go func() {
		shutdownDone <- server.Shutdown(shutdownContext)
	}()

	ticker := time.NewTicker(10 * time.Millisecond)
	defer ticker.Stop()
	for {
		conn, err := (&net.Dialer{}).DialContext(shutdownContext, "tcp", server.DiagnosticsAddress())
		if err != nil {
			break
		}
		_ = conn.Close()
		select {
		case <-shutdownContext.Done():
			t.Fatal("diagnostics kept accepting connections while the HTTP stream drained")
		case <-ticker.C:
		}
	}
	if shutdownContext.Err() != nil {
		t.Fatal("diagnostics kept accepting connections while the HTTP stream drained")
	}
	select {
	case err := <-shutdownDone:
		t.Fatalf("shutdown returned while an HTTP stream was still active: %v", err)
	default:
	}

	cancelStream()
	if err := <-shutdownDone; err != nil {
		t.Fatalf("shutdown after cancelling HTTP stream: %v", err)
	}
}

func TestShutdownCancelsActiveSSEStreamOnTimeout(t *testing.T) {
	server, err := Start(io.Discard, config.Config{
		Name:                    "test-app",
		HTTPAddress:             "127.0.0.1:0",
		ModelID:                 "mock-chat-model",
		DefaultCompletionTokens: 4,
		MaxCompletionTokens:     64,
		StreamTokensPerChunk:    1,
		StreamDelay:             10 * time.Second,
		ResponseStoreTTL:        time.Hour,
		ResponseStoreMaxEntries: 1_000,
		ResponseStoreMaxBytes:   8 << 20,
	})
	if err != nil {
		t.Fatal(err)
	}

	streamContext, cancelStream := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancelStream()
	request, err := http.NewRequestWithContext(streamContext, http.MethodPost,
		"http://"+server.HTTPAddress()+"/v1/chat/completions",
		strings.NewReader(`{"model":"mock-chat-model","messages":[{"role":"user","content":"Hello"}],"stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	client := &http.Client{Transport: &http.Transport{DisableKeepAlives: true}}
	stream, err := client.Do(request)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = stream.Body.Close() }()
	if stream.Header.Get("Content-Type") != "text/event-stream" {
		t.Fatalf("expected an open event stream, got %s", stream.Status)
	}

	// Read the first chunk so the handler is blocked inside stream pacing.
	buffer := make([]byte, 256)
	if _, err := stream.Body.Read(buffer); err != nil {
		t.Fatalf("read initial SSE chunk: %v", err)
	}

	shutdownContext, cancelShutdown := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancelShutdown()
	if err := server.Shutdown(shutdownContext); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("Shutdown() error = %v, want context.DeadlineExceeded", err)
	}

	readDone := make(chan struct{})
	go func() {
		defer close(readDone)
		_, _ = io.ReadAll(stream.Body)
	}()
	select {
	case <-readDone:
	case <-time.After(2 * time.Second):
		t.Fatal("active SSE stream did not terminate after shutdown deadline expired")
	}
}

func TestStartServesMultipleChatModelsAndModelCatalog(t *testing.T) {
	server, err := Start(io.Discard, config.Config{
		Name:                    "test-app",
		HTTPAddress:             "127.0.0.1:0",
		ModelIDs:                []string{"gpt-4o-mock", "claude-mock"},
		EmbeddingModelID:        "embed-mock",
		EmbeddingDimensions:     16,
		DecisionModelIDs:        []string{"typesafe/jev-mock"},
		DefaultCompletionTokens: 8,
		MaxCompletionTokens:     64,
		StreamTokensPerChunk:    2,
		ResponseStoreTTL:        time.Hour,
		ResponseStoreMaxEntries: 1_000,
		ResponseStoreMaxBytes:   8 << 20,
	})
	if err != nil {
		t.Fatalf("Start() error = %v", err)
	}
	t.Cleanup(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		_ = server.Shutdown(ctx)
	})

	client := &http.Client{Transport: &http.Transport{DisableKeepAlives: true}}
	baseURL := "http://" + server.HTTPAddress()

	modelsResp, err := client.Get(baseURL + "/v1/models")
	if err != nil {
		t.Fatal(err)
	}
	var catalog struct {
		Object string `json:"object"`
		Data   []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	decodeErr := json.NewDecoder(modelsResp.Body).Decode(&catalog)
	_ = modelsResp.Body.Close()
	if decodeErr != nil {
		t.Fatal(decodeErr)
	}
	wantIDs := []string{"gpt-4o-mock", "claude-mock", "embed-mock", "typesafe/jev-mock"}
	if modelsResp.StatusCode != http.StatusOK || catalog.Object != "list" || len(catalog.Data) != len(wantIDs) {
		t.Fatalf("GET /v1/models = %d %+v", modelsResp.StatusCode, catalog)
	}
	for index, wantID := range wantIDs {
		if catalog.Data[index].ID != wantID {
			t.Fatalf("catalog.Data[%d].ID = %q, want %q", index, catalog.Data[index].ID, wantID)
		}
	}

	chatResp, err := client.Post(baseURL+"/v1/chat/completions", "application/json",
		strings.NewReader(`{"model":"gpt-4o-mock","messages":[{"role":"user","content":"Hello"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	_ = chatResp.Body.Close()
	if chatResp.StatusCode != http.StatusOK {
		t.Fatalf("chat status = %d", chatResp.StatusCode)
	}

	anthropicReq, err := http.NewRequest(http.MethodPost, baseURL+"/v1/messages",
		strings.NewReader(`{"model":"claude-mock","max_tokens":8,"messages":[{"role":"user","content":"Hello"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	anthropicReq.Header.Set("Content-Type", "application/json")
	anthropicReq.Header.Set("anthropic-version", "2023-06-01")
	anthropicResp, err := client.Do(anthropicReq)
	if err != nil {
		t.Fatal(err)
	}
	_ = anthropicResp.Body.Close()
	if anthropicResp.StatusCode != http.StatusOK {
		t.Fatalf("anthropic status = %d", anthropicResp.StatusCode)
	}

	embedResp, err := client.Post(baseURL+"/v1/embeddings", "application/json",
		strings.NewReader(`{"model":"embed-mock","input":"Hello"}`))
	if err != nil {
		t.Fatal(err)
	}
	_ = embedResp.Body.Close()
	if embedResp.StatusCode != http.StatusOK {
		t.Fatalf("embeddings status = %d", embedResp.StatusCode)
	}

	for _, path := range []string{"/api/alpha/decisions", "/api/v1/systemone"} {
		decResp, err := client.Post(baseURL+path, "application/json",
			strings.NewReader(`{"model":"typesafe/jev-mock","state":"Hello","questions":{"ok":{"type":"noul"}}}`))
		if err != nil {
			t.Fatal(err)
		}
		_ = decResp.Body.Close()
		if decResp.StatusCode != http.StatusOK {
			t.Fatalf("%s status = %d", path, decResp.StatusCode)
		}
	}
}

func TestRunWithDiagnostics(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	output := notifyingWriter{ready: make(chan struct{})}
	errors := make(chan error, 1)

	go func() {
		errors <- Run(ctx, &output, config.Config{
			Name:                    "test-app",
			HTTPAddress:             "127.0.0.1:0",
			PPROFAddress:            "127.0.0.1:0",
			ModelID:                 "mock-chat-model",
			DefaultCompletionTokens: 8,
			MaxCompletionTokens:     64,
			StreamTokensPerChunk:    2,
			ResponseStoreTTL:        time.Hour,
			ResponseStoreMaxEntries: 1_000,
			ResponseStoreMaxBytes:   8 << 20,
		})
	}()

	select {
	case <-output.ready:
		deadline := time.After(3 * time.Second)
		for !strings.Contains(output.String(), "diagnostics listening on 127.0.0.1:") {
			select {
			case <-deadline:
				t.Fatal("Run() did not report the diagnostics server")
			case <-time.After(time.Millisecond):
			}
		}
		cancel()
	case <-time.After(3 * time.Second):
		t.Fatal("Run() did not start the servers")
	}

	select {
	case err := <-errors:
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("Run() did not stop the servers")
	}
}

type notifyingWriter struct {
	bytes.Buffer
	mu    sync.Mutex
	once  sync.Once
	ready chan struct{}
}

func (w *notifyingWriter) Write(value []byte) (int, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	written, err := w.Buffer.Write(value)
	w.once.Do(func() { close(w.ready) })
	return written, err
}

func (w *notifyingWriter) String() string {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.Buffer.String()
}
