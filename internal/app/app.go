// Package app coordinates the application lifecycle.
package app

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"time"

	"github.com/pacoricci/mock-ai-go/docs"
	"github.com/pacoricci/mock-ai-go/internal/anthropic"
	"github.com/pacoricci/mock-ai-go/internal/chat"
	"github.com/pacoricci/mock-ai-go/internal/config"
	"github.com/pacoricci/mock-ai-go/internal/decision"
	"github.com/pacoricci/mock-ai-go/internal/diagnostics"
	"github.com/pacoricci/mock-ai-go/internal/embedding"
	"github.com/pacoricci/mock-ai-go/internal/model"
	"github.com/pacoricci/mock-ai-go/internal/openai"
	"github.com/pacoricci/mock-ai-go/internal/openrouter"
)

const (
	httpReadHeaderTimeout = 5 * time.Second
	httpIdleTimeout       = 60 * time.Second
	shutdownGracePeriod   = 5 * time.Second
)

// Server owns the application listeners and their lifecycle. Callers that use
// Start must call Shutdown and may observe unexpected termination through Done.
type Server struct {
	httpServer        *http.Server
	listener          net.Listener
	diagnosticsServer *diagnostics.Server
	cancelBase        context.CancelFunc
	done              chan error
}

// Start starts the application listeners and returns without waiting for them
// to terminate. Address methods return the resolved listener addresses, which
// is useful when the configuration requests an ephemeral port.
func Start(output io.Writer, cfg config.Config) (*Server, error) {
	mockOptions := chat.MockOptions{
		DefaultCompletionTokens: cfg.DefaultCompletionTokens,
		MaxCompletionTokens:     cfg.MaxCompletionTokens,
		MinTextTokens:           cfg.MinTextTokens,
		MaxTextTokens:           cfg.MaxTextTokens,
		StreamTokensPerChunk:    cfg.StreamTokensPerChunk,
		StreamDelay:             cfg.StreamDelay,
		StreamDelayJitter:       cfg.StreamDelayJitter,
		StreamInitialDelay:      cfg.StreamInitialDelay,
	}
	modelIDs := cfg.ChatModelIDs()
	chatModels := make([]chat.Model, 0, len(modelIDs))
	for _, modelID := range modelIDs {
		chatModel, err := chat.NewMockModel(modelID, mockOptions)
		if err != nil {
			return nil, fmt.Errorf("create chat model: %w", err)
		}
		chatModels = append(chatModels, chatModel)
	}
	registry, err := chat.NewRegistry(chatModels...)
	if err != nil {
		return nil, fmt.Errorf("create chat registry: %w", err)
	}

	embeddingModel, err := embedding.NewMockModel(cfg.EmbeddingModelID, cfg.EmbeddingDimensions)
	if err != nil {
		return nil, fmt.Errorf("create embedding model: %w", err)
	}
	embeddingHandler, err := openai.NewEmbeddingsHandler(embeddingModel)
	if err != nil {
		return nil, fmt.Errorf("create embeddings handler: %w", err)
	}

	decisionModelIDs := cfg.ResolvedDecisionModelIDs()
	decisionModels := make([]decision.Model, 0, len(decisionModelIDs))
	for _, decisionID := range decisionModelIDs {
		decisionModel, err := decision.NewMockModel(decisionID)
		if err != nil {
			return nil, fmt.Errorf("create decision model: %w", err)
		}
		decisionModels = append(decisionModels, decisionModel)
	}
	decisionRegistry, err := decision.NewRegistry(decisionModels...)
	if err != nil {
		return nil, fmt.Errorf("create decision registry: %w", err)
	}
	openRouterHandler, err := openrouter.NewHandler(decisionRegistry)
	if err != nil {
		return nil, fmt.Errorf("create OpenRouter handler: %w", err)
	}

	extraModels := make([]model.Info, 0, 1+len(decisionModels))
	extraModels = append(extraModels, model.Info{ID: embeddingModel.ID(), Kind: model.KindEmbedding})
	extraModels = append(extraModels, decisionRegistry.List()...)

	handler, err := openai.NewHandler(registry, openai.ResponseStoreOptions{
		TTL:        cfg.ResponseStoreTTL,
		MaxEntries: cfg.ResponseStoreMaxEntries,
		MaxBytes:   cfg.ResponseStoreMaxBytes,
	}, extraModels...)
	if err != nil {
		return nil, fmt.Errorf("create OpenAI handler: %w", err)
	}
	anthropicHandler, err := anthropic.NewHandler(registry)
	if err != nil {
		return nil, fmt.Errorf("create Anthropic handler: %w", err)
	}

	listener, err := net.Listen("tcp", cfg.HTTPAddress)
	if err != nil {
		return nil, fmt.Errorf("listen on %s: %w", cfg.HTTPAddress, err)
	}

	var diagnosticsServer *diagnostics.Server
	if cfg.PPROFAddress != "" {
		diagnosticsServer, err = diagnostics.Start(cfg.PPROFAddress)
		if err != nil {
			_ = listener.Close()
			return nil, fmt.Errorf("listen for diagnostics on %s: %w", cfg.PPROFAddress, err)
		}
	}

	if _, err := fmt.Fprintf(output, "%s listening on %s\n", cfg.Name, listener.Addr()); err != nil {
		shutdownDiagnostics(diagnosticsServer)
		_ = listener.Close()
		return nil, fmt.Errorf("write startup message: %w", err)
	}
	if diagnosticsServer != nil {
		if _, err := fmt.Fprintf(output, "diagnostics listening on %s\n", diagnosticsServer.Addr()); err != nil {
			shutdownDiagnostics(diagnosticsServer)
			_ = listener.Close()
			return nil, fmt.Errorf("write diagnostics startup message: %w", err)
		}
	}

	baseCtx, cancelBase := context.WithCancel(context.Background())
	httpServer := &http.Server{
		Handler:           newHTTPHandler(handler, anthropicHandler, embeddingHandler, openRouterHandler),
		ReadHeaderTimeout: httpReadHeaderTimeout,
		IdleTimeout:       httpIdleTimeout,
		BaseContext:       func(net.Listener) context.Context { return baseCtx },
	}
	server := &Server{
		httpServer:        httpServer,
		listener:          listener,
		diagnosticsServer: diagnosticsServer,
		cancelBase:        cancelBase,
		done:              make(chan error, 1),
	}
	httpDone := make(chan error, 1)
	go func() {
		httpDone <- httpServer.Serve(listener)
	}()
	go server.observe(httpDone)
	return server, nil
}

// Run starts the application and blocks until its work is complete.
func Run(ctx context.Context, output io.Writer, cfg config.Config) error {
	if err := ctx.Err(); err != nil {
		return fmt.Errorf("application context: %w", err)
	}

	server, err := Start(output, cfg)
	if err != nil {
		return err
	}

	select {
	case err = <-server.Done():
	case <-ctx.Done():
	}
	shutdownContext, cancel := context.WithTimeout(context.Background(), shutdownGracePeriod)
	defer cancel()
	if shutdownErr := server.Shutdown(shutdownContext); shutdownErr != nil {
		return errors.Join(err, fmt.Errorf("shutdown servers: %w", shutdownErr))
	}
	return err
}

// HTTPAddress returns the resolved public API listener address.
func (s *Server) HTTPAddress() string {
	return s.listener.Addr().String()
}

// DiagnosticsAddress returns the resolved private diagnostics listener address,
// or an empty string when diagnostics are disabled.
func (s *Server) DiagnosticsAddress() string {
	if s.diagnosticsServer == nil {
		return ""
	}
	return s.diagnosticsServer.Addr().String()
}

// Done reports the first unexpected listener termination. The channel produces
// exactly one value; a nil value means the server was shut down normally.
func (s *Server) Done() <-chan error {
	return s.done
}

// Shutdown gracefully stops every listener owned by the server. If ctx expires
// before active requests finish, remaining request contexts are canceled and
// open connections are closed.
func (s *Server) Shutdown(ctx context.Context) error {
	defer s.cancelBase()

	shutdownHTTP := func() error {
		err := s.httpServer.Shutdown(ctx)
		if err != nil {
			s.cancelBase()
			_ = s.httpServer.Close()
		}
		return err
	}
	if s.diagnosticsServer == nil {
		return shutdownHTTP()
	}
	diagnosticsDone := make(chan error, 1)
	go func() {
		diagnosticsDone <- s.diagnosticsServer.Shutdown(ctx)
	}()
	return errors.Join(shutdownHTTP(), <-diagnosticsDone)
}

func (s *Server) observe(httpDone <-chan error) {
	var diagnosticsDone <-chan error
	if s.diagnosticsServer != nil {
		diagnosticsDone = s.diagnosticsServer.Done()
	}

	select {
	case err := <-httpDone:
		if errors.Is(err, http.ErrServerClosed) {
			err = nil
		} else {
			s.cancelBase()
			if err != nil {
				err = fmt.Errorf("serve HTTP: %w", err)
			}
		}
		s.done <- err
	case err := <-diagnosticsDone:
		if err != nil {
			err = fmt.Errorf("serve diagnostics: %w", err)
		}
		s.done <- err
	}
}

func newHTTPHandler(openAIHandler, anthropicHandler, embeddingHandler, openRouterHandler http.Handler) http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", serveHealthz)
	mux.Handle("/v1/embeddings", embeddingHandler)
	mux.Handle("/v1/embeddings/", embeddingHandler)
	mux.Handle("/v1/messages", anthropicHandler)
	mux.Handle("/v1/messages/", anthropicHandler)
	mux.Handle("/v1/systemone", openRouterHandler)
	mux.Handle("/v1/systemone/", openRouterHandler)
	mux.Handle("/alpha/decisions", openRouterHandler)
	mux.Handle("/alpha/decisions/", openRouterHandler)
	mux.Handle("/api/v1/systemone", openRouterHandler)
	mux.Handle("/api/v1/systemone/", openRouterHandler)
	mux.Handle("/api/alpha/decisions", openRouterHandler)
	mux.Handle("/api/alpha/decisions/", openRouterHandler)
	mux.Handle("/v1/", openAIHandler)
	mux.Handle("/", docs.NewHandler())
	return mux
}

func serveHealthz(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		w.Header().Set("Allow", "GET, HEAD")
		w.WriteHeader(http.StatusMethodNotAllowed)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	if r.Method == http.MethodHead {
		w.WriteHeader(http.StatusOK)
		return
	}
	_, _ = io.WriteString(w, "{\"status\":\"ok\"}\n")
}

func shutdownDiagnostics(server *diagnostics.Server) {
	if server == nil {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), shutdownGracePeriod)
	defer cancel()
	_ = server.Shutdown(ctx)
}
