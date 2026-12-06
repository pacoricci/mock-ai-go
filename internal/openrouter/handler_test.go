package openrouter_test

import (
	"encoding/base64"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"github.com/pacoricci/mock-ai-go/internal/decision"
	"github.com/pacoricci/mock-ai-go/internal/openrouter"
)

func newTestHandler(t *testing.T, modelIDs ...string) *openrouter.Handler {
	t.Helper()
	if len(modelIDs) == 0 {
		modelIDs = []string{decision.DefaultModelID}
	}
	models := make([]decision.Model, 0, len(modelIDs))
	for _, id := range modelIDs {
		m, err := decision.NewMockModel(id)
		if err != nil {
			t.Fatalf("NewMockModel(%q) error = %v", id, err)
		}
		models = append(models, m)
	}
	registry, err := decision.NewRegistry(models...)
	if err != nil {
		t.Fatalf("NewRegistry() error = %v", err)
	}
	handler, err := openrouter.NewHandler(registry)
	if err != nil {
		t.Fatalf("NewHandler() error = %v", err)
	}
	return handler
}

func TestNewHandlerRejectsNilRegistry(t *testing.T) {
	if _, err := openrouter.NewHandler(nil); !errors.Is(err, openrouter.ErrNilDecisionRegistry) {
		t.Fatalf("NewHandler(nil) error = %v, want ErrNilDecisionRegistry", err)
	}
}

func TestHandlerServesAllEndpointsWithIdenticalAnswers(t *testing.T) {
	handler := newTestHandler(t, "typesafe/jev-1.14")
	imgB64 := base64.StdEncoding.EncodeToString([]byte("png-sample"))
	body := `{
		"model": "typesafe/jev-1.14",
		"state": [
			{"type": "text", "text": "Customer ticket with screenshot_1"},
			{"type": "image_url", "image_url": {"url": "https://example.com/img.png"}}
		],
		"assets": {
			"screenshot_1": {
				"type": "image",
				"format": "png",
				"data_base64": "` + imgB64 + `"
			}
		},
		"questions": {
			"is_bug": {
				"type": "noul",
				"instructions": "Is the customer reporting a defect?",
				"criteria": {
					"true": "Broken behavior",
					"false": "General inquiry"
				}
			},
			"team": {
				"type": "choice",
				"instructions": "Which team should own this?",
				"criteria": {
					"payments": "Checkout and billing",
					"frontend": "UI and rendering"
				}
			},
			"urgency": {
				"type": "score",
				"instructions": "How urgent is this?",
				"criteria": ["Low", "Medium", "High"]
			},
			"banner": {
				"type": "box",
				"instructions": "Locate the error banner in screenshot_1"
			}
		},
		"session_id": "sess-123",
		"user": "user-456",
		"provider": {"order": ["TypeSafe"]},
		"trace": {"trace_id": "trace-789"}
	}`

	paths := []string{
		"/api/alpha/decisions",
		"/api/v1/systemone",
		"/alpha/decisions",
		"/v1/systemone",
	}

	var firstAnswers map[string]any
	var firstUsage map[string]any
	seenIDs := make(map[string]struct{}, len(paths))

	for _, path := range paths {
		t.Run(path, func(t *testing.T) {
			rec := httptest.NewRecorder()
			req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
			handler.ServeHTTP(rec, req)

			if rec.Code != http.StatusOK {
				t.Fatalf("status = %d, want 200; body = %s", rec.Code, rec.Body.String())
			}
			if ct := rec.Header().Get("Content-Type"); ct != "application/json" {
				t.Fatalf("Content-Type = %q, want application/json", ct)
			}

			var payload map[string]any
			if err := json.Unmarshal(rec.Body.Bytes(), &payload); err != nil {
				t.Fatalf("unmarshal response: %v", err)
			}
			id, _ := payload["id"].(string)
			if !strings.HasPrefix(id, "gen-dec-mock-") {
				t.Fatalf("id = %q, want prefix gen-dec-mock-", id)
			}
			if _, dup := seenIDs[id]; dup {
				t.Fatalf("duplicate response id %q", id)
			}
			seenIDs[id] = struct{}{}

			if payload["model"] != "typesafe/jev-1.14" {
				t.Fatalf("model = %v, want typesafe/jev-1.14", payload["model"])
			}
			if payload["provider"] != "mock-ai-go" {
				t.Fatalf("provider = %v, want mock-ai-go", payload["provider"])
			}

			answers, ok := payload["answers"].(map[string]any)
			if !ok || len(answers) != 4 {
				t.Fatalf("answers = %#v", payload["answers"])
			}
			usage, ok := payload["usage"].(map[string]any)
			if !ok {
				t.Fatalf("usage = %#v", payload["usage"])
			}
			if usage["output_tokens"] != float64(0) || usage["cost"] != float64(0) {
				t.Fatalf("usage = %#v", usage)
			}

			if firstAnswers == nil {
				firstAnswers = answers
				firstUsage = usage
			} else {
				if !reflect.DeepEqual(answers, firstAnswers) {
					t.Fatalf("answers differed on %s:\ngot  = %#v\nwant = %#v", path, answers, firstAnswers)
				}
				if !reflect.DeepEqual(usage, firstUsage) {
					t.Fatalf("usage differed on %s:\ngot  = %#v\nwant = %#v", path, usage, firstUsage)
				}
			}
		})
	}
}

func TestHandlerErrorsAndStatusCodes(t *testing.T) {
	handler := newTestHandler(t, "mock-decision-model")
	validB64 := base64.StdEncoding.EncodeToString([]byte("abc"))

	tests := []struct {
		name       string
		method     string
		path       string
		body       string
		wantStatus int
		wantSubstr string
	}{
		{
			name:       "unknown path returns 404",
			method:     http.MethodPost,
			path:       "/api/alpha/decisions/extra",
			body:       `{}`,
			wantStatus: http.StatusNotFound,
			wantSubstr: "Unknown Decisions endpoint",
		},
		{
			name:       "GET returns 405",
			method:     http.MethodGet,
			path:       "/api/alpha/decisions",
			wantStatus: http.StatusMethodNotAllowed,
			wantSubstr: "Use POST",
		},
		{
			name:       "invalid UTF-8 returns 400",
			method:     http.MethodPost,
			path:       "/api/v1/systemone",
			body:       string([]byte{0xff, 0xfe}),
			wantStatus: http.StatusBadRequest,
			wantSubstr: "UTF-8",
		},
		{
			name:       "malformed JSON returns 400",
			method:     http.MethodPost,
			path:       "/api/alpha/decisions",
			body:       `{"model":`,
			wantStatus: http.StatusBadRequest,
			wantSubstr: "invalid JSON",
		},
		{
			name:       "trailing JSON returns 400",
			method:     http.MethodPost,
			path:       "/api/alpha/decisions",
			body:       `{"model":"mock-decision-model","state":"hi","questions":{"q":{"type":"noul"}}} {}`,
			wantStatus: http.StatusBadRequest,
			wantSubstr: "single JSON object",
		},
		{
			name:       "unknown top-level parameter returns 400",
			method:     http.MethodPost,
			path:       "/api/alpha/decisions",
			body:       `{"model":"mock-decision-model","state":"hi","questions":{"q":{"type":"noul"}},"stream":true}`,
			wantStatus: http.StatusBadRequest,
			wantSubstr: "unsupported parameter: stream",
		},
		{
			name:       "unknown model returns 404",
			method:     http.MethodPost,
			path:       "/api/alpha/decisions",
			body:       `{"model":"missing-model","state":"hi","questions":{"q":{"type":"noul"}}}`,
			wantStatus: http.StatusNotFound,
			wantSubstr: `The model "missing-model" does not exist`,
		},
		{
			name:       "unknown question field returns 400",
			method:     http.MethodPost,
			path:       "/v1/systemone",
			body:       `{"model":"mock-decision-model","state":"hi","questions":{"q":{"type":"noul","extra":1}}}`,
			wantStatus: http.StatusBadRequest,
			wantSubstr: "unsupported field",
		},
		{
			name:       "unknown asset field returns 400",
			method:     http.MethodPost,
			path:       "/api/alpha/decisions",
			body:       `{"model":"mock-decision-model","state":"see img","assets":{"img":{"format":"png","data_base64":"` + validB64 + `","part":"x"}},"questions":{"q":{"type":"noul"}}}`,
			wantStatus: http.StatusBadRequest,
			wantSubstr: `unsupported field "part"`,
		},
		{
			name:       "unused asset returns 400",
			method:     http.MethodPost,
			path:       "/api/alpha/decisions",
			body:       `{"model":"mock-decision-model","state":"nothing","assets":{"unused_img":{"format":"png","data_base64":"` + validB64 + `"}},"questions":{"q":{"type":"noul"}}}`,
			wantStatus: http.StatusBadRequest,
			wantSubstr: "unused_img",
		},
		{
			name:       "oversized session_id returns 400",
			method:     http.MethodPost,
			path:       "/api/alpha/decisions",
			body:       `{"model":"mock-decision-model","state":"hi","session_id":"` + strings.Repeat("a", 257) + `","questions":{"q":{"type":"noul"}}}`,
			wantStatus: http.StatusBadRequest,
			wantSubstr: "session_id",
		},
		{
			name:       "box with criteria returns 400",
			method:     http.MethodPost,
			path:       "/alpha/decisions",
			body:       `{"model":"mock-decision-model","state":"hi","questions":{"b":{"type":"box","instructions":"find it","criteria":["a"]}}}`,
			wantStatus: http.StatusBadRequest,
			wantSubstr: "must not include criteria",
		},
		{
			name:       "oversized body returns 413",
			method:     http.MethodPost,
			path:       "/api/alpha/decisions",
			body:       `{"model":"mock-decision-model","state":"` + strings.Repeat("x", 1<<20) + `","questions":{"q":{"type":"noul"}}}`,
			wantStatus: http.StatusRequestEntityTooLarge,
			wantSubstr: "1 MiB",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rec := httptest.NewRecorder()
			req := httptest.NewRequest(tt.method, tt.path, strings.NewReader(tt.body))
			handler.ServeHTTP(rec, req)

			if rec.Code != tt.wantStatus {
				t.Fatalf("status = %d, want %d; body = %s", rec.Code, tt.wantStatus, rec.Body.String())
			}
			if tt.wantStatus == http.StatusMethodNotAllowed && rec.Header().Get("Allow") != http.MethodPost {
				t.Fatalf("Allow header = %q, want POST", rec.Header().Get("Allow"))
			}

			var errEnv struct {
				Error struct {
					Code    int    `json:"code"`
					Message string `json:"message"`
				} `json:"error"`
			}
			if err := json.Unmarshal(rec.Body.Bytes(), &errEnv); err != nil {
				t.Fatalf("unmarshal error body %q: %v", rec.Body.String(), err)
			}
			if errEnv.Error.Code != tt.wantStatus {
				t.Fatalf("error.code = %d, want %d", errEnv.Error.Code, tt.wantStatus)
			}
			if !strings.Contains(errEnv.Error.Message, tt.wantSubstr) {
				t.Fatalf("error.message = %q, want substring %q", errEnv.Error.Message, tt.wantSubstr)
			}
		})
	}
}
