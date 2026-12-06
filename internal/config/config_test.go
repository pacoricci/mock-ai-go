package config

import (
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/pacoricci/mock-ai-go/internal/decision"
	"github.com/pacoricci/mock-ai-go/internal/embedding"
)

func TestFromEnv(t *testing.T) {
	t.Setenv("APP_NAME", "custom-name")
	t.Setenv("HTTP_ADDR", "127.0.0.1:9000")
	t.Setenv("PPROF_ADDR", "127.0.0.1:6060")
	t.Setenv("MODEL_ID", "custom-model")
	t.Setenv("MODEL_IDS", "")
	t.Setenv("EMBEDDING_MODEL_ID", "custom-embedding")
	t.Setenv("EMBEDDING_DIMENSIONS", "256")
	t.Setenv("DECISION_MODEL_ID", "custom-decision")
	t.Setenv("DECISION_MODEL_IDS", "")
	t.Setenv("DEFAULT_COMPLETION_TOKENS", "24")
	t.Setenv("MAX_COMPLETION_TOKENS", "2048")
	t.Setenv("TEXT_MIN_TOKENS", "128")
	t.Setenv("TEXT_MAX_TOKENS", "256")
	t.Setenv("SSE_TOKENS_PER_CHUNK", "3")
	t.Setenv("SSE_DELAY", "25ms")
	t.Setenv("SSE_DELAY_JITTER", "5ms")
	t.Setenv("SSE_INITIAL_DELAY", "100ms")
	t.Setenv("RESPONSE_STORE_TTL", "2h")
	t.Setenv("RESPONSE_STORE_MAX_ENTRIES", "250")
	t.Setenv("RESPONSE_STORE_MAX_BYTES", "1048576")

	cfg, err := FromEnv()
	if err != nil {
		t.Fatalf("FromEnv() error = %v", err)
	}
	want := Config{
		Name:                    "custom-name",
		HTTPAddress:             "127.0.0.1:9000",
		PPROFAddress:            "127.0.0.1:6060",
		ModelID:                 "custom-model",
		ModelIDs:                []string{"custom-model"},
		EmbeddingModelID:        "custom-embedding",
		EmbeddingDimensions:     256,
		DecisionModelID:         "custom-decision",
		DecisionModelIDs:        []string{"custom-decision"},
		DefaultCompletionTokens: 24,
		MaxCompletionTokens:     2048,
		MinTextTokens:           128,
		MaxTextTokens:           256,
		StreamTokensPerChunk:    3,
		StreamDelay:             25 * time.Millisecond,
		StreamDelayJitter:       5 * time.Millisecond,
		StreamInitialDelay:      100 * time.Millisecond,
		ResponseStoreTTL:        2 * time.Hour,
		ResponseStoreMaxEntries: 250,
		ResponseStoreMaxBytes:   1 << 20,
	}
	if !reflect.DeepEqual(cfg, want) {
		t.Fatalf("FromEnv() = %#v, want %#v", cfg, want)
	}
}

func TestFromEnvUsesDefault(t *testing.T) {
	for _, name := range []string{
		"APP_NAME",
		"HTTP_ADDR",
		"PPROF_ADDR",
		"MODEL_ID",
		"MODEL_IDS",
		"EMBEDDING_MODEL_ID",
		"EMBEDDING_DIMENSIONS",
		"DECISION_MODEL_ID",
		"DECISION_MODEL_IDS",
		"DEFAULT_COMPLETION_TOKENS",
		"MAX_COMPLETION_TOKENS",
		"TEXT_MIN_TOKENS",
		"TEXT_MAX_TOKENS",
		"SSE_TOKENS_PER_CHUNK",
		"SSE_DELAY",
		"SSE_DELAY_JITTER",
		"SSE_INITIAL_DELAY",
		"RESPONSE_STORE_TTL",
		"RESPONSE_STORE_MAX_ENTRIES",
		"RESPONSE_STORE_MAX_BYTES",
	} {
		t.Setenv(name, "")
	}

	cfg, err := FromEnv()
	if err != nil {
		t.Fatalf("FromEnv() error = %v", err)
	}
	want := Config{
		Name:                    defaultName,
		HTTPAddress:             defaultHTTPAddress,
		PPROFAddress:            "",
		ModelID:                 defaultModelID,
		ModelIDs:                []string{defaultModelID},
		EmbeddingModelID:        embedding.DefaultModelID,
		EmbeddingDimensions:     embedding.DefaultDimensions,
		DecisionModelID:         decision.DefaultModelID,
		DecisionModelIDs:        []string{decision.DefaultModelID},
		DefaultCompletionTokens: defaultCompletionTokens,
		MaxCompletionTokens:     defaultMaxCompletionTokens,
		MinTextTokens:           defaultMinTextTokens,
		MaxTextTokens:           defaultMaxTextTokens,
		StreamTokensPerChunk:    defaultStreamTokensPerChunk,
		StreamDelay:             100 * time.Millisecond,
		StreamDelayJitter:       20 * time.Millisecond,
		StreamInitialDelay:      800 * time.Millisecond,
		ResponseStoreTTL:        defaultResponseStoreTTL,
		ResponseStoreMaxEntries: defaultResponseStoreEntries,
		ResponseStoreMaxBytes:   defaultResponseStoreBytes,
	}
	if !reflect.DeepEqual(cfg, want) {
		t.Fatalf("FromEnv() = %#v, want %#v", cfg, want)
	}
}

func TestFromEnvParsesMultipleModelIDs(t *testing.T) {
	t.Setenv("MODEL_ID", "")
	t.Setenv("MODEL_IDS", "gpt-4o, claude-sonnet-4-5 , org/custom-model")

	cfg, err := FromEnv()
	if err != nil {
		t.Fatalf("FromEnv() error = %v", err)
	}
	want := []string{"gpt-4o", "claude-sonnet-4-5", "org/custom-model"}
	if cfg.ModelID != "gpt-4o" || !reflect.DeepEqual(cfg.ModelIDs, want) || !reflect.DeepEqual(cfg.ChatModelIDs(), want) {
		t.Fatalf("models = %q / %#v, want %#v", cfg.ModelID, cfg.ModelIDs, want)
	}
	fallback := Config{ModelID: "single-model"}
	if !reflect.DeepEqual(fallback.ChatModelIDs(), []string{"single-model"}) {
		t.Fatalf("ChatModelIDs() fallback = %#v", fallback.ChatModelIDs())
	}
}

func TestFromEnvParsesMultipleDecisionModelIDs(t *testing.T) {
	t.Setenv("DECISION_MODEL_ID", "")
	t.Setenv("DECISION_MODEL_IDS", "typesafe/jev-1.14, google/gemini-decision-1")

	cfg, err := FromEnv()
	if err != nil {
		t.Fatalf("FromEnv() error = %v", err)
	}
	want := []string{"typesafe/jev-1.14", "google/gemini-decision-1"}
	if cfg.DecisionModelID != "typesafe/jev-1.14" || !reflect.DeepEqual(cfg.DecisionModelIDs, want) || !reflect.DeepEqual(cfg.ResolvedDecisionModelIDs(), want) {
		t.Fatalf("decision models = %q / %#v, want %#v", cfg.DecisionModelID, cfg.DecisionModelIDs, want)
	}
	if !reflect.DeepEqual((Config{}).ResolvedDecisionModelIDs(), []string{decision.DefaultModelID}) {
		t.Fatalf("default ResolvedDecisionModelIDs() = %#v", (Config{}).ResolvedDecisionModelIDs())
	}
	if !reflect.DeepEqual((Config{DecisionModelID: "jev-latest"}).ResolvedDecisionModelIDs(), []string{"jev-latest"}) {
		t.Fatalf("single ResolvedDecisionModelIDs() = %#v", (Config{DecisionModelID: "jev-latest"}).ResolvedDecisionModelIDs())
	}
}

func TestFromEnvAllowsDisablingTextLengthSampling(t *testing.T) {
	t.Setenv("TEXT_MIN_TOKENS", "0")
	t.Setenv("TEXT_MAX_TOKENS", "0")
	cfg, err := FromEnv()
	if err != nil {
		t.Fatal(err)
	}
	if cfg.MinTextTokens != 0 || cfg.MaxTextTokens != 0 {
		t.Fatalf("text range = %d..%d, want disabled", cfg.MinTextTokens, cfg.MaxTextTokens)
	}
}

func TestFromEnvFitsDefaultTextRangeWithinCompletionLimit(t *testing.T) {
	t.Setenv("TEXT_MIN_TOKENS", "")
	t.Setenv("TEXT_MAX_TOKENS", "")
	t.Setenv("DEFAULT_COMPLETION_TOKENS", "32")

	t.Run("cap intersects the default range", func(t *testing.T) {
		t.Setenv("MAX_COMPLETION_TOKENS", "256")
		cfg, err := FromEnv()
		if err != nil {
			t.Fatal(err)
		}
		if cfg.MinTextTokens != 128 || cfg.MaxTextTokens != 256 {
			t.Fatalf("text range = %d..%d, want 128..256", cfg.MinTextTokens, cfg.MaxTextTokens)
		}
	})
	t.Run("cap is below the default range", func(t *testing.T) {
		t.Setenv("MAX_COMPLETION_TOKENS", "64")
		cfg, err := FromEnv()
		if err != nil {
			t.Fatal(err)
		}
		if cfg.MinTextTokens != 64 || cfg.MaxTextTokens != 64 {
			t.Fatalf("text range = %d..%d, want 64..64", cfg.MinTextTokens, cfg.MaxTextTokens)
		}
	})
}

func TestFromEnvAllowsDisablingStreamPacing(t *testing.T) {
	t.Setenv("SSE_DELAY", "0s")
	t.Setenv("SSE_DELAY_JITTER", "0s")
	t.Setenv("SSE_INITIAL_DELAY", "0s")

	cfg, err := FromEnv()
	if err != nil {
		t.Fatalf("FromEnv() error = %v", err)
	}
	if cfg.StreamDelay != 0 || cfg.StreamDelayJitter != 0 || cfg.StreamInitialDelay != 0 {
		t.Fatalf("Expected disabled pacing, got delay %s, jitter %s, initial delay %s",
			cfg.StreamDelay, cfg.StreamDelayJitter, cfg.StreamInitialDelay)
	}
}

func TestFromEnvRejectsInvalidValues(t *testing.T) {
	tests := []struct {
		name    string
		values  map[string]string
		message string
	}{
		{name: "embedding zero", values: map[string]string{"EMBEDDING_DIMENSIONS": "0"}, message: "EMBEDDING_DIMENSIONS"},
		{name: "embedding too large", values: map[string]string{"EMBEDDING_DIMENSIONS": "4097"}, message: "EMBEDDING_DIMENSIONS"},
		{name: "embedding blank model", values: map[string]string{"EMBEDDING_MODEL_ID": " "}, message: "must not be blank"},
		{name: "blank chat model", values: map[string]string{"MODEL_ID": " "}, message: "MODEL_ID must not be blank"},
		{name: "both model id and list", values: map[string]string{"MODEL_ID": "a", "MODEL_IDS": "b"}, message: "cannot both be set"},
		{name: "empty entry in model list", values: map[string]string{"MODEL_IDS": "a,,b"}, message: "empty model IDs"},
		{name: "duplicate in model list", values: map[string]string{"MODEL_IDS": "a, a"}, message: "duplicate model ID"},
		{name: "invalid UTF-8 model list", values: map[string]string{"MODEL_IDS": "a,\xff"}, message: "valid UTF-8"},
		{name: "embedding matches chat model", values: map[string]string{"MODEL_IDS": "a,shared", "EMBEDDING_MODEL_ID": "shared"}, message: "must be distinct"},
		{name: "blank decision model", values: map[string]string{"DECISION_MODEL_ID": " "}, message: "DECISION_MODEL_ID must not be blank"},
		{name: "both decision model id and list", values: map[string]string{"DECISION_MODEL_ID": "a", "DECISION_MODEL_IDS": "b"}, message: "cannot both be set"},
		{name: "duplicate in decision list", values: map[string]string{"DECISION_MODEL_IDS": "d1, d1"}, message: "duplicate model ID"},
		{name: "decision matches chat model", values: map[string]string{"MODEL_ID": "shared", "DECISION_MODEL_ID": "shared"}, message: "must be distinct from chat model IDs"},
		{name: "decision matches embedding model", values: map[string]string{"EMBEDDING_MODEL_ID": "shared", "DECISION_MODEL_ID": "shared"}, message: "must be distinct from EMBEDDING_MODEL_ID"},
		{name: "default tokens", values: map[string]string{"DEFAULT_COMPLETION_TOKENS": "zero"}, message: "DEFAULT_COMPLETION_TOKENS"},
		{name: "max tokens", values: map[string]string{"MAX_COMPLETION_TOKENS": "0"}, message: "MAX_COMPLETION_TOKENS"},
		{name: "negative text minimum", values: map[string]string{"TEXT_MIN_TOKENS": "-1"}, message: "TEXT_MIN_TOKENS"},
		{name: "invalid text maximum", values: map[string]string{"TEXT_MAX_TOKENS": "many"}, message: "TEXT_MAX_TOKENS"},
		{name: "reversed text range", values: map[string]string{"TEXT_MIN_TOKENS": "513"}, message: "ordered"},
		{name: "text range exceeds max", values: map[string]string{"TEXT_MAX_TOKENS": "4097"}, message: "within MAX_COMPLETION_TOKENS"},
		{name: "one zero text bound", values: map[string]string{"TEXT_MIN_TOKENS": "0"}, message: "both be zero"},
		{name: "default exceeds max", values: map[string]string{"DEFAULT_COMPLETION_TOKENS": "10", "MAX_COMPLETION_TOKENS": "9"}, message: "must not exceed"},
		{name: "chunk tokens", values: map[string]string{"SSE_TOKENS_PER_CHUNK": "-1"}, message: "SSE_TOKENS_PER_CHUNK"},
		{name: "delay", values: map[string]string{"SSE_DELAY": "yesterday"}, message: "SSE_DELAY"},
		{name: "negative delay", values: map[string]string{"SSE_DELAY": "-1s"}, message: "SSE_DELAY"},
		{name: "jitter", values: map[string]string{"SSE_DELAY_JITTER": "sometimes"}, message: "SSE_DELAY_JITTER"},
		{name: "negative jitter", values: map[string]string{"SSE_DELAY_JITTER": "-1ns"}, message: "SSE_DELAY_JITTER"},
		{name: "initial delay", values: map[string]string{"SSE_INITIAL_DELAY": "later"}, message: "SSE_INITIAL_DELAY"},
		{name: "negative initial delay", values: map[string]string{"SSE_INITIAL_DELAY": "-1ns"}, message: "SSE_INITIAL_DELAY"},
		{name: "delay jitter overflow", values: map[string]string{"SSE_DELAY": "2562047h47m16.854775807s", "SSE_DELAY_JITTER": "1ns"}, message: "exceeds"},
		{name: "response store TTL", values: map[string]string{"RESPONSE_STORE_TTL": "0s"}, message: "RESPONSE_STORE_TTL"},
		{name: "response store entries", values: map[string]string{"RESPONSE_STORE_MAX_ENTRIES": "0"}, message: "RESPONSE_STORE_MAX_ENTRIES"},
		{name: "response store bytes", values: map[string]string{"RESPONSE_STORE_MAX_BYTES": "-1"}, message: "RESPONSE_STORE_MAX_BYTES"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			for name, value := range tt.values {
				t.Setenv(name, value)
			}

			_, err := FromEnv()
			if err == nil || !strings.Contains(err.Error(), tt.message) {
				t.Fatalf("FromEnv() error = %v, want message containing %q", err, tt.message)
			}
		})
	}
}
