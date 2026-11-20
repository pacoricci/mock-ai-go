package loadgen

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"
)

func TestMetricSummaryUsesObservedValues(t *testing.T) {
	t.Parallel()

	snapshots := []map[string]float64{
		{"goroutines": 10, "baseline_only": 4, totalMemoryMetric: 500},
		{"goroutines": 25, "late_gauge": -2, totalMemoryMetric: 800, releasedMemoryMetric: 200},
		{"goroutines": 15, "late_gauge": -3, totalMemoryMetric: 700, releasedMemoryMetric: 250},
	}
	var scrapes atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		values := snapshots[scrapes.Add(1)-1]
		if err := json.NewEncoder(w).Encode(map[string]any{"values": values}); err != nil {
			t.Errorf("write metrics: %v", err)
		}
	}))
	defer server.Close()

	collector := newMetricCollector(server.URL)
	if err := collector.initialSample(t.Context()); err != nil {
		t.Fatal(err)
	}
	if err := collector.sample(t.Context()); err != nil {
		t.Fatal(err)
	}
	collector.finalSample()
	summary := collector.summary()
	if summary.Samples != 3 || summary.End["goroutines"] != 15 || summary.Peak["goroutines"] != 25 ||
		summary.Peak["late_gauge"] != -2 || summary.Delta["goroutines"] != 5 || summary.Peak[derivedGoResidentMetric] != 600 {
		t.Fatalf("summary = %+v", summary)
	}
	if _, ok := summary.Start[derivedGoResidentMetric]; ok {
		t.Fatalf("derived memory with missing released metric: %+v", summary.Start)
	}
	for _, missing := range []string{"baseline_only", "late_gauge", derivedGoResidentMetric} {
		if _, ok := summary.Delta[missing]; ok {
			t.Errorf("delta for %q without both observations: %+v", missing, summary.Delta)
		}
	}
}

func TestRunIgnoresPeriodicScrapeCanceledWithWorkload(t *testing.T) {
	t.Parallel()

	periodicScrape := make(chan struct{})
	var scrapes atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/metrics" {
			if scrapes.Add(1) == 2 {
				close(periodicScrape)
				<-r.Context().Done()
				return
			}
			_, _ = fmt.Fprint(w, `{"values":{"goroutines":10}}`)
			return
		}
		select {
		case <-periodicScrape:
		case <-r.Context().Done():
			return
		}
		writeMetricsTestStream(w)
	}))
	defer server.Close()

	scenario := metricsTestScenario(server.URL)
	scenario.Duration = Duration(10 * time.Second)
	result, err := Run(t.Context(), scenario)
	if err != nil {
		t.Fatal(err)
	}
	if result.Completed != 1 || result.ServerMetrics == nil ||
		result.ServerMetrics.Samples != 2 || result.ServerMetrics.ScrapeErrors != 0 {
		t.Fatalf("unexpected result: %+v, metrics: %+v", result, result.ServerMetrics)
	}
}

func TestRunRequiresComparableMemorySamples(t *testing.T) {
	t.Parallel()

	baseline := map[string]float64{heapObjectsMetric: 100, heapStacksMetric: 20, totalMemoryMetric: 500, releasedMemoryMetric: 100}
	end := map[string]float64{heapObjectsMetric: 160, heapStacksMetric: 30, totalMemoryMetric: 600, releasedMemoryMetric: 150}
	partial := map[string]float64{"goroutines": 10}
	for _, test := range []struct {
		name       string
		baseline   map[string]float64
		end        map[string]float64
		wantMemory *MemoryPerStream
	}{
		{name: "complete", baseline: baseline, end: end, wantMemory: &MemoryPerStream{HeapObjectBytes: 60, StackBytes: 10, GoResidentBytes: 50}},
		{name: "missing baseline", baseline: partial, end: end},
		{name: "missing end", baseline: baseline, end: partial},
		{name: "failed end", baseline: baseline},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			var scrapes atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path != "/metrics" {
					writeMetricsTestStream(w)
					return
				}
				values := test.end
				if scrapes.Add(1) == 1 {
					values = test.baseline
				}
				if values == nil {
					w.WriteHeader(http.StatusServiceUnavailable)
					return
				}
				if err := json.NewEncoder(w).Encode(map[string]any{"values": values}); err != nil {
					t.Errorf("write metrics: %v", err)
				}
			}))
			defer server.Close()

			result, err := Run(t.Context(), metricsTestScenario(server.URL))
			if err != nil {
				t.Fatal(err)
			}
			if result.Completed != 1 || result.ServerMetrics == nil {
				t.Fatalf("unexpected result: %+v", result)
			}
			if test.wantMemory == nil {
				if result.MemoryPerStream != nil {
					t.Fatalf("memory estimate = %+v, want nil", result.MemoryPerStream)
				}
			} else if result.MemoryPerStream == nil || *result.MemoryPerStream != *test.wantMemory {
				t.Fatalf("memory estimate = %+v, want %+v", result.MemoryPerStream, test.wantMemory)
			}
			if test.end == nil && result.ServerMetrics.ScrapeErrors != 1 {
				t.Errorf("failed final scrape not counted: %+v", result.ServerMetrics)
			}
		})
	}
}

func metricsTestScenario(url string) Scenario {
	return Scenario{
		Name: "metrics", URL: url, MetricsURL: url + "/metrics", Connections: 1, Duration: Duration(time.Second),
		Request: Request{Model: "mock-chat-model", MaxCompletionTokens: 16},
	}
}

func writeMetricsTestStream(w http.ResponseWriter) {
	w.Header().Set("Content-Type", "text/event-stream")
	_, _ = fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\ndata: [DONE]\n\n")
}
