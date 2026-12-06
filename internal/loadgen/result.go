package loadgen

import (
	"math"
	"math/rand/v2"
	"runtime"
	"runtime/debug"
	"slices"
	"sync"
	"sync/atomic"
	"time"
)

const maxContentGapSamples = 100_000

// Result is the machine-readable outcome of a scenario.
type Result struct {
	Scenario    Scenario    `json:"scenario"`
	Environment Environment `json:"environment"`
	StartedAt   time.Time   `json:"started_at"`
	// FinishedAt marks the end of the workload, before final metrics collection.
	FinishedAt time.Time `json:"finished_at"`
	// ElapsedSeconds includes ramp-up and streaming, excluding metrics cleanup.
	ElapsedSeconds    float64          `json:"elapsed_seconds"`
	EventsPerSecond   float64          `json:"events_per_second"`
	BytesPerSecond    float64          `json:"bytes_per_second"`
	Attempted         uint64           `json:"attempted"`
	Connected         uint64           `json:"connected"`
	MaxActive         uint64           `json:"max_active"`
	Completed         uint64           `json:"completed"`
	Canceled          uint64           `json:"canceled"`
	Errors            uint64           `json:"errors"`
	Events            uint64           `json:"events"`
	Bytes             uint64           `json:"bytes"`
	UsageChunks       uint64           `json:"usage_chunks"`
	InvalidEvents     uint64           `json:"invalid_events"`
	InvalidUsage      uint64           `json:"invalid_usage"`
	OpenLatencyMillis LatencySummary   `json:"open_latency_ms"`
	ContentGapMillis  LatencySummary   `json:"content_gap_ms"`
	ServerMetrics     *MetricSummary   `json:"server_metrics,omitempty"`
	MemoryPerStream   *MemoryPerStream `json:"memory_per_active_stream,omitempty"`
	ErrorSamples      []string         `json:"error_samples,omitempty"`
}

// Environment identifies the executable and runtime used for a run.
type Environment struct {
	GoVersion    string `json:"go_version"`
	OS           string `json:"os"`
	Architecture string `json:"architecture"`
	GitCommit    string `json:"git_commit,omitempty"`
	GitModified  bool   `json:"git_modified,omitempty"`
}

// LatencySummary contains nearest-rank latency percentiles in milliseconds.
type LatencySummary struct {
	Count uint64  `json:"count"`
	Min   float64 `json:"min"`
	P50   float64 `json:"p50"`
	P95   float64 `json:"p95"`
	P99   float64 `json:"p99"`
	Max   float64 `json:"max"`
}

// MetricSummary summarizes server diagnostics. Delta includes metrics present in both Start and End.
type MetricSummary struct {
	URL          string             `json:"url"`
	Samples      uint64             `json:"samples"`
	Start        map[string]float64 `json:"start"`
	End          map[string]float64 `json:"end"`
	Peak         map[string]float64 `json:"peak"`
	Delta        map[string]float64 `json:"delta"`
	ScrapeErrors uint64             `json:"scrape_errors"`
}

// MemoryPerStream is the increase from baseline to peak divided by max active streams.
type MemoryPerStream struct {
	HeapObjectBytes float64 `json:"heap_object_bytes"`
	StackBytes      float64 `json:"stack_bytes"`
	GoResidentBytes float64 `json:"go_resident_estimate_bytes"`
}

type counters struct {
	attempted     atomic.Uint64
	connected     atomic.Uint64
	active        atomic.Uint64
	maxActive     atomic.Uint64
	completed     atomic.Uint64
	canceled      atomic.Uint64
	errors        atomic.Uint64
	events        atomic.Uint64
	bytes         atomic.Uint64
	usageChunks   atomic.Uint64
	invalidEvents atomic.Uint64
	invalidUsage  atomic.Uint64

	mu            sync.Mutex
	openLatencies []time.Duration
	contentGaps   latencyReservoir
	errorSamples  []string
}

func (c *counters) connectionOpened(latency time.Duration) {
	c.connected.Add(1)
	active := c.active.Add(1)
	for {
		maximum := c.maxActive.Load()
		if active <= maximum || c.maxActive.CompareAndSwap(maximum, active) {
			break
		}
	}
	c.mu.Lock()
	c.openLatencies = append(c.openLatencies, latency)
	c.mu.Unlock()
}

func (c *counters) connectionClosed() {
	c.active.Add(^uint64(0))
}

func (c *counters) addError(err error) {
	c.errors.Add(1)
	c.mu.Lock()
	if len(c.errorSamples) < 10 {
		c.errorSamples = append(c.errorSamples, err.Error())
	}
	c.mu.Unlock()
}

func (c *counters) addContentGaps(gaps []time.Duration) {
	if len(gaps) == 0 {
		return
	}
	c.mu.Lock()
	if c.contentGaps.maxSamples == 0 {
		c.contentGaps = newLatencyReservoir(maxContentGapSamples)
	}
	c.contentGaps.add(gaps)
	c.mu.Unlock()
}

// Result consumes the counters after all workers have returned.
func (c *counters) result(scenario Scenario, startedAt, finishedAt time.Time, elapsed time.Duration, serverMetrics *MetricSummary) Result {
	result := Result{
		Scenario:          scenario,
		Environment:       currentEnvironment(),
		StartedAt:         startedAt,
		FinishedAt:        finishedAt,
		ElapsedSeconds:    elapsed.Seconds(),
		Attempted:         c.attempted.Load(),
		Connected:         c.connected.Load(),
		MaxActive:         c.maxActive.Load(),
		Completed:         c.completed.Load(),
		Canceled:          c.canceled.Load(),
		Errors:            c.errors.Load(),
		Events:            c.events.Load(),
		Bytes:             c.bytes.Load(),
		UsageChunks:       c.usageChunks.Load(),
		InvalidEvents:     c.invalidEvents.Load(),
		InvalidUsage:      c.invalidUsage.Load(),
		OpenLatencyMillis: summarizeLatencies(c.openLatencies),
		ContentGapMillis:  c.contentGaps.summary(),
		ServerMetrics:     serverMetrics,
		ErrorSamples:      c.errorSamples,
	}
	if elapsed > 0 {
		result.EventsPerSecond = float64(result.Events) / elapsed.Seconds()
		result.BytesPerSecond = float64(result.Bytes) / elapsed.Seconds()
	}
	result.MemoryPerStream = estimateMemoryPerStream(serverMetrics, result.MaxActive)
	return result
}

func estimateMemoryPerStream(metrics *MetricSummary, maxActive uint64) *MemoryPerStream {
	if metrics == nil || metrics.Samples < 2 || maxActive == 0 {
		return nil
	}
	_, hasObjects := metrics.Delta[heapObjectsMetric]
	_, hasStacks := metrics.Delta[heapStacksMetric]
	_, hasResident := metrics.Delta[derivedGoResidentMetric]
	if !hasObjects || !hasStacks || !hasResident {
		return nil
	}
	streams := float64(maxActive)
	return &MemoryPerStream{
		HeapObjectBytes: (metrics.Peak[heapObjectsMetric] - metrics.Start[heapObjectsMetric]) / streams,
		StackBytes:      (metrics.Peak[heapStacksMetric] - metrics.Start[heapStacksMetric]) / streams,
		GoResidentBytes: (metrics.Peak[derivedGoResidentMetric] - metrics.Start[derivedGoResidentMetric]) / streams,
	}
}

func currentEnvironment() Environment {
	environment := Environment{
		GoVersion:    runtime.Version(),
		OS:           runtime.GOOS,
		Architecture: runtime.GOARCH,
	}
	if buildInfo, ok := debug.ReadBuildInfo(); ok {
		for _, setting := range buildInfo.Settings {
			switch setting.Key {
			case "vcs.revision":
				environment.GitCommit = setting.Value
			case "vcs.modified":
				environment.GitModified = setting.Value == "true"
			}
		}
	}
	return environment
}

// A latencyReservoir bounds memory to maxSamples durations using deterministic
// Algorithm R reservoir sampling while keeping count, min, and max exact.
type latencyReservoir struct {
	maxSamples int
	count      uint64
	min        time.Duration
	max        time.Duration
	samples    []time.Duration
	rng        *rand.Rand
}

func newLatencyReservoir(maxSamples int) latencyReservoir {
	return latencyReservoir{
		maxSamples: maxSamples,
		rng:        rand.New(rand.NewPCG(1, 2)),
	}
}

func (r *latencyReservoir) add(values []time.Duration) {
	for _, value := range values {
		r.count++
		if r.count == 1 {
			r.min = value
			r.max = value
		} else {
			if value < r.min {
				r.min = value
			}
			if value > r.max {
				r.max = value
			}
		}
		if len(r.samples) < r.maxSamples {
			r.samples = append(r.samples, value)
			continue
		}
		if index := r.rng.Uint64N(r.count); index < uint64(r.maxSamples) {
			r.samples[index] = value
		}
	}
}

func (r *latencyReservoir) summary() LatencySummary {
	if r.count == 0 {
		return LatencySummary{}
	}
	slices.Sort(r.samples)
	return LatencySummary{
		Count: r.count,
		Min:   milliseconds(r.min),
		P50:   milliseconds(percentile(r.samples, 0.50)),
		P95:   milliseconds(percentile(r.samples, 0.95)),
		P99:   milliseconds(percentile(r.samples, 0.99)),
		Max:   milliseconds(r.max),
	}
}

func summarizeLatencies(values []time.Duration) LatencySummary {
	if len(values) == 0 {
		return LatencySummary{}
	}
	slices.Sort(values)
	return LatencySummary{
		Count: uint64(len(values)),
		Min:   milliseconds(values[0]),
		P50:   milliseconds(percentile(values, 0.50)),
		P95:   milliseconds(percentile(values, 0.95)),
		P99:   milliseconds(percentile(values, 0.99)),
		Max:   milliseconds(values[len(values)-1]),
	}
}

func percentile(values []time.Duration, quantile float64) time.Duration {
	rank := int(math.Ceil(float64(len(values)) * quantile))
	return values[rank-1]
}

func milliseconds(value time.Duration) float64 {
	return float64(value) / float64(time.Millisecond)
}
