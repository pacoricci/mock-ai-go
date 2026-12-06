package loadgen

import (
	"testing"
	"time"
)

func TestLatencySummaryPreservesObservedTailInSmallSamples(t *testing.T) {
	t.Parallel()

	summary := summarizeLatencies([]time.Duration{100 * time.Millisecond, 10 * time.Millisecond})
	if summary.P50 != 10 || summary.P95 != 100 || summary.P99 != 100 {
		t.Fatalf("summary = %+v", summary)
	}
}

func TestLatencyReservoirExactBelowCapacity(t *testing.T) {
	t.Parallel()

	values := []time.Duration{50 * time.Millisecond, 10 * time.Millisecond, 90 * time.Millisecond, 25 * time.Millisecond}
	reservoir := newLatencyReservoir(16)
	reservoir.add(values[:2])
	reservoir.add(values[2:])

	got := reservoir.summary()
	want := summarizeLatencies(values)
	if got != want {
		t.Fatalf("reservoir summary = %+v, want %+v", got, want)
	}
}

func TestLatencyReservoirBoundsMemoryAndPreservesExtrema(t *testing.T) {
	t.Parallel()

	const (
		capacity = 1_000
		total    = 50_000
	)
	reservoir := newLatencyReservoir(capacity)
	batch := make([]time.Duration, 0, 1_000)
	for i := 1; i <= total; i++ {
		batch = append(batch, time.Duration(i)*time.Microsecond)
		if len(batch) == cap(batch) {
			reservoir.add(batch)
			batch = batch[:0]
		}
	}

	if len(reservoir.samples) != capacity {
		t.Fatalf("retained samples = %d, want %d", len(reservoir.samples), capacity)
	}
	summary := reservoir.summary()
	if summary.Count != total {
		t.Fatalf("count = %d, want %d", summary.Count, total)
	}
	if summary.Min != 0.001 || summary.Max != 50 {
		t.Fatalf("extrema = [%v, %v], want [0.001, 50]", summary.Min, summary.Max)
	}
	if summary.P50 < 20 || summary.P50 > 30 || summary.P95 < 44 || summary.P95 > 49.5 || summary.P99 < 47 || summary.P99 > 50 {
		t.Fatalf("unexpected sampled percentiles: %+v", summary)
	}
}
