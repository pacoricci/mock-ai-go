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
