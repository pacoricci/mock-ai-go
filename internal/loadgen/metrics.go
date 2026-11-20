package loadgen

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"net/http"
	"time"
)

const metricSampleInterval = time.Second

const (
	heapObjectsMetric       = "/memory/classes/heap/objects:bytes"
	heapStacksMetric        = "/memory/classes/heap/stacks:bytes"
	totalMemoryMetric       = "/memory/classes/total:bytes"
	releasedMemoryMetric    = "/memory/classes/heap/released:bytes"
	derivedGoResidentMetric = "/derived/go-memory-resident-estimate:bytes"
)

// The collector is used serially, with the caller waiting for run to exit before the final scrape.
type metricCollector struct {
	client  *http.Client
	metrics MetricSummary
}

func newMetricCollector(url string) *metricCollector {
	return &metricCollector{
		client:  &http.Client{Timeout: 2 * time.Second},
		metrics: MetricSummary{URL: url},
	}
}

func (c *metricCollector) initialSample(ctx context.Context) error {
	if c.metrics.URL == "" {
		return nil
	}
	if err := c.sample(ctx); err != nil {
		return fmt.Errorf("scrape initial server metrics: %w", err)
	}
	return nil
}

func (c *metricCollector) run(ctx context.Context, done chan<- struct{}) {
	defer close(done)
	if c.metrics.URL == "" {
		return
	}
	ticker := time.NewTicker(metricSampleInterval)
	defer ticker.Stop()
	for {
		select {
		case <-ticker.C:
			if err := c.sample(ctx); err != nil && !errors.Is(err, ctx.Err()) {
				c.metrics.ScrapeErrors++
			}
		case <-ctx.Done():
			return
		}
	}
}

func (c *metricCollector) finalSample() {
	if c.metrics.URL == "" {
		return
	}
	if err := c.sample(context.Background()); err != nil {
		c.metrics.ScrapeErrors++
	}
}

func (c *metricCollector) sample(ctx context.Context) error {
	values, err := c.scrape(ctx)
	if err != nil {
		return err
	}
	if c.metrics.Samples == 0 {
		c.metrics.Start = values
		c.metrics.Peak = maps.Clone(values)
	} else {
		for name, value := range values {
			if peak, ok := c.metrics.Peak[name]; !ok || value > peak {
				c.metrics.Peak[name] = value
			}
		}
	}
	c.metrics.End = values
	c.metrics.Samples++
	return nil
}

func (c *metricCollector) scrape(ctx context.Context) (map[string]float64, error) {
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, c.metrics.URL, nil)
	if err != nil {
		return nil, err
	}
	response, err := c.client.Do(request)
	if err != nil {
		return nil, err
	}
	defer func() { _ = response.Body.Close() }()
	if response.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("status %s", response.Status)
	}
	var snapshot struct {
		Values map[string]float64 `json:"values"`
	}
	if err := json.NewDecoder(response.Body).Decode(&snapshot); err != nil {
		return nil, err
	}
	if len(snapshot.Values) == 0 {
		return nil, fmt.Errorf("empty metric snapshot")
	}
	total, hasTotal := snapshot.Values[totalMemoryMetric]
	released, hasReleased := snapshot.Values[releasedMemoryMetric]
	if hasTotal && hasReleased {
		snapshot.Values[derivedGoResidentMetric] = total - released
	}
	return snapshot.Values, nil
}

func (c *metricCollector) summary() *MetricSummary {
	if c.metrics.URL == "" {
		return nil
	}
	summary := c.metrics
	if summary.Samples == 1 {
		summary.End = maps.Clone(summary.End)
	}
	summary.Delta = make(map[string]float64, len(summary.End))
	for name, value := range summary.End {
		if baseline, ok := summary.Start[name]; ok {
			summary.Delta[name] = value - baseline
		}
	}
	return &summary
}
