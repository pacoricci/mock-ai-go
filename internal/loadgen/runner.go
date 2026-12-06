package loadgen

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/bits"
	"mime"
	"net"
	"net/http"
	"strings"
	"sync"
	"time"
)

// Run executes a scenario and waits for all streams to finish or be canceled.
func Run(ctx context.Context, scenario Scenario) (Result, error) {
	if err := scenario.Validate(); err != nil {
		return Result{}, err
	}

	body, err := marshalRequest(scenario)
	if err != nil {
		return Result{}, fmt.Errorf("encode request: %w", err)
	}

	transport := &http.Transport{
		Proxy:                 http.ProxyFromEnvironment,
		DialContext:           (&net.Dialer{Timeout: 10 * time.Second, KeepAlive: 30 * time.Second}).DialContext,
		ForceAttemptHTTP2:     true,
		MaxIdleConns:          scenario.Connections,
		MaxIdleConnsPerHost:   scenario.Connections,
		MaxConnsPerHost:       scenario.Connections,
		IdleConnTimeout:       30 * time.Second,
		ResponseHeaderTimeout: 30 * time.Second,
		DisableCompression:    true,
	}
	client := &http.Client{Transport: transport}
	defer transport.CloseIdleConnections()
	metricCollector := newMetricCollector(scenario.MetricsURL)
	if err := metricCollector.initialSample(ctx); err != nil {
		return Result{}, err
	}

	started := time.Now()
	startedAt := started.UTC()
	deadline := started.Add(time.Duration(scenario.RampUp) + time.Duration(scenario.Duration))
	runContext, cancel := context.WithDeadline(ctx, deadline)
	metricsDone := make(chan struct{})
	go metricCollector.run(runContext, metricsDone)

	var counts counters
	counts.openLatencies = make([]time.Duration, 0, scenario.Connections)
	var workers sync.WaitGroup

	for index := 0; index < scenario.Connections; index++ {
		if err := waitForRamp(runContext, started, time.Duration(scenario.RampUp), index, scenario.Connections); err != nil {
			break
		}
		counts.attempted.Add(1)
		workers.Add(1)
		go func() {
			defer workers.Done()
			runConnection(runContext, client, scenario, body, &counts)
		}()
	}

	workers.Wait()
	finished := time.Now()
	cancel()
	<-metricsDone
	metricCollector.finalSample()
	finishedAt := finished.UTC()
	return counts.result(scenario, startedAt, finishedAt, finished.Sub(started), metricCollector.summary()), nil
}

func marshalRequest(scenario Scenario) ([]byte, error) {
	if scenario.effectiveProtocol() == ProtocolResponses {
		request := map[string]any{
			"model":             scenario.Request.Model,
			"input":             scenario.Request.Prompt,
			"max_output_tokens": scenario.Request.MaxCompletionTokens,
			"stream":            true,
		}
		if scenario.Request.Store != nil {
			request["store"] = *scenario.Request.Store
		}
		return json.Marshal(request)
	}
	return json.Marshal(map[string]any{
		"model":                 scenario.Request.Model,
		"messages":              []map[string]string{{"role": "user", "content": scenario.Request.Prompt}},
		"max_completion_tokens": scenario.Request.MaxCompletionTokens,
		"seed":                  scenario.Request.Seed,
		"stream":                true,
		"stream_options":        map[string]bool{"include_usage": scenario.Request.IncludeUsage},
	})
}

func waitForRamp(ctx context.Context, startedAt time.Time, ramp time.Duration, index, connections int) error {
	if ramp == 0 || connections <= 1 {
		return ctx.Err()
	}
	high, low := bits.Mul64(uint64(index), uint64(ramp))
	offset, _ := bits.Div64(high, low, uint64(connections-1))
	target := startedAt.Add(time.Duration(offset))
	delay := time.Until(target)
	if delay <= 0 {
		return ctx.Err()
	}
	timer := time.NewTimer(delay)
	defer timer.Stop()
	select {
	case <-timer.C:
		return ctx.Err()
	case <-ctx.Done():
		return ctx.Err()
	}
}

func runConnection(ctx context.Context, client *http.Client, scenario Scenario, body []byte, counts *counters) {
	contentTiming := contentTiming{counts: counts}
	defer contentTiming.flush()

	connectionContext := ctx
	cancel := func() {}
	if lifetime := time.Duration(scenario.ConnectionLifetime); lifetime > 0 {
		connectionContext, cancel = context.WithTimeout(ctx, lifetime)
	}
	defer cancel()

	request, err := http.NewRequestWithContext(connectionContext, http.MethodPost, scenario.URL, bytes.NewReader(body))
	if err != nil {
		counts.addError(fmt.Errorf("create request: %w", err))
		return
	}
	request.Header.Set("Content-Type", "application/json")
	request.Header.Set("Accept", "text/event-stream")

	openedAt := time.Now()
	response, err := client.Do(request)
	if err != nil {
		if connectionContext.Err() != nil {
			counts.canceled.Add(1)
			return
		}
		counts.addError(fmt.Errorf("open stream: %w", err))
		return
	}
	defer func() { _ = response.Body.Close() }()

	if response.StatusCode != http.StatusOK {
		message, _ := io.ReadAll(io.LimitReader(response.Body, 4096))
		counts.addError(fmt.Errorf("open stream: status %s: %s", response.Status, strings.TrimSpace(string(message))))
		return
	}
	contentType := response.Header.Get("Content-Type")
	mediaType, _, err := mime.ParseMediaType(contentType)
	if err != nil || mediaType != "text/event-stream" {
		counts.addError(fmt.Errorf("open stream: unexpected Content-Type %q", contentType))
		return
	}

	counts.connectionOpened(time.Since(openedAt))
	defer counts.connectionClosed()

	reader := &countingReader{reader: response.Body}
	events := newSSEReader(reader)
	validation := eventValidation{protocol: scenario.effectiveProtocol(), includeUsage: scenario.Request.IncludeUsage}
	var eventCount uint64
	defer func() {
		counts.bytes.Add(reader.bytesRead)
		counts.events.Add(eventCount)
		counts.usageChunks.Add(validation.usageChunks)
		counts.invalidEvents.Add(validation.invalidEvents)
		counts.invalidUsage.Add(validation.invalidUsage)
	}()
	done := false
	for events.next() {
		eventCount++
		if bytes.Equal(bytes.TrimSpace(events.data), []byte("[DONE]")) {
			done = true
			break
		}
		if validation.validate(events.name, events.data) {
			contentTiming.observe(time.Now())
		}
		if delay := time.Duration(scenario.ReadDelay); delay > 0 {
			if err := wait(connectionContext, delay); err != nil {
				break
			}
		}
	}

	if done && validation.complete() {
		counts.completed.Add(1)
	}
	if validation.failure != nil {
		counts.addError(validation.failure)
		return
	}
	if done {
		return
	}
	if connectionContext.Err() != nil {
		counts.canceled.Add(1)
		return
	}
	if events.err != nil {
		counts.addError(fmt.Errorf("read stream: %w", events.err))
		return
	}
	counts.addError(errors.New("read stream: closed before [DONE]"))
}

type usageEvent struct {
	Choices []struct {
		Delta struct {
			Content *string `json:"content"`
		} `json:"delta"`
	} `json:"choices"`
	Usage *struct {
		PromptTokens     *int64 `json:"prompt_tokens"`
		CompletionTokens *int64 `json:"completion_tokens"`
		TotalTokens      *int64 `json:"total_tokens"`
	} `json:"usage"`
}

func (v *eventValidation) validateChatEvent(payload []byte) bool {
	var event usageEvent
	if err := json.Unmarshal(payload, &event); err != nil || event.Choices == nil {
		v.invalidEvents++
		return false
	}
	if event.Usage != nil {
		v.usageChunks++
		if v.usageSeen || !validTokenCounts(event.Usage.PromptTokens, event.Usage.CompletionTokens, event.Usage.TotalTokens) {
			v.invalidUsage++
		}
		v.usageSeen = true
	}
	for _, choice := range event.Choices {
		if choice.Delta.Content != nil && *choice.Delta.Content != "" {
			return true
		}
	}
	return false
}

func validTokenCounts(input, output, total *int64) bool {
	return input != nil && output != nil && total != nil &&
		*input >= 0 && *output >= 0 && *total >= 0 && *total-*input == *output
}

type eventValidation struct {
	protocol      Protocol
	includeUsage  bool
	usageSeen     bool
	nextSequence  int
	terminalSeen  bool
	completed     bool
	failure       error
	usageChunks   uint64
	invalidEvents uint64
	invalidUsage  uint64
}

type responseEvent struct {
	Type           string                `json:"type"`
	SequenceNumber *int                  `json:"sequence_number"`
	Delta          *string               `json:"delta"`
	Code           string                `json:"code"`
	Message        string                `json:"message"`
	Error          *responseErrorDetails `json:"error"`
	Response       *struct {
		Error             *responseErrorDetails `json:"error"`
		IncompleteDetails *struct {
			Reason string `json:"reason"`
		} `json:"incomplete_details"`
		Usage *struct {
			InputTokens  *int64 `json:"input_tokens"`
			OutputTokens *int64 `json:"output_tokens"`
			TotalTokens  *int64 `json:"total_tokens"`
		} `json:"usage"`
	} `json:"response"`
}

type responseErrorDetails struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

func (v *eventValidation) complete() bool {
	if v.protocol == ProtocolChatCompletions {
		if v.includeUsage && !v.usageSeen {
			v.invalidUsage++
		}
		return true
	}
	if !v.terminalSeen {
		v.invalidEvents++
	}
	return v.completed && v.failure == nil
}

func (v *eventValidation) validate(eventName string, payload []byte) bool {
	if v.protocol == ProtocolChatCompletions {
		return v.validateChatEvent(payload)
	}
	var event responseEvent
	if err := json.Unmarshal(payload, &event); err != nil || v.terminalSeen || !validResponseEventType(event.Type) ||
		eventName != event.Type || event.SequenceNumber == nil || *event.SequenceNumber != v.nextSequence {
		v.invalidEvents++
		return false
	}
	v.nextSequence++

	switch event.Type {
	case "response.completed":
		v.terminalSeen = true
		v.completed = true
		if event.Response == nil || event.Response.Usage == nil {
			v.invalidUsage++
			return false
		}
		usage := event.Response.Usage
		v.usageChunks++
		if !validTokenCounts(usage.InputTokens, usage.OutputTokens, usage.TotalTokens) {
			v.invalidUsage++
		}
	case "response.failed", "response.incomplete":
		v.terminalSeen = true
		code, message := "", ""
		if event.Response != nil {
			if event.Response.Error != nil {
				code, message = event.Response.Error.Code, event.Response.Error.Message
			}
			if event.Response.IncompleteDetails != nil {
				message = event.Response.IncompleteDetails.Reason
			}
		}
		v.recordFailure(event.Type, code, message)
	case "error":
		if event.Error != nil {
			v.recordFailure(event.Type, event.Error.Code, event.Error.Message)
		} else {
			v.recordFailure(event.Type, event.Code, event.Message)
		}
	case "response.output_text.delta":
		if event.Delta == nil {
			v.invalidEvents++
			return false
		}
		return *event.Delta != ""
	}
	return false
}

func (v *eventValidation) recordFailure(eventType, code, message string) {
	if v.failure != nil {
		return
	}
	if details := strings.TrimSpace(code + " " + message); details != "" {
		v.failure = fmt.Errorf("response stream: %s: %s", eventType, details)
		return
	}
	v.failure = fmt.Errorf("response stream: %s", eventType)
}

func validResponseEventType(eventType string) bool {
	switch eventType {
	case "response.created", "response.in_progress", "response.output_item.added",
		"response.content_part.added", "response.output_text.delta", "response.output_text.done",
		"response.content_part.done", "response.output_item.done", "response.completed",
		"response.failed", "response.incomplete", "error":
		return true
	default:
		return false
	}
}

const contentGapFlushBatch = 1024

type contentTiming struct {
	last   time.Time
	gaps   []time.Duration
	counts *counters
}

func (t *contentTiming) observe(now time.Time) {
	if !t.last.IsZero() {
		t.gaps = append(t.gaps, now.Sub(t.last))
		if len(t.gaps) >= contentGapFlushBatch {
			t.flush()
		}
	}
	t.last = now
}

func (t *contentTiming) flush() {
	if len(t.gaps) == 0 {
		return
	}
	t.counts.addContentGaps(t.gaps)
	t.gaps = t.gaps[:0]
}

func wait(ctx context.Context, duration time.Duration) error {
	timer := time.NewTimer(duration)
	defer timer.Stop()
	select {
	case <-timer.C:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

type countingReader struct {
	reader    io.Reader
	bytesRead uint64
}

func (r *countingReader) Read(buffer []byte) (int, error) {
	read, err := r.reader.Read(buffer)
	r.bytesRead += uint64(read)
	return read, err
}
