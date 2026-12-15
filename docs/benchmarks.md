# Benchmarks

## HTTP/SSE load

`ssebench` tests Chat Completions and Responses, validates SSE, and records JSON
results. Build with `make build build-bench`, then start the server:

```sh
PPROF_ADDR=127.0.0.1:6060 SSE_DELAY=100ms SSE_TOKENS_PER_CHUNK=1 \
  MAX_COMPLETION_TOKENS=4096 ./bin/mock-ai-go
```

In another terminal:

```sh
mkdir -p bench/results
./bin/ssebench -scenario bench/scenarios/smoke.json -output bench/results/smoke.json
```

[Scenarios](../bench/scenarios) cover both protocols, concurrency, pacing, and
cancellation. Apply the settings in `server_env` when you start the server. The
active and disconnect scenarios use the same 4,096-word workload. This keeps
paced streams open for the test window and gives the unpaced run a comparable
output size. Separate processes keep generator activity out of server metrics.
Use `ssebench -h` for flags. An empty `metrics_url` disables diagnostics.

## Output

The stderr summary shows stream counts, errors, throughput, and nearest-rank
percentiles for opening latencies and content gaps (`n/a` without samples).
Content gaps retain exact samples up to 100,000 observations and use uniform
reservoir sampling beyond that limit while keeping count, minimum, and maximum
exact. JSON includes scenario, environment, error samples, and optional metrics.
Omit `-output` or use `-` to write JSON to stdout.

The CLI exits with 0 when the workload finishes without stream or protocol
errors, 1 for execution or output failures, invalid results, or interruptions,
and 2 for CLI usage errors. An interrupted workload can still produce a partial
result. Planned cancellations from the scenario's time limits do not fail a run.
Chat streams that request usage must deliver exactly one valid usage chunk
before `[DONE]` if they run to completion.

## Timing and metrics

Default pacing is 1 s initially, then 34 ms ± 10 ms between chunks.
Unspecified settings retain defaults, even with a scenario's partial
`server_env`. Disable all three delays explicitly for unpaced tests; see
[configuration](configuration.md#streaming). JSON responses have no added latency.

At two words per chunk, expected duration is approximately
`1000 ms + (ceil(output_words / 2) - 1) × 34 ms`, before jitter and backpressure:
about 1.5 s for 32 words or 4.4 s for 200. The default 128–1024-word text range
takes approximately 3.1–18.4 s (mean 10.8 s). Request limits cap this range;
disable text-length sampling when a benchmark needs exact output sizes.
Words are not tokenizer tokens.
This profile does not model prompt processing, reasoning, queuing, or bursts.

Elapsed time starts after the initial diagnostics sample and ends when workers
return, before final metrics collection. Throughput includes ramp-up and streaming.
Diagnostics sample Go runtime metrics before, during, and after load. Deltas
compare the baseline with the latest successful scrape and include metrics
present in both. The memory per stream estimate divides the baseline-to-peak
increase by the maximum observed stream count. It requires the memory metrics
in both the baseline and latest successful scrape and at least two successful
scrapes.

## Reference capacity measurement

One local campaign on October 8, 2026 measured streaming capacity with the
previous default timing profile of 800 ms initial delay, four words per chunk, and 100 ms
± 20 ms gaps. Server and `ssebench` ran as separate processes on one Apple M4
(10 cores, 16 GiB, macOS 26.4, Go 1.27.1, low-power mode on) over loopback
HTTP/1.1, with a fresh server per run. The build was 6822cf0 plus uncommitted
changes, so treat these numbers as indicative rather than reproducible.

| Run | Result | Server RSS |
| --- | --- | --- |
| 8,000 long Chat streams, 5 s ramp then 60 s | No errors; open p95 800 ms, gap p99 120 ms | 301 MiB |
| 12,000 long Chat streams, 5 s ramp then 60 s | No errors; open p95 801 ms, gap p99 120 ms | 448 MiB |
| 16,000 complete 200-word Chat streams | All completed in 7.9 s | 584 MiB |
| 16,000 complete 200-word Responses streams, `store: false` | All completed in 7.9 s | 1,018 MiB |
| 16,000 long Chat streams, 55 s | Server exited after about 27 s: `failed to create new OS thread` | n/a |

12,000 streams was the highest sustained level that passed, not an absolute
limit. At 20,000 streams both the client (ephemeral ports) and the server (OS
threads) failed, so that run does not isolate the service. Runs lasted at most
one minute and did not measure a sustained request rate, TLS, or proxies.

## Microbenchmarks

`make bench` measures in-process generation/encoding and allocations. To repeat:

```sh
go test ./internal/chat ./internal/openai -run '^$' -bench . -benchmem -count 5
```

Record revision, toolchain, configuration, and machine when comparing results.
