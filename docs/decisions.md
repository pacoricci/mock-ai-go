# Decisions (System One)

OpenRouter **Decisions** and **System One** endpoints evaluate a shared
application `state` against a map of typed `questions` (`noul`, `choice`,
`score`, `box`) and return deterministic synthetic answers with calibrated
probability distributions rather than free-form text.

Supported endpoints:

- `POST /api/alpha/decisions` (OpenRouter native alpha Decisions API)
- `POST /api/v1/systemone` (OpenRouter System One / TypeSafe SDK compatibility route)
- `POST /alpha/decisions` and `POST /v1/systemone` (short aliases)

All four routes accept the same request payload and produce identical answers
and usage for identical inputs.

```sh
curl http://localhost:8080/api/alpha/decisions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "mock-decision-model",
    "state": {"ticket": "Checkout page shows a blank screen after clicking Pay."},
    "questions": {
      "is_bug": {
        "type": "noul",
        "instructions": "Is the customer reporting a software defect?"
      },
      "team": {
        "type": "choice",
        "instructions": "Which team should own this ticket?",
        "criteria": {
          "payments": "Checkout and billing",
          "frontend": "UI and rendering"
        }
      },
      "urgency": {
        "type": "score",
        "instructions": "How urgent is this ticket?",
        "criteria": ["Low", "Medium", "High"]
      }
    }
  }'
```

## Request

| Field | Accepted values |
| --- | --- |
| `model` | Configured decision model ID (`DECISION_MODEL_ID` / `DECISION_MODEL_IDS`, default `mock-decision-model`); unknown IDs return 404. |
| `state` | Required JSON string, object, or array (including multimodal parts such as `image_url`, `input_audio`, `video_url`, `file`). Max nesting depth 64. |
| `questions` | Required object with 1–256 entries. Keys must be 1–64 ASCII letters, digits, underscores, or hyphens (`[A-Za-z0-9_-]`). |
| `assets` | Optional map (up to 64 entries) of named PNG/JPEG images (`format`: `png`/`jpg`/`jpeg`, `data_base64`: standard padded base64 without `data:` prefix or whitespace, optional `type`: `"image"`). Unknown asset fields return 400. Every declared asset must be referenced in `state`, `instructions`, or `criteria`. |
| `provider` | Optional JSON object or null; ignored. |
| `session_id` | Optional string (up to 256 characters) or null; ignored. |
| `trace` | Optional JSON object or null; ignored. |
| `user` | Optional string (up to 256 characters) or null; ignored. |

Unknown fields at top level, inside questions, inside `noul.criteria`, or inside
`assets` return 400. Decision responses are JSON and unpaced (no SSE streaming).

### Question primitives

- **`noul`**: optional `instructions` (string/object/array/null) and optional
  `criteria` (`{"true": ..., "false": ...}`). Returns `{"type":"noul","noul":<0..1>}`.
- **`choice`**: optional `instructions` and required `criteria` object with
  1–255 non-empty keys. Returns `choice` (highest-probability key),
  `probabilities` summing to `1.0`, and `confidence` in `[0, 1]`.
- **`score`**: optional `instructions` and required `criteria` array with
  1–255 non-null levels (string/object/array). Returns expected `score` in
  `[0, N-1]`, zero-indexed `probabilities` summing to `1.0`, `legend` echoing
  each level definition, and `confidence` in `[0, 1]`.
- **`box`**: required non-null `instructions` (string/object/array) and no
  `criteria`. Returns normalized `box` coordinates (`top`, `bottom`, `left`,
  `right` in `[0, 1]` with `top < bottom` and `left < right`) and `confidence`.

## Bounds and errors

| Per-request limit | Value |
| --- | --- |
| JSON body | 1 MiB (returns 413 when exceeded). |
| Questions | 1–256 entries, key length 1–64. |
| Choice options / Score levels | 1–255 entries. |
| Image assets | 64 entries. |
| JSON nesting depth | 64 levels (`state`, `instructions`, `criteria`). |

Errors use the OpenRouter JSON envelope:

```json
{"error":{"code":400,"message":"..."}}
```

Malformed JSON, unknown fields, and validation failures return 400; unknown
models and subpaths return 404; non-POST methods return 405 with `Allow: POST`;
oversized bodies return 413.

## Determinism and usage

Answers are derived via SHA-256 from model ID, canonical `state`, canonical
`assets`, question key, and canonical question definition. Answers are stable
across JSON key ordering, whitespace, sibling questions, concurrency, restarts,
and endpoint aliases.

`usage.input_tokens` estimates `ceil(canonical text bytes / 4) + 256 * asset count`
(minimum 1). `usage.output_tokens` and `usage.cost` are `0`.
See [SDK tests](sdk-compatibility.md) for OpenRouter Go SDK coverage.
