package openai

import (
	"encoding/json"
	"errors"
	"io"
	"net/http"
)

const maxRequestBytes = 1 << 20

func decodeJSONRequest[T any](w http.ResponseWriter, r *http.Request) (T, bool) {
	body := http.MaxBytesReader(w, r.Body, maxRequestBytes)
	decoder := json.NewDecoder(body)

	var request T
	err := decoder.Decode(&request)
	message := "Invalid JSON request body"
	if err == nil {
		err = decoder.Decode(&struct{}{})
		if errors.Is(err, io.EOF) {
			return request, true
		}
		message = "Request body must contain a single JSON object"
	}
	var maxBytesError *http.MaxBytesError
	if errors.As(err, &maxBytesError) {
		message = "Request body is too large"
	}
	writeError(w, http.StatusBadRequest, message, "invalid_request_error", nil, nil)
	return request, false
}
