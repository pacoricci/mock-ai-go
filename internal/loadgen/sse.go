package loadgen

import (
	"bufio"
	"bytes"
	"errors"
	"io"
)

const maxSSEEventBytes = 1 << 20

type sseReader struct {
	scanner *bufio.Scanner
	first   bool
	name    string
	data    []byte
	err     error
}

func newSSEReader(reader io.Reader) *sseReader {
	scanner := bufio.NewScanner(reader)
	scanner.Buffer(make([]byte, 4096), maxSSEEventBytes)
	scanner.Split(newSSELineSplitter())
	return &sseReader{scanner: scanner, first: true}
}

func (r *sseReader) next() bool {
	r.name = ""
	r.data = r.data[:0]
	for r.scanner.Scan() {
		line := r.scanner.Bytes()
		if r.first {
			r.first = false
			line = bytes.TrimPrefix(line, []byte("\xef\xbb\xbf"))
		}
		if len(line) == 0 {
			if len(r.data) > 0 {
				r.data = r.data[:len(r.data)-1]
				return true
			}
			r.name = ""
			continue
		}
		field, value, _ := bytes.Cut(line, []byte(":"))
		value = bytes.TrimPrefix(value, []byte(" "))
		switch string(field) {
		case "event":
			r.name = string(value)
		case "data":
			if len(r.data)+len(value)+1 > maxSSEEventBytes {
				r.err = errors.New("SSE event exceeds size limit")
				return false
			}
			r.data = append(r.data, value...)
			r.data = append(r.data, '\n')
		}
	}
	r.err = r.scanner.Err()
	return false
}

func newSSELineSplitter() bufio.SplitFunc {
	skipLF := false
	return func(data []byte, _ bool) (int, []byte, error) {
		if len(data) == 0 {
			return 0, nil, nil
		}
		start := 0
		if skipLF {
			skipLF = false
			if data[0] == '\n' {
				start = 1
			}
		}
		if index := bytes.IndexAny(data[start:], "\r\n"); index >= 0 {
			end := start + index
			skipLF = data[end] == '\r'
			return end + 1, data[start:end], nil
		}
		return start, nil, nil
	}
}
