package main

import (
	"bufio"
	"context"
	"os"
	"os/exec"
	"runtime"
	"strings"
	"syscall"
	"testing"
	"time"
)

func TestRunHandlesSIGTERM(t *testing.T) {
	// Exercise the real signal registration without signaling the test runner.
	if os.Getenv("MOCK_AI_GO_TEST_SERVER") == "1" {
		if err := run(); err != nil {
			t.Fatal(err)
		}
		return
	}
	if runtime.GOOS == "windows" || runtime.GOOS == "plan9" {
		t.Skip("requires POSIX signals")
	}
	executable, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, executable, "-test.run=^TestRunHandlesSIGTERM$")
	cmd.Env = []string{"MOCK_AI_GO_TEST_SERVER=1", "HTTP_ADDR=127.0.0.1:0"}
	cmd.Stderr = os.Stderr
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	line, readErr := bufio.NewReader(stdout).ReadString('\n')
	if readErr != nil || !strings.HasPrefix(line, "mock-ai-go listening on ") {
		_ = cmd.Wait()
		t.Fatalf("startup message = %q, error = %v", line, readErr)
	}
	if err := cmd.Process.Signal(syscall.SIGTERM); err != nil {
		_ = cmd.Wait()
		t.Fatal(err)
	}
	if err := cmd.Wait(); err != nil {
		t.Fatalf("server did not shut down cleanly on SIGTERM: %v", err)
	}
}
