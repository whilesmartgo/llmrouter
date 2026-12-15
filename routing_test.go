package llmrouter_test

import (
	"context"
	"errors"
	"io"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/whilesmartgo/llmrouter"
)

func TestClassify(t *testing.T) {
	for _, tt := range []struct {
		status int
		err    error
		output bool
		want   llmrouter.Failure
	}{
		{0, syscall.ECONNREFUSED, false, llmrouter.NoWork},
		{429, nil, false, llmrouter.NoWork}, {500, nil, false, llmrouter.NoWork},
		{503, nil, true, llmrouter.Unknown}, {429, context.DeadlineExceeded, false, llmrouter.Unknown},
		{0, io.EOF, false, llmrouter.Unknown}, {502, io.ErrUnexpectedEOF, false, llmrouter.Unknown},
		{400, errors.New("prompt is too long"), false, llmrouter.ContextExceeded},
		{400, errors.New("context_length_exceeded"), true, llmrouter.Unknown},
		{403, nil, false, llmrouter.Refused}, {400, nil, false, llmrouter.Refused},
	} {
		f := llmrouter.Classify(tt.status, tt.err, tt.output)
		if f != tt.want || f.CanFallback() != (tt.want == llmrouter.NoWork || tt.want == llmrouter.ContextExceeded) {
			t.Fatalf("%+v got %v", tt, f)
		}
	}
}

func TestCooldown(t *testing.T) {
	c := llmrouter.NewCooldown(1, time.Minute)
	c.Fail("a")
	if !c.Available("a") {
		t.Fatal("first failure")
	}
	var wg sync.WaitGroup
	for i := 0; i < 32; i++ {
		wg.Add(1)
		go func() { defer wg.Done(); c.Fail("a"); c.Available("a") }()
	}
	wg.Wait()
	if c.Available("a") || !c.Available("b") {
		t.Fatal("wrong endpoint")
	}
	c = llmrouter.NewCooldown(0, time.Millisecond)
	c.Fail("a")
	time.Sleep(5 * time.Millisecond)
	if !c.Available("a") {
		t.Fatal("still cooling down")
	}
}

func TestOrder(t *testing.T) {
	input := []llmrouter.Endpoint{{ID: "a", Order: 1}, {ID: "b", Price: 2}, {ID: "c", Price: 1}, {ID: "d", Price: 1}}
	out := llmrouter.Order(input)
	if input[0].ID != "a" || out[0].ID+out[1].ID+out[2].ID+out[3].ID != "cdba" {
		t.Fatal(out)
	}
}

func TestCost(t *testing.T) {
	m, _ := llmrouter.Model("deepseek/deepseek-v4-pro")
	cost, err := llmrouter.Cost(m, llmrouter.Usage{Input: 2000, CacheRead: 1000, Output: 100, Reasoning: 50})
	if err != nil || cost != 880 {
		t.Fatal(cost, err)
	}
	cost, err = llmrouter.Cost(m, llmrouter.Usage{Input: 1, CacheRead: 1})
	if err != nil || cost != 1 {
		t.Fatal(cost, err)
	}
	if _, err := llmrouter.Cost(m, llmrouter.Usage{Input: 1, CacheRead: 2}); err == nil {
		t.Fatal("invalid usage")
	}
	m, _ = llmrouter.Model("openai/gpt-image-2")
	if _, err := llmrouter.Cost(m, llmrouter.Usage{}); err == nil {
		t.Fatal("missing rates")
	}
}
