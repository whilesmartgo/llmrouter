package llmrouter

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"math/big"
	"net"
	"slices"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

type Failure int

const (
	Unknown Failure = iota
	NoWork
	ContextExceeded
	Refused
)

func (f Failure) CanFallback() bool { return f == NoWork || f == ContextExceeded }

func contextMessage(s string) bool {
	s = strings.ToLower(s)
	return strings.Contains(s, "context_length_exceeded") || strings.Contains(s, "prompt is too long") || strings.Contains(s, "maximum context length") || strings.Contains(s, "input token count") && strings.Contains(s, "exceeds the maximum")
}

func Classify(status int, err error, gotOutput bool) Failure {
	if gotOutput || errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return Unknown
	}
	var transport net.Error
	if errors.As(err, &transport) && transport.Timeout() {
		return Unknown
	}
	if errors.Is(err, syscall.ECONNREFUSED) {
		return NoWork
	}
	var e responseError
	provider := errors.As(err, &e)
	if provider {
		status = e.status
	}
	if status == 400 || status == 422 || status == 413 {
		if e.contextExceeded || err != nil && contextMessage(err.Error()) {
			return ContextExceeded
		}
	}
	if err != nil && !provider && (status < 400 || status >= 500 || status == 429) {
		return Unknown
	}
	if status == 429 || status >= 500 && status < 600 {
		return NoWork
	}
	if status >= 400 && status < 500 {
		return Refused
	}
	return Unknown
}

type Cooldown struct {
	mu       sync.Mutex
	allowed  int
	duration time.Duration
	entries  map[string]history
}

type history struct {
	failures []time.Time
	until    time.Time
}

func NewCooldown(allowedFailures int, duration time.Duration) *Cooldown {
	return &Cooldown{allowed: max(0, allowedFailures), duration: duration, entries: map[string]history{}}
}

func (c *Cooldown) Fail(id string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	now := time.Now()
	h := c.entries[id]
	if now.Before(h.until) {
		return
	}
	cutoff := now.Add(-time.Minute)
	for len(h.failures) > 0 && !h.failures[0].After(cutoff) {
		h.failures = h.failures[1:]
	}
	h.failures = append(h.failures, now)
	if len(h.failures) > c.allowed {
		h = history{until: now.Add(c.duration)}
	}
	c.entries[id] = h
}

func (c *Cooldown) Available(id string) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return !time.Now().Before(c.entries[id].until)
}

type Endpoint struct {
	ID    string
	Order int
	Price float64
}

func Order(endpoints []Endpoint) []Endpoint {
	out := slices.Clone(endpoints)
	slices.SortStableFunc(out, func(a, b Endpoint) int {
		if n := cmp.Compare(a.Order, b.Order); n != 0 {
			return n
		}
		return cmp.Compare(a.Price, b.Price)
	})
	return out
}

func rate(price *float64, fallback float64) float64 {
	if price == nil {
		return fallback
	}
	return *price
}

func Cost(m ModelInfo, u Usage) (int64, error) {
	p := m.Cost
	if p == nil {
		return 0, fmt.Errorf("%s: missing prices", m.ID)
	}
	if u.Input < 0 || u.Output < 0 || u.Reasoning < 0 || u.CacheRead < 0 || u.CacheWrite < 0 || u.CacheRead > u.Input || u.CacheWrite > u.Input-u.CacheRead || u.Reasoning > u.Output {
		return 0, errors.New("invalid token counts")
	}
	total := new(big.Rat)
	for _, item := range []struct {
		tokens int64
		price  float64
	}{
		{u.Input - u.CacheRead - u.CacheWrite, p.Input},
		{u.Output - u.Reasoning, p.Output},
		{u.CacheRead, rate(p.CacheRead, p.Input)},
		{u.CacheWrite, rate(p.CacheWrite, p.Input)},
		{u.Reasoning, rate(p.Reasoning, p.Output)},
	} {
		if item.tokens == 0 {
			continue
		}
		price, ok := new(big.Rat).SetString(strconv.FormatFloat(item.price, 'f', -1, 64))
		if !ok || price.Sign() < 0 {
			return 0, errors.New("invalid price")
		}
		total.Add(total, price.Mul(price, big.NewRat(item.tokens, 1)))
	}
	micros, rem := new(big.Int).QuoRem(total.Num(), total.Denom(), new(big.Int))
	if rem.Sign() != 0 {
		micros.Add(micros, big.NewInt(1))
	}
	if !micros.IsInt64() {
		return 0, errors.New("cost overflow")
	}
	return micros.Int64(), nil
}
