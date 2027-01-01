// Copyright 2026-2027 肖其顿 (XIAO QI DUN)
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package jxrgo

import (
	"context"
	"errors"
	"runtime"
	"sync"
	"sync/atomic"
	"time"
)

// jxrWorkerIdleTimeout 控制惰性持久化工作池中空闲工作Goroutine的自动回收时长
const jxrWorkerIdleTimeout = 15 * time.Millisecond

// jxrGlobalWorkerPool与jxrBatchPool提供全包共享的惰性持久化工作池及批次对象池
var (
	jxrGlobalWorkerPool jxrWorkerPool
	jxrBatchPool        = sync.Pool{
		New: func() any {
			return &jxrWorkerBatch{}
		},
	}
)

// jxrWorkerPool 管理可按需扩容并在空闲后自动退出的持久化工作Goroutine池
type jxrWorkerPool struct {
	mu   sync.Mutex
	idle []*jxrPoolWorker
}

// jxrPoolWorker 表示单个可复用的持久化工作Goroutine及其单槽任务通道
type jxrPoolWorker struct {
	ch      chan jxrWorkerTask
	idleIdx int
}

// jxrWorkerTask 描述派发给单个持久化工作Goroutine的批次与独占槽位号
type jxrWorkerTask struct {
	batch *jxrWorkerBatch
	slot  int
}

// jxrRunCtx 为单批次并发执行提供零分配快速错误检测及按需惰性构建的取消上下文
type jxrRunCtx struct {
	parent        context.Context
	parentErr     error
	state         atomic.Int32
	mu            sync.Mutex
	done          chan struct{}
	stopParent    func() bool
	afterFuncUsed bool
}

// jxrWorkerBatch 承载单次有界并发批次的任务计数器、错误仲裁与同步状态
type jxrWorkerBatch struct {
	runCtx    jxrRunCtx
	tasks     int
	fn        func(context.Context, int, int) error
	next      atomic.Int64
	errMu     sync.Mutex
	firstErr  error
	panicVal  any
	firstTask int
	panicTask int
	errRank   int
	hasPanic  bool
	wg        sync.WaitGroup
}

// normalizeJXRWorkers 将公开选项中的并发数规范化为正整数上限
// 入参: requested 调用方请求的并发上限，零或负值取当前CPU核数
// 返回: int 至少为一的有效并发上限
func normalizeJXRWorkers(requested int) int {
	if requested == 1 {
		return 1
	}
	if requested <= 0 {
		requested = runtime.GOMAXPROCS(0)
	}
	if requested < 1 {
		return 1
	}
	return requested
}

// resolveJXRWorkers 根据请求上限与任务数量确定实际并发度，单任务或单核请求直接返回一
// 入参: requested 请求并发数，非正数取当前CPU核数, tasks 待执行任务数
// 返回: int 最终并发工作数
func resolveJXRWorkers(requested, tasks int) int {
	if tasks <= 1 {
		return 1
	}
	return min(tasks, normalizeJXRWorkers(requested))
}

// budgetJXRWorkers 根据可用内存预算与单个工作区开销收缩并发度，最小保底为一
// 入参: workers 目标并发数, available 可用字节预算, perWorker 单个并发工作区字节开销
// 返回: int 预算安全范围内的并发数
func budgetJXRWorkers(workers int, available, perWorker uint64) int {
	if workers <= 1 || perWorker == 0 {
		return workers
	}
	allowed := available / perWorker
	if allowed <= 1 {
		return 1
	}
	if allowed < uint64(workers) {
		return int(allowed)
	}
	return workers
}

// jxrMacroChunkPlan 计算宏块数组并行的有效并发数、每片宏块数与分片总数
// 入参: total 宏块总数, minChunk 每片最小宏块数, requested 请求并发上限
// 返回: int 并发数, int 每片大小, int 分片数
func jxrMacroChunkPlan(total, minChunk, requested int) (int, int, int) {
	if requested <= 1 || minChunk <= 0 || total < minChunk*2 {
		return 1, total, 1
	}
	maxChunks := total / minChunk
	workers := resolveJXRWorkers(requested, maxChunks)
	if workers <= 1 {
		return 1, total, 1
	}
	chunks := min(maxChunks, workers*4)
	chunkSize := (total + chunks - 1) / chunks
	tasks := (total + chunkSize - 1) / chunkSize
	return min(workers, tasks), chunkSize, tasks
}

// runJXRWorkers 使用有界并发池执行独立任务，单核或单任务时在当前Goroutine零分配顺序执行
// 入参: ctx 已规范化Context, workers 最大并发数, tasks 任务总数, fn 单任务回调
// 返回: error 首个真实错误或Context取消错误
func runJXRWorkers(ctx context.Context, workers, tasks int, fn func(context.Context, int) error) error {
	if workers <= 1 || tasks <= 1 {
		for task := range tasks {
			if err := ctx.Err(); err != nil {
				return err
			}
			if err := fn(ctx, task); err != nil {
				return err
			}
		}
		return ctx.Err()
	}
	return runJXRWorkerSlots(ctx, workers, tasks, func(runCtx context.Context, _ int, task int) error {
		return fn(runCtx, task)
	})
}

// runJXRWorkerSlots 使用惰性持久化工作池为各工作Goroutine分配独占槽位执行任务，子Goroutine发生panic时取消其余任务并在等待退出后重抛
// 入参: ctx 已规范化Context, workers 最大并发数, tasks 任务总数, fn 接收Context、槽位号与任务号的回调
// 返回: error 首个真实错误或Context取消错误
func runJXRWorkerSlots(ctx context.Context, workers, tasks int, fn func(context.Context, int, int) error) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if tasks <= 0 {
		return nil
	}
	if workers <= 1 || tasks <= 1 {
		for task := range tasks {
			if err := ctx.Err(); err != nil {
				return err
			}
			if err := fn(ctx, 0, task); err != nil {
				return err
			}
		}
		return ctx.Err()
	}
	if workers > tasks {
		workers = tasks
	}
	batch := jxrBatchPool.Get().(*jxrWorkerBatch)
	batch.runCtx.init(ctx)
	batch.tasks = tasks
	batch.fn = fn
	batch.next.Store(0)
	batch.firstErr = nil
	batch.panicVal = nil
	batch.firstTask = tasks
	batch.panicTask = tasks
	batch.errRank = 0
	batch.hasPanic = false
	batch.wg.Add(workers - 1)
	jxrGlobalWorkerPool.dispatch(batch, workers)
	batch.runSlot(0)
	batch.wg.Wait()
	reusable := batch.runCtx.finish()
	hasPanic := batch.hasPanic
	panicVal := batch.panicVal
	firstErr := batch.firstErr
	if reusable {
		batch.fn = nil
		batch.firstErr = nil
		batch.panicVal = nil
		batch.runCtx.parent = nil
		batch.runCtx.parentErr = nil
		batch.runCtx.done = nil
		jxrBatchPool.Put(batch)
	}
	if hasPanic {
		panic(panicVal)
	}
	if firstErr != nil {
		return firstErr
	}
	return ctx.Err()
}

// Deadline 返回父上下文的截止时间
// 返回: time.Time 截止时刻, bool 是否设置了截止时间
func (c *jxrRunCtx) Deadline() (time.Time, bool) {
	return c.parent.Deadline()
}

// Done 按需惰性构建并缓存取消通知通道，避免未等待取消时的通道堆分配
// 返回: <-chan struct{} 取消通知只读通道
func (c *jxrRunCtx) Done() <-chan struct{} {
	c.mu.Lock()
	if c.done != nil {
		ch := c.done
		c.mu.Unlock()
		return ch
	}
	ch := make(chan struct{})
	c.done = ch
	if c.state.Load() != 0 {
		close(ch)
	}
	c.mu.Unlock()
	return ch
}

// Err 以无锁快路径读取当前批次状态，并发执行期间不重复调用父上下文Err
// 返回: error 取消或截止时间错误
func (c *jxrRunCtx) Err() error {
	switch c.state.Load() {
	case 0:
		return nil
	case 1:
		return context.Canceled
	default:
		return c.parentErr
	}
}

// Value 委托父上下文检索键值数据
// 入参: key 上下文键
// 返回: any 关联值
func (c *jxrRunCtx) Value(key any) any {
	return c.parent.Value(key)
}

// init 绑定父上下文并在其可取消时注册单次AfterFunc监听，不可取消上下文保持零分配
// 入参: parent 父上下文
func (c *jxrRunCtx) init(parent context.Context) {
	c.parent = parent
	c.parentErr = nil
	c.state.Store(0)
	c.done = nil
	c.stopParent = nil
	c.afterFuncUsed = false
	if parent.Done() != nil {
		c.mu.Lock()
		c.afterFuncUsed = true
		c.stopParent = context.AfterFunc(parent, c.cancelFromParent)
		c.mu.Unlock()
	}
}

// cancelFromParent 响应父上下文取消信号记录父错误并关闭已惰性创建的Done通道
func (c *jxrRunCtx) cancelFromParent() {
	c.mu.Lock()
	if c.parentErr == nil {
		err := c.parent.Err()
		if err == nil {
			err = context.Canceled
		}
		c.parentErr = err
	}
	c.stopParent = nil
	if c.state.CompareAndSwap(0, 2) && c.done != nil {
		close(c.done)
	}
	c.mu.Unlock()
}

// cancel 标记批次本地取消并关闭已惰性创建的Done通道，不触发父上下文回调
func (c *jxrRunCtx) cancel() {
	c.mu.Lock()
	if c.state.CompareAndSwap(0, 1) && c.done != nil {
		close(c.done)
	}
	c.mu.Unlock()
}

// finish 解除父上下文取消回调并返回该批次上下文是否安全可回池复用
// 返回: bool 确认无异步父取消回调待执行时返回true
func (c *jxrRunCtx) finish() bool {
	c.mu.Lock()
	stop := c.stopParent
	c.stopParent = nil
	usedAfter := c.afterFuncUsed
	c.mu.Unlock()
	if stop != nil {
		return stop()
	}
	return !usedAfter
}

// recordErr 按真实错误优先于截止与取消错误、同级取最小任务号的规则记录错误并取消其余任务
// 入参: task 出错任务索引, err 任务错误
func (b *jxrWorkerBatch) recordErr(task int, err error) {
	if err == nil {
		return
	}
	rank := 3
	if errors.Is(err, context.DeadlineExceeded) {
		rank = 2
	} else if errors.Is(err, context.Canceled) {
		rank = 1
	}
	b.errMu.Lock()
	if b.firstErr == nil || rank > b.errRank || rank == b.errRank && task < b.firstTask {
		b.firstErr = err
		b.firstTask = task
		b.errRank = rank
	}
	b.errMu.Unlock()
	b.runCtx.cancel()
}

// recordPanic 按最小任务号记录工作Goroutine中捕获的panic并取消其余任务
// 入参: task 触发panic的任务索引, recovered recover捕获值
func (b *jxrWorkerBatch) recordPanic(task int, recovered any) {
	b.errMu.Lock()
	if !b.hasPanic || task < b.panicTask {
		b.panicVal = recovered
		b.panicTask = task
		b.hasPanic = true
	}
	b.errMu.Unlock()
	b.runCtx.cancel()
}

// runSlot 在指定独占槽位上循环领取并执行剩余任务，安全拦截panic并汇报首个错误
// 入参: slot 当前工作Goroutine的独占槽位号
func (b *jxrWorkerBatch) runSlot(slot int) {
	task := b.tasks
	completed := false
	defer func() {
		if !completed {
			b.recordPanic(task, recover())
		}
	}()
	for {
		if b.runCtx.Err() != nil {
			completed = true
			return
		}
		idx := int(b.next.Add(1) - 1)
		if idx >= b.tasks {
			completed = true
			return
		}
		task = idx
		if err := b.fn(&b.runCtx, slot, idx); err != nil {
			b.recordErr(idx, err)
			completed = true
			return
		}
	}
}

// dispatch 从空闲栈LIFO复用或按需创建辅助工作Goroutine派发槽位1至workers-1的任务
// 入参: batch 当前并发批次, workers 总并发槽位数（至少为2）
func (p *jxrWorkerPool) dispatch(batch *jxrWorkerBatch, workers int) {
	need := workers - 1
	var localBuf [64]*jxrPoolWorker
	got := localBuf[:0]
	p.mu.Lock()
	avail := len(p.idle)
	take := min(need, avail)
	if take > 0 {
		if take > len(localBuf) {
			got = make([]*jxrPoolWorker, take)
		} else {
			got = localBuf[:take]
		}
		for i := range take {
			idx := len(p.idle) - 1
			w := p.idle[idx]
			p.idle[idx] = nil
			p.idle = p.idle[:idx]
			w.idleIdx = -1
			got[i] = w
		}
	}
	p.mu.Unlock()
	for i, w := range got {
		w.ch <- jxrWorkerTask{batch: batch, slot: i + 1}
	}
	for slot := take + 1; slot < workers; slot++ {
		go p.runWorker(jxrWorkerTask{batch: batch, slot: slot})
	}
}

// runWorker 执行首个派发任务后进入空闲池等待后续批次复用，空闲超时或超出上限时自动退出
// 入参: first 首次派发的批次任务
func (p *jxrWorkerPool) runWorker(first jxrWorkerTask) {
	first.batch.runSlot(first.slot)
	first.batch.wg.Done()
	w := &jxrPoolWorker{ch: make(chan jxrWorkerTask, 1), idleIdx: -1}
	timer := time.NewTimer(jxrWorkerIdleTimeout)
	defer timer.Stop()
	for {
		maxIdle := max(runtime.GOMAXPROCS(0)*2, 8)
		p.mu.Lock()
		if len(p.idle) >= maxIdle {
			p.mu.Unlock()
			return
		}
		w.idleIdx = len(p.idle)
		p.idle = append(p.idle, w)
		p.mu.Unlock()
		timer.Reset(jxrWorkerIdleTimeout)
		var task jxrWorkerTask
		select {
		case task = <-w.ch:
		case <-timer.C:
			p.mu.Lock()
			if w.idleIdx >= 0 {
				last := len(p.idle) - 1
				if w.idleIdx != last {
					moved := p.idle[last]
					p.idle[w.idleIdx] = moved
					moved.idleIdx = w.idleIdx
				}
				p.idle[last] = nil
				p.idle = p.idle[:last]
				w.idleIdx = -1
				p.mu.Unlock()
				return
			}
			p.mu.Unlock()
			task = <-w.ch
		}
		task.batch.runSlot(task.slot)
		task.batch.wg.Done()
	}
}
