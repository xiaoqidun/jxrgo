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
	"fmt"
	"math/bits"
	"sync"
)

// jxrTileRowMinShift 等常量定义预测行有界分桶池的容量范围与桶数
const (
	jxrTileRowMinShift     = 5
	jxrTileRowMaxShift     = 14
	jxrTileRowBuckets      = jxrTileRowMaxShift - jxrTileRowMinShift + 1
	jxrPoolMaxTileWidth    = 1024
	jxrPoolMaxTileChannels = 16
	jxrPoolMaxTileSlots    = 1 << jxrTileRowMaxShift
)

// jxrTileRowPools 按预测槽位数的二的幂次分桶复用解码侧宏块预测行缓冲
var jxrTileRowPools [jxrTileRowBuckets]sync.Pool

// jxrPrediction 保存反量化前的一项DC及六项低通预测系数和量化索引
type jxrPrediction struct {
	values [][7]int32
	index  uint8
}

// jxrTileRow 持有当前平面一行的独立预测缓存，行内推进通过槽位指针交换零拷贝滚动
type jxrTileRow struct {
	top      []jxrTileNeighbor
	left     jxrTileNeighbor
	zero     jxrTileNeighbor
	corner   jxrTileNeighbor
	current  jxrTileNeighbor
	residual []uint16
	storage  [][7]int32
	patterns []uint16
	bucket   int
	pooled   bool
}

// jxrEncodedMacro 保存供熵编码使用的宏块残差、相邻预测缓存、逐块最大绝对值及高通扫描方向
type jxrEncodedMacro struct {
	dc        []int64
	lp        [][16]int64
	workLow   []int64
	decoded   [][16]int64
	high      []int32
	maxAbs    [][16]int32
	flags     []bool
	cache     jxrPrediction
	dcMode    uint8
	scanMode  uint8
	hasMaxAbs bool
}

// applyJXRDCChecked 在平面、缓冲与相邻缓存静态布局已校验前提下执行规范性DC预测，完整保留标准32位算术字长溢出检查
// 入参: p 已校验图像平面, values DC系数, left, top, corner 相邻缓存, firstColumn, firstRow 分块边缘, residual 是否移除预测
// 返回: uint8 预测方向, error 数值范围错误
func applyJXRDCChecked(p *jxrPlane, values []int64, left, top, corner *jxrPrediction, firstColumn, firstRow, residual bool) (uint8, error) {
	mode := uint8(3)
	if firstColumn && !firstRow {
		mode = 1
	} else if !firstColumn && firstRow {
		mode = 0
	} else if !firstColumn && !firstRow {
		horizontal := jxrAbs(int64(corner.values[0][0]) - int64(left.values[0][0]))
		vertical := jxrAbs(int64(corner.values[0][0]) - int64(top.values[0][0]))
		if p.color != 0 && p.color != 6 {
			scale := int64(2)
			if p.color == 1 {
				scale = 8
			} else if p.color == 2 {
				scale = 4
			}
			horizontal *= scale
			vertical *= scale
			for i := 1; i <= 2; i++ {
				horizontal += jxrAbs(int64(corner.values[i][0]) - int64(left.values[i][0]))
				vertical += jxrAbs(int64(corner.values[i][0]) - int64(top.values[i][0]))
			}
		}
		if horizontal < jxrLongWordMin || horizontal > jxrLongWordMax || vertical < jxrLongWordMin || vertical > jxrLongWordMax {
			return mode, fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
		}
		mode = 2
		if horizontal*4 < vertical {
			mode = 1
		} else if vertical*4 < horizontal {
			mode = 0
		}
	}
	for i := range p.channels {
		predicted := int64(0)
		switch mode {
		case 0:
			predicted = int64(left.values[i][0])
		case 1:
			predicted = int64(top.values[i][0])
		case 2:
			round := int64(0)
			if i != 0 && (p.color == 1 || p.color == 2) {
				round = 1
			}
			predicted = (int64(left.values[i][0]) + int64(top.values[i][0]) + round) >> 1
		}
		if residual {
			values[i] -= predicted
		} else {
			values[i] += predicted
		}
		if values[i] < jxrLongWordMin || values[i] > jxrLongWordMax {
			return mode, fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
		}
	}
	return mode, nil
}

// applyJXRLPChecked 在平面与相邻缓存已校验前提下执行低通预测，完整保留标准32位算术字长溢出检查
// 入参: p 已校验图像平面, values 低通系数, dcMode DC方向, index 量化索引, left, top 相邻缓存, residual 是否移除预测
// 返回: error 数值范围错误
func applyJXRLPChecked(p *jxrPlane, values [][16]int64, dcMode, index uint8, left, top *jxrPrediction, residual bool) error {
	mode := uint8(2)
	if dcMode == 0 && index == left.index {
		mode = 0
	} else if dcMode == 1 && index == top.index {
		mode = 1
	}
	sign := int64(1)
	if residual {
		sign = -1
	}
	for i := range p.channels {
		if residual && i != 0 && p.color == 2 && dcMode == 1 {
			values[i][5] -= values[i][1]
		}
		if i == 0 || p.color != 1 && p.color != 2 {
			if mode == 0 {
				values[i][4] += sign * int64(left.values[i][4])
				values[i][8] += sign * int64(left.values[i][5])
				values[i][12] += sign * int64(left.values[i][6])
			} else if mode == 1 {
				for j := 1; j <= 3; j++ {
					values[i][j] += sign * int64(top.values[i][j])
				}
			}
		} else if p.color == 1 {
			if mode == 0 {
				values[i][2] += sign * int64(left.values[i][2])
			} else if mode == 1 {
				values[i][1] += sign * int64(top.values[i][1])
			}
		} else {
			if mode == 0 {
				for _, j := range [3]int{4, 2, 6} {
					values[i][j] += sign * int64(left.values[i][j])
				}
			} else if mode == 1 {
				values[i][4] += sign * int64(top.values[i][4])
				values[i][1] += sign * int64(top.values[i][5])
			}
			if !residual && dcMode == 1 {
				values[i][5] += values[i][1]
			}
		}
		if err := checkJXRWords(values[i][1:], true); err != nil {
			return err
		}
	}
	return nil
}

// storeJXRLowChecked 在平面与预测缓存已预分配校验前提下直接写入预测缓存
// 入参: p 已校验图像平面, dc DC系数, lp 低通系数，nil表示全零, index 量化索引, dst 已预分配目标缓存
func storeJXRLowChecked(p *jxrPlane, dc []int64, lp [][16]int64, index uint8, dst *jxrPrediction) {
	clear(dst.values)
	dst.index = index
	for i := range p.channels {
		dst.values[i][0] = int32(dc[i])
		if lp == nil {
			continue
		}
		if i == 0 || p.color != 1 && p.color != 2 {
			for j := 1; j <= 4; j++ {
				dst.values[i][j] = int32(lp[i][j])
			}
			dst.values[i][5], dst.values[i][6] = int32(lp[i][8]), int32(lp[i][12])
		} else if p.color == 1 {
			dst.values[i][1], dst.values[i][2] = int32(lp[i][1]), int32(lp[i][2])
		} else {
			for _, j := range [5]int{1, 2, 4, 5, 6} {
				dst.values[i][j] = int32(lp[i][j])
			}
		}
	}
}

// jxrHighpassModeChecked 在平面与低通系数范围已校验前提下计算高通方向，保留强度累加的32位溢出检查
// 入参: p 已校验图像平面, values 已校验低通系数
// 返回: uint8 左、上或不预测的方向, error 数值范围错误
func jxrHighpassModeChecked(p *jxrPlane, values [][16]int64) (uint8, error) {
	horizontal := jxrAbs(values[0][1]) + jxrAbs(values[0][2]) + jxrAbs(values[0][3])
	vertical := jxrAbs(values[0][4]) + jxrAbs(values[0][8]) + jxrAbs(values[0][12])
	if p.color != 0 && p.color != 6 {
		for i := 1; i <= 2; i++ {
			horizontal += jxrAbs(values[i][1])
			if p.color == 1 {
				vertical += jxrAbs(values[i][2])
			} else if p.color == 2 {
				vertical += jxrAbs(values[i][2]) + jxrAbs(values[i][6])
				horizontal += jxrAbs(values[i][5])
			} else {
				vertical += jxrAbs(values[i][4])
			}
		}
	}
	if horizontal < jxrLongWordMin || horizontal > jxrLongWordMax || vertical < jxrLongWordMin || vertical > jxrLongWordMax {
		return 2, fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
	}
	if horizontal*4 < vertical {
		return 0, nil
	}
	if vertical*4 < horizontal {
		return 1, nil
	}
	return 2, nil
}

// dequantJXRHigh32Dirty 按可选物理块脏位图对三十二位高通系数缓冲执行反量化缩放，跳过已知全零块
// 入参: p 已校验图像平面, values 分量步长为256的三十二位高通系数缓冲, q 已校验分块量化参数, index 当前量化集合索引, longWord 是否使用三十二位范围, dirty 可选逐分量非零物理块位图
// 返回: error 动态索引或数值范围错误
func dequantJXRHigh32Dirty(p *jxrPlane, values []int32, q *jxrTileQuant, index int, longWord bool, dirty []uint16) error {
	if index < 0 || index >= q.hpCount {
		return fmt.Errorf("%w: JPEG XR highpass quantization index", ErrInvalid)
	}
	low, high := jxrWordBounds(longWord)
	for i := range p.channels {
		blocks := 16
		if i != 0 && p.color == 1 {
			blocks = 4
		} else if i != 0 && p.color == 2 {
			blocks = 8
		}
		factor := jxrQuantScale(q.hp[index][i], p.scaled, 1)
		if factor < 1 {
			return fmt.Errorf("%w: JPEG XR dequantized coefficient range", ErrInvalid)
		}
		mask := uint16(1<<blocks - 1)
		if dirty != nil {
			mask &= dirty[i]
			if mask == 0 {
				continue
			}
		}
		base := i * 256
		if factor == 1 {
			if longWord {
				continue
			}
			if !jxrDequantHighChannel32(values[base:base+256], mask, 1, -32768, 32767) {
				return fmt.Errorf("%w: JPEG XR dequantized coefficient range", ErrInvalid)
			}
			continue
		}
		minV, maxV := low/factor, high/factor
		if factor <= 1<<30 {
			if !jxrDequantHighChannel32(values[base:base+256], mask, int32(factor), int32(minV), int32(maxV)) {
				return fmt.Errorf("%w: JPEG XR dequantized coefficient range", ErrInvalid)
			}
			continue
		}
		for m := mask; m != 0; m &= m - 1 {
			block := bits.TrailingZeros16(m)
			s := values[base+block*16 : base+block*16+16]
			for j := 1; j < 16; j++ {
				v := int64(s[j])
				if v == 0 {
					continue
				}
				if v < minV || v > maxV {
					return fmt.Errorf("%w: JPEG XR dequantized coefficient range", ErrInvalid)
				}
				s[j] = int32(v * factor)
			}
		}
	}
	return nil
}

// applyJXRHighPrediction32Dirty 在平面与系数范围已校验前提下执行三十二位高通预测并同步维护物理块脏位图
// 入参: p 已校验平面格式, values 三十二位系数缓冲, mode 预测方向, residual 是否移除预测, dirty 可选逐分量非零物理块位图
// 返回: error 数值范围错误
func applyJXRHighPrediction32Dirty(p *jxrPlane, values []int32, mode uint8, residual bool, dirty []uint16) error {
	if mode == 2 {
		return nil
	}
	for i := range p.channels {
		if dirty != nil && dirty[i] == 0 {
			continue
		}
		width, height := 4, 4
		if i != 0 && (p.color == 1 || p.color == 2) {
			width = 2
			if p.color == 1 {
				height = 2
			}
		}
		for order := range width * height {
			block := order
			if residual {
				block = width*height - 1 - order
			}
			neighbor, step := block-1, 4
			if mode == 0 && block%width == 0 {
				continue
			}
			if mode == 1 {
				if block < width {
					continue
				}
				neighbor, step = block-width, 1
			}
			for j := 1; j <= 3; j++ {
				at, from := i*256+block*16+j*step, i*256+neighbor*16+j*step
				value := int64(values[at]) + int64(values[from])
				if residual {
					value = int64(values[at]) - int64(values[from])
				}
				if value < jxrLongWordMin || value > jxrLongWordMax {
					return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
				}
				values[at] = int32(value)
				if dirty != nil && value != 0 {
					dirty[i] |= uint16(1) << block
				}
			}
		}
	}
	return nil
}

// applyJXRHighPredictionChecked 在平面与系数范围已校验前提下执行三十二位高通预测，完整保留标准32位算术字长溢出检查
// 入参: p 已校验平面格式, values 三十二位系数缓冲, mode 预测方向, residual 是否移除预测
// 返回: error 数值范围错误
func applyJXRHighPredictionChecked(p *jxrPlane, values []int32, mode uint8, residual bool) error {
	if mode == 2 {
		return nil
	}
	for i := range p.channels {
		width, height := 4, 4
		if i != 0 && (p.color == 1 || p.color == 2) {
			width = 2
			if p.color == 1 {
				height = 2
			}
		}
		for order := range width * height {
			block := order
			if residual {
				block = width*height - 1 - order
			}
			neighbor, step := block-1, 4
			if mode == 0 && block%width == 0 {
				continue
			}
			if mode == 1 {
				if block < width {
					continue
				}
				neighbor, step = block-width, 1
			}
			for j := 1; j <= 3; j++ {
				at, from := i*256+block*16+j*step, i*256+neighbor*16+j*step
				value := int64(values[at]) + int64(values[from])
				if residual {
					value = int64(values[at]) - int64(values[from])
				}
				if value < jxrLongWordMin || value > jxrLongWordMax {
					return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
				}
				values[at] = int32(value)
			}
		}
	}
	return nil
}

// jxrPredictionRowWork 计算预测行及三个工作缓存的全平台存储字节数，溢出返回最大值
// 入参: width 分块宽度，单位为宏块, channels 分量数
// 返回: uint64 预测行存储字节数
func jxrPredictionRowWork(width uint64, channels int) uint64 {
	if channels < 1 || width > (^uint64(0)-256)/64 || width > ^uint64(0)-4 {
		return ^uint64(0)
	}
	work := uint64(256) + width*64
	if uint64(channels) > (^uint64(0)-work)/2 {
		return ^uint64(0)
	}
	work += uint64(channels) * 2
	if uint64(channels) > ^uint64(0)/30 {
		return ^uint64(0)
	}
	size := uint64(channels) * 30
	if width+3 > (^uint64(0)-work)/size {
		return ^uint64(0)
	}
	return work + (width+3)*size
}

// getJXRTileRow 优先从有界分桶池复用清零预测行，超出池容量时直接分配
// 入参: ctx Context, width 宏块宽度, channels 分量数
// 返回: *jxrTileRow 预测行, error 参数、溢出或取消错误
func getJXRTileRow(ctx context.Context, width, channels int) (*jxrTileRow, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if width < 1 || channels < 1 {
		return nil, fmt.Errorf("%w: JPEG XR prediction row dimensions", ErrInvalid)
	}
	work := jxrPredictionRowWork(uint64(width), channels)
	if work > uint64(^uint(0)>>1) {
		return nil, fmt.Errorf("%w: JPEG XR prediction row overflow", ErrInvalid)
	}
	slots := (width + 3) * channels
	patternSlots := (width + 4) * channels
	bucket := -1
	if width <= jxrPoolMaxTileWidth && channels <= jxrPoolMaxTileChannels {
		bucket = jxrPow2Bucket(slots, jxrTileRowMinShift, jxrTileRowMaxShift)
	}
	if bucket < 0 {
		return newJXRTileRow(ctx, width, channels)
	}
	var row *jxrTileRow
	if cached := jxrTileRowPools[bucket].Get(); cached != nil {
		row = cached.(*jxrTileRow)
	} else {
		row = &jxrTileRow{bucket: bucket}
	}
	row.pooled = true
	row.bucket = bucket
	bucketSlots := 1 << (jxrTileRowMinShift + bucket)
	if cap(row.top) < width {
		row.top = make([]jxrTileNeighbor, width)
	} else {
		row.top = row.top[:width]
	}
	if cap(row.storage) < slots {
		row.storage = make([][7]int32, max(slots, bucketSlots))
	} else {
		row.storage = row.storage[:cap(row.storage)]
		clear(row.storage[:slots])
	}
	if cap(row.patterns) < patternSlots {
		row.patterns = make([]uint16, max(patternSlots, bucketSlots+channels))
	} else {
		row.patterns = row.patterns[:cap(row.patterns)]
		clear(row.patterns[:patternSlots])
	}
	storage, patterns := row.storage[:slots], row.patterns[:patternSlots]
	row.residual = patterns[slots:patternSlots:patternSlots]
	for n := range width + 3 {
		if n&1023 == 0 {
			if err := ctx.Err(); err != nil {
				putJXRTileRow(row)
				return nil, err
			}
		}
		cache := &row.current
		if n < width {
			cache = &row.top[n]
		} else if n == width {
			cache = &row.zero
		} else if n == width+1 {
			cache = &row.corner
		}
		cache.low.values = storage[n*channels : (n+1)*channels : (n+1)*channels]
		cache.low.index = 0
		cache.pattern = patterns[n*channels : (n+1)*channels : (n+1)*channels]
	}
	row.left = row.zero
	if err := ctx.Err(); err != nil {
		putJXRTileRow(row)
		return nil, err
	}
	return row, nil
}

// putJXRTileRow 将合法容量的池化预测行清空引用后归还至对应分桶池
// 入参: r 预测行指针
func putJXRTileRow(r *jxrTileRow) {
	if r == nil || !r.pooled {
		return
	}
	r.pooled = false
	if r.bucket >= 0 && r.bucket < len(jxrTileRowPools) && cap(r.top) <= jxrPoolMaxTileWidth && cap(r.storage) <= jxrPoolMaxTileSlots && cap(r.patterns) <= jxrPoolMaxTileSlots+jxrPoolMaxTileChannels {
		r.top = r.top[:0]
		r.left, r.zero, r.corner, r.current = jxrTileNeighbor{}, jxrTileNeighbor{}, jxrTileNeighbor{}, jxrTileNeighbor{}
		r.residual = nil
		jxrTileRowPools[r.bucket].Put(r)
	}
}

// newJXRTileRow 一次分配预测行，所有缓存持有互不重叠的分量存储
// 入参: ctx Context, width 宏块宽度, channels 分量数
// 返回: *jxrTileRow 预测行, error 参数、溢出或取消错误
func newJXRTileRow(ctx context.Context, width, channels int) (*jxrTileRow, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if width < 1 || channels < 1 {
		return nil, fmt.Errorf("%w: JPEG XR prediction row dimensions", ErrInvalid)
	}
	work := jxrPredictionRowWork(uint64(width), channels)
	if work > uint64(^uint(0)>>1) {
		return nil, fmt.Errorf("%w: JPEG XR prediction row overflow", ErrInvalid)
	}
	storage := make([][7]int32, (width+3)*channels)
	patterns := make([]uint16, (width+4)*channels)
	row := &jxrTileRow{top: make([]jxrTileNeighbor, width), storage: storage, patterns: patterns}
	row.residual = patterns[(width+3)*channels : (width+4)*channels : (width+4)*channels]
	for n := range width + 3 {
		if n&1023 == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		cache := &row.current
		if n < width {
			cache = &row.top[n]
		} else if n == width {
			cache = &row.zero
		} else if n == width+1 {
			cache = &row.corner
		}
		cache.low.values = storage[n*channels : (n+1)*channels : (n+1)*channels]
		cache.pattern = patterns[n*channels : (n+1)*channels : (n+1)*channels]
	}
	row.left = row.zero
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return row, nil
}

// startRow 清空分块首列不使用的工作缓存并将左邻切回独立清零槽位，不改写上一行数据
func (r *jxrTileRow) startRow() {
	clear(r.zero.low.values)
	r.zero.low.index = 0
	clear(r.zero.pattern)
	r.left = r.zero
	clear(r.corner.low.values)
	r.corner.low.index = 0
	clear(r.corner.pattern)
	clear(r.current.low.values)
	r.current.low.index = 0
	clear(r.current.pattern)
	clear(r.residual)
}

// reset 清空频带独立的预测值、归位各槽位切片并保留已分配存储
func (r *jxrTileRow) reset() {
	width := len(r.top)
	channels := len(r.residual)
	slots := (width + 3) * channels
	patternSlots := (width + 4) * channels
	clear(r.storage[:slots])
	clear(r.patterns[:patternSlots])
	for n := range width {
		r.top[n].low.values = r.storage[n*channels : (n+1)*channels : (n+1)*channels]
		r.top[n].low.index = 0
		r.top[n].pattern = r.patterns[n*channels : (n+1)*channels : (n+1)*channels]
	}
	r.zero.low.values = r.storage[width*channels : (width+1)*channels : (width+1)*channels]
	r.zero.low.index = 0
	r.zero.pattern = r.patterns[width*channels : (width+1)*channels : (width+1)*channels]
	r.left = r.zero
	r.corner.low.values = r.storage[(width+1)*channels : (width+2)*channels : (width+2)*channels]
	r.corner.low.index = 0
	r.corner.pattern = r.patterns[(width+1)*channels : (width+2)*channels : (width+2)*channels]
	r.current.low.values = r.storage[(width+2)*channels : (width+3)*channels : (width+3)*channels]
	r.current.low.index = 0
	r.current.pattern = r.patterns[(width+2)*channels : (width+3)*channels : (width+3)*channels]
}

// advance 通过三槽位循环指针交换零拷贝滚动当前、上方及左上邻居缓存，外部别名源先安全拷贝入当前工作槽
// 入参: x 当前列, current 当前宏块缓存
// 返回: error 缓存容量或列序号错误
func (r *jxrTileRow) advance(x int, current *jxrTileNeighbor) error {
	count := len(r.current.low.values)
	if x < 0 || x >= len(r.top) || current == nil || len(current.low.values) != count {
		return fmt.Errorf("%w: JPEG XR prediction row update", ErrInvalid)
	}
	if current.pattern != nil && len(current.pattern) != count {
		return fmt.Errorf("%w: JPEG XR prediction row pattern storage", ErrInvalid)
	}
	if current.pattern == nil || count != 0 && (&current.low.values[0] != &r.current.low.values[0] || &current.pattern[0] != &r.current.pattern[0]) {
		copy(r.current.low.values, current.low.values)
		r.current.low.index = current.low.index
		if current.pattern == nil {
			clear(r.current.pattern)
		} else {
			copy(r.current.pattern, current.pattern)
		}
	} else {
		r.current.low.index = current.low.index
	}
	finished := r.current
	oldTop := r.top[x]
	recycled := r.corner
	r.top[x] = finished
	r.left = finished
	r.corner = oldTop
	r.current = recycled
	return nil
}

// applyJXRHighPredictionEncodeChecked 在编码路径执行三十二位高通残差预测，仅校验被修改位置的反量化范围并精确维护各块最大绝对值
// 入参: p 已校验平面格式, values 已量化三十二位高通缓冲, mode 预测方向, hp 逐分量高通量化参数, longWord 是否使用三十二位范围, maxAbs 逐分量各物理块最大绝对值切片
// 返回: error 数值范围错误
func applyJXRHighPredictionEncodeChecked(p *jxrPlane, values []int32, mode uint8, hp []uint8, longWord bool, maxAbs [][16]int32) error {
	if mode == 2 {
		return nil
	}
	low, high := jxrWordBounds(longWord)
	for i := range p.channels {
		factor := jxrQuantScale(hp[i], p.scaled, 1)
		checkBound := !(longWord && factor == 1)
		minQ, maxQ := low/factor, high/factor
		width, height := 4, 4
		if i != 0 && (p.color == 1 || p.color == 2) {
			width = 2
			if p.color == 1 {
				height = 2
			}
		}
		chVals := values[i*256 : (i+1)*256]
		var chMax *[16]int32
		if maxAbs != nil {
			chMax = &maxAbs[i]
		}
		for order := range width * height {
			block := width*height - 1 - order
			neighbor, step := block-1, 4
			if mode == 0 && block%width == 0 {
				continue
			}
			if mode == 1 {
				if block < width {
					continue
				}
				neighbor, step = block-width, 1
			}
			origMax := int32(0)
			if chMax != nil {
				origMax = chMax[block]
			}
			needRescan := false
			blkOff := block * 16
			nbrOff := neighbor * 16
			for j := 1; j <= 3; j++ {
				at, from := blkOff+j*step, nbrOff+j*step
				old := chVals[at]
				value := int64(old) - int64(chVals[from])
				if value < jxrLongWordMin || value > jxrLongWordMax {
					return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
				}
				if checkBound && (value < minQ || value > maxQ) {
					return fmt.Errorf("%w: JPEG XR dequantized highpass residual range", ErrInvalid)
				}
				nv := int32(value)
				chVals[at] = nv
				if chMax != nil {
					oldAbs := old
					if oldAbs < 0 {
						oldAbs = -oldAbs
					}
					newAbs := nv
					if newAbs < 0 {
						newAbs = -newAbs
					}
					if newAbs > chMax[block] {
						chMax[block] = newAbs
					} else if oldAbs == origMax && newAbs < oldAbs {
						needRescan = true
					}
				}
			}
			if chMax != nil && needRescan && chMax[block] == origMax {
				var mx int32
				blk := chVals[blkOff : blkOff+16]
				for k := 1; k < 16; k++ {
					v := blk[k]
					if v < 0 {
						v = -v
					}
					if v > mx {
						mx = v
					}
				}
				chMax[block] = mx
			}
		}
	}
	return nil
}

// jxrHighChannelMaxAbsChecked 校验高通块首零位与可选十六位范围并计算各物理块最大绝对值
// 入参: values 单通道高通系数切片, blocks 有效块数, check16 是否校验十六位有符号范围, maxAbs 目标最大绝对值数组
// 返回: error 保留位或范围错误
func jxrHighChannelMaxAbsChecked(values []int32, blocks int, check16 bool, maxAbs *[16]int32) error {
	for block := range blocks {
		blk := values[block*16 : block*16+16]
		if blk[0] != 0 {
			return fmt.Errorf("%w: JPEG XR highpass output reserved coefficient", ErrInvalid)
		}
		var mx int32
		if check16 {
			var ov uint32
			for k := 1; k < 16; k++ {
				v := blk[k]
				ov |= uint32(v) + 32768
				if v < 0 {
					v = -v
				}
				if v > mx {
					mx = v
				}
			}
			if ov >= 65536 {
				return fmt.Errorf("%w: JPEG XR 16-bit coefficient range", ErrInvalid)
			}
		} else {
			for k := 1; k < 16; k++ {
				v := blk[k]
				if v < 0 {
					v = -v
				}
				if v > mx {
					mx = v
				}
			}
		}
		maxAbs[block] = mx
	}
	return nil
}

// prepareMacroIndependent 完成单个宏块全部无跨宏块依赖的前置编码计算（低通量化、原地融合SIMD高通量化、原地预测与块最大绝对值）
// 入参: ctx Context, q 分块量化集合, lpIndex, hpIndex 量化索引, at 宏块序号, exact 是否要求精确恢复, dcOut 目标量化后DC切片, lpOut 目标量化后LP切片, maxAbsOut 目标逐块最大绝对值切片, workLow 复用低通工作切片, decoded 复用反量化缓冲
// 返回: uint8 高通扫描方向, error 索引、精度、范围或取消错误
func (c *jxrCoefficients) prepareMacroIndependent(ctx context.Context, q *jxrTileQuant, lpIndex, hpIndex, at int, exact bool, dcOut []int64, lpOut [][16]int64, maxAbsOut [][16]int32, workLow []int64, decoded [][16]int64) (uint8, error) {
	p := &c.plane
	if lpIndex < 0 || lpIndex >= q.lpCount || hpIndex < 0 || hpIndex >= q.hpCount || p.bands < 2 && q.useLP && hpIndex != lpIndex {
		return 2, fmt.Errorf("%w: JPEG XR encoder quantization index", ErrInvalid)
	}
	low, high := c.lowMacro(at), c.highMacro(at)
	if c.longWord {
		for i, v := range low {
			workLow[i] = int64(v)
		}
	} else {
		var lowOv uint32
		for i, v := range low {
			lowOv |= uint32(v) + 32768
			workLow[i] = int64(v)
		}
		if lowOv >= 65536 {
			return 2, fmt.Errorf("%w: JPEG XR 16-bit coefficient range", ErrInvalid)
		}
	}
	if p.bands >= 2 {
		if !c.longWord {
			var highOv uint32
			for _, v := range high {
				highOv |= uint32(v) + 32768
			}
			if highOv >= 65536 {
				return 2, fmt.Errorf("%w: JPEG XR 16-bit coefficient range", ErrInvalid)
			}
		}
		if exact {
			for index := range p.channels {
				blocks := 16
				if index != 0 && p.color == 1 {
					blocks = 4
				} else if index != 0 && p.color == 2 {
					blocks = 8
				}
				for block := range blocks {
					for k := 1; k < 16; k++ {
						if high[index*256+block*16+k] != 0 {
							return 2, fmt.Errorf("%w: JPEG XR omitted highpass precision", ErrUnsupported)
						}
					}
				}
			}
		}
	}
	if p.bands == 3 {
		for index := range p.channels {
			count := 16
			if index != 0 && p.color == 1 {
				count = 4
			} else if index != 0 && p.color == 2 {
				count = 8
			}
			for k := 1; k < count; k++ {
				if exact && workLow[index*16+k] != 0 {
					return 2, fmt.Errorf("%w: JPEG XR omitted lowpass precision", ErrUnsupported)
				}
				workLow[index*16+k] = 0
			}
		}
	}
	if err := quantJXRLowChecked(ctx, p, workLow, q.dc[:p.channels], q.lp[lpIndex][:p.channels], c.longWord, exact); err != nil {
		return 2, err
	}
	clear(dcOut[:p.channels])
	clear(lpOut[:p.channels])
	for index := range p.channels {
		dcOut[index] = workLow[index*16]
		copy(lpOut[index][1:], workLow[index*16+1:(index+1)*16])
	}
	if p.bands >= 2 {
		return 2, nil
	}
	mode, err := jxrHighpassModeChecked(p, lpOut[:p.channels])
	if err != nil {
		return 2, err
	}
	hp := q.hp[hpIndex]
	lowBound, highBound := jxrWordBounds(c.longWord)
	if !p.legacyHighpassPrediction {
		for ch := range p.channels {
			blocks := 16
			if ch != 0 && p.color == 1 {
				blocks = 4
			} else if ch != 0 && p.color == 2 {
				blocks = 8
			}
			seg := high[ch*256 : (ch+1)*256]
			factor := jxrQuantScale(hp[ch], p.scaled, 1)
			if factor == 1 {
				if err := jxrHighChannelMaxAbsChecked(seg, blocks, !c.longWord, &maxAbsOut[ch]); err != nil {
					return 2, err
				}
				continue
			}
			minQ, maxQ := lowBound/factor, highBound/factor
			if !exact && factor < 1<<20 && jxrQuantHighChannel32Fast(seg, blocks, int32(factor), int32(minQ), int32(maxQ), c.longWord, &maxAbsOut[ch]) {
				for block := range blocks {
					if seg[block*16] != 0 {
						return 2, fmt.Errorf("%w: JPEG XR highpass output reserved coefficient", ErrInvalid)
					}
				}
				continue
			}
			if !c.longWord {
				var highOv uint32
				for block := range blocks {
					blk := seg[block*16 : block*16+16]
					for k := range 16 {
						highOv |= uint32(blk[k]) + 32768
					}
				}
				if highOv >= 65536 {
					return 2, fmt.Errorf("%w: JPEG XR 16-bit coefficient range", ErrInvalid)
				}
			}
			if err := quantJXRHighChannel32(seg, blocks, factor, lowBound, highBound, exact); err != nil {
				return 2, err
			}
			if err := jxrHighChannelMaxAbsChecked(seg, blocks, false, &maxAbsOut[ch]); err != nil {
				return 2, err
			}
		}
		if err := applyJXRHighPredictionEncodeChecked(p, high, mode, hp, c.longWord, maxAbsOut); err != nil {
			return 2, err
		}
		return mode, nil
	}
	if !c.longWord {
		var highOv uint32
		for _, v := range high {
			highOv |= uint32(v) + 32768
		}
		if highOv >= 65536 {
			return 2, fmt.Errorf("%w: JPEG XR 16-bit coefficient range", ErrInvalid)
		}
	}
	if err := dequantJXRLowComponentsChecked(p, dcOut, lpOut, q, lpIndex, c.longWord, decoded); err != nil {
		return 2, err
	}
	predMode, err := jxrHighpassModeChecked(p, decoded)
	if err != nil {
		return 2, err
	}
	if err := applyJXRHighPredictionChecked(p, high, predMode, true); err != nil {
		return 2, err
	}
	if !c.longWord {
		if err := checkJXRWords32(high[:p.channels*256], false); err != nil {
			return 2, err
		}
	}
	if err := quantJXRHighChecked(ctx, p, high, hp, c.longWord, exact); err != nil {
		return 2, err
	}
	for ch := range p.channels {
		blocks := 16
		if ch != 0 && p.color == 1 {
			blocks = 4
		} else if ch != 0 && p.color == 2 {
			blocks = 8
		}
		if err := jxrHighChannelMaxAbsChecked(high[ch*256:(ch+1)*256], blocks, false, &maxAbsOut[ch]); err != nil {
			return 2, err
		}
	}
	return mode, nil
}

// prepareMacroMutableChecked 在独占可写系数前提下原地完成宏块量化、高通预测、残差校验与DC/LP预测，消除每块三千字节拷贝
// 入参: ctx Context, q 已校验分块量化集合, lpIndex, hpIndex 当前宏块量化索引, m 宏块及相邻缓存, exact 是否要求精确恢复, output 已初始化残差缓冲
// 返回: error 索引、精度、数值或取消错误
func (c *jxrCoefficients) prepareMacroMutableChecked(ctx context.Context, q *jxrTileQuant, lpIndex, hpIndex int, m jxrMacroContext, exact bool, output *jxrEncodedMacro) error {
	p := &c.plane
	mode, err := c.prepareMacroIndependent(ctx, q, lpIndex, hpIndex, m.at, exact, output.dc, output.lp, output.maxAbs, output.workLow, output.decoded)
	if err != nil {
		return err
	}
	if output.cache.values == nil {
		output.cache.values = make([][7]int32, p.channels)
	}
	storeJXRLowChecked(p, output.dc[:p.channels], output.lp[:p.channels], uint8(lpIndex), &output.cache)
	output.scanMode = mode
	if p.bands < 2 {
		output.high = c.highMacro(m.at)
		output.hasMaxAbs = true
	} else {
		output.hasMaxAbs = false
	}
	var left, top, corner *jxrPrediction
	if m.left != nil {
		left = &m.left.low
	}
	if m.top != nil {
		top = &m.top.low
	}
	if m.corner != nil {
		corner = &m.corner.low
	}
	dcMode, err := applyJXRDCChecked(p, output.dc[:p.channels], left, top, corner, m.firstColumn, m.firstRow, true)
	if err != nil {
		return err
	}
	output.dcMode = dcMode
	if p.bands != 3 {
		if err := applyJXRLPChecked(p, output.lp[:p.channels], dcMode, uint8(lpIndex), left, top, true); err != nil {
			return err
		}
	}
	if err := checkJXRWords(output.dc[:p.channels], c.longWord); err != nil {
		return err
	}
	for index := range p.channels {
		if err := checkJXRWords(output.lp[index][1:], c.longWord); err != nil {
			return err
		}
	}
	return nil
}

// prepareMacroChecked 在分块静态平面、量化集合与复用残差缓冲已校验前提下准备宏块残差，保留全部动态索引与字长范围检查
// 入参: ctx Context, q 已校验分块量化集合, lpIndex, hpIndex 当前宏块量化索引, m 宏块及相邻缓存, exact 是否要求精确恢复, output 已初始化残差缓冲
// 返回: error 索引、精度、数值或取消错误
func (c *jxrCoefficients) prepareMacroChecked(ctx context.Context, q *jxrTileQuant, lpIndex, hpIndex int, m jxrMacroContext, exact bool, output *jxrEncodedMacro) error {
	p := &c.plane
	if lpIndex < 0 || lpIndex >= q.lpCount || hpIndex < 0 || hpIndex >= q.hpCount || p.bands < 2 && q.useLP && hpIndex != lpIndex {
		return fmt.Errorf("%w: JPEG XR encoder quantization index", ErrInvalid)
	}
	low, high := c.lowMacro(m.at), c.highMacro(m.at)
	values := output.workLow
	if c.longWord {
		for i, v := range low {
			values[i] = int64(v)
		}
	} else {
		var lowOv uint32
		for i, v := range low {
			lowOv |= uint32(v) + 32768
			values[i] = int64(v)
		}
		if lowOv >= 65536 {
			return fmt.Errorf("%w: JPEG XR 16-bit coefficient range", ErrInvalid)
		}
		var highOv uint32
		for _, v := range high {
			highOv |= uint32(v) + 32768
		}
		if highOv >= 65536 {
			return fmt.Errorf("%w: JPEG XR 16-bit coefficient range", ErrInvalid)
		}
	}
	if p.bands < 2 {
		copy(output.high[:len(high)], high)
	} else {
		if exact {
			for index := range p.channels {
				blocks := 16
				if index != 0 && p.color == 1 {
					blocks = 4
				} else if index != 0 && p.color == 2 {
					blocks = 8
				}
				for block := range blocks {
					for at := 1; at < 16; at++ {
						if high[index*256+block*16+at] != 0 {
							return fmt.Errorf("%w: JPEG XR omitted highpass precision", ErrUnsupported)
						}
					}
				}
			}
		}
		clear(output.high[:len(high)])
	}
	if p.bands == 3 {
		for index := range p.channels {
			count := 16
			if index != 0 && p.color == 1 {
				count = 4
			} else if index != 0 && p.color == 2 {
				count = 8
			}
			for at := 1; at < count; at++ {
				if exact && values[index*16+at] != 0 {
					return fmt.Errorf("%w: JPEG XR omitted lowpass precision", ErrUnsupported)
				}
				values[index*16+at] = 0
			}
		}
	}
	if err := quantJXRLowChecked(ctx, p, values, q.dc[:p.channels], q.lp[lpIndex][:p.channels], c.longWord, exact); err != nil {
		return err
	}
	clear(output.dc)
	clear(output.lp)
	for index := range p.channels {
		output.dc[index] = values[index*16]
		copy(output.lp[index][1:], values[index*16+1:(index+1)*16])
	}
	if output.cache.values == nil {
		output.cache.values = make([][7]int32, p.channels)
	}
	storeJXRLowChecked(p, output.dc[:p.channels], output.lp[:p.channels], uint8(lpIndex), &output.cache)
	output.scanMode = 2
	if p.bands < 2 {
		if err := c.prepareHighpass(ctx, q, lpIndex, hpIndex, exact, output); err != nil {
			return err
		}
	}
	var left, top, corner *jxrPrediction
	if m.left != nil {
		left = &m.left.low
	}
	if m.top != nil {
		top = &m.top.low
	}
	if m.corner != nil {
		corner = &m.corner.low
	}
	mode, err := applyJXRDCChecked(p, output.dc[:p.channels], left, top, corner, m.firstColumn, m.firstRow, true)
	if err != nil {
		return err
	}
	output.dcMode = mode
	if p.bands != 3 {
		if err := applyJXRLPChecked(p, output.lp[:p.channels], mode, uint8(lpIndex), left, top, true); err != nil {
			return err
		}
	}
	if err := checkJXRWords(output.dc[:p.channels], c.longWord); err != nil {
		return err
	}
	for index := range p.channels {
		if err := checkJXRWords(output.lp[index][1:], c.longWord); err != nil {
			return err
		}
	}
	return nil
}

// prepareHighpass 计算熵扫描和重建方向，并按对应解码过程准备有界残差
// 入参: ctx Context, q 分块量化集合, lpIndex 低通量化索引, hpIndex 高通量化索引, exact 是否精确恢复, output 宏块编码输出缓冲
// 返回: error 预测、量化、残差范围或取消错误
func (c *jxrCoefficients) prepareHighpass(ctx context.Context, q *jxrTileQuant, lpIndex, hpIndex int, exact bool, output *jxrEncodedMacro) error {
	p := &c.plane
	mode, err := jxrHighpassModeChecked(p, output.lp[:p.channels])
	if err != nil {
		return err
	}
	output.scanMode = mode
	hp := q.hp[hpIndex]
	if !p.legacyHighpassPrediction {
		if err := quantJXRHighChecked(ctx, p, output.high, hp, c.longWord, exact); err != nil {
			return err
		}
		if err := applyJXRHighPredictionChecked(p, output.high, mode, true); err != nil {
			return err
		}
		return c.checkQuantizedHighResidual(ctx, output.high, hp)
	}
	if err := dequantJXRLowComponentsChecked(p, output.dc, output.lp, q, lpIndex, c.longWord, output.decoded); err != nil {
		return err
	}
	mode, err = jxrHighpassModeChecked(p, output.decoded)
	if err != nil {
		return err
	}
	if err := applyJXRHighPredictionChecked(p, output.high, mode, true); err != nil {
		return err
	}
	if !c.longWord {
		if err := checkJXRWords32(output.high[:p.channels*256], false); err != nil {
			return err
		}
	}
	return quantJXRHighChecked(ctx, p, output.high, hp, c.longWord, exact)
}

// checkQuantizedHighResidual 确认参考顺序的三十二位残差可在声明的字长内反量化
// 入参: ctx Context, values 三十二位高通量化残差, hp 各分量高通量化参数
// 返回: error 残差越界或取消错误
func (c *jxrCoefficients) checkQuantizedHighResidual(ctx context.Context, values []int32, hp []uint8) error {
	low, high := jxrWordBounds(c.longWord)
	for channel := range c.plane.channels {
		factor := jxrQuantScale(hp[channel], c.plane.scaled, 1)
		if c.longWord && factor == 1 {
			continue
		}
		seg := values[channel*256 : (channel+1)*256]
		if !c.longWord && factor == 1 {
			var ov uint32
			for _, value := range seg {
				ov |= uint32(value) + 32768
			}
			if ov >= 65536 {
				return fmt.Errorf("%w: JPEG XR dequantized highpass residual range", ErrInvalid)
			}
			continue
		}
		minimum, maximum := low/factor, high/factor
		for _, value := range seg {
			v := int64(value)
			if v < minimum || v > maximum {
				return fmt.Errorf("%w: JPEG XR dequantized highpass residual range", ErrInvalid)
			}
		}
	}
	return nil
}

// prepareLowStorage 首次为实际分量数建立独立残差和临时存储，后续宏块复用且不扩大已有缓冲
// 入参: channels 已校验的分量数
// 返回: error 已有缓冲布局错误
func (m *jxrEncodedMacro) prepareLowStorage(channels int) error {
	if channels < 1 || (m.dc == nil) != (m.workLow == nil) || (m.lp == nil) != (m.decoded == nil) || m.dc != nil && (len(m.dc) != channels || len(m.workLow) != channels*16) || m.lp != nil && (len(m.lp) != channels || len(m.decoded) != channels) {
		return fmt.Errorf("%w: JPEG XR macro residual storage", ErrInvalid)
	}
	if m.flags != nil && len(m.flags) != channels {
		return fmt.Errorf("%w: JPEG XR macro lowpass flag storage", ErrInvalid)
	}
	if m.dc == nil {
		storage := make([]int64, channels*17)
		m.dc, m.workLow = storage[:channels:channels], storage[channels:channels*17:channels*17]
	}
	if m.lp == nil {
		storage := make([][16]int64, channels*2)
		m.lp, m.decoded = storage[:channels:channels], storage[channels:channels*2:channels*2]
	}
	if m.flags == nil {
		m.flags = make([]bool, channels)
	}
	if len(m.maxAbs) != channels {
		m.maxAbs = make([][16]int32, channels)
	}
	return nil
}
