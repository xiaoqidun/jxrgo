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
	"image"
)

// jxrSampleWindow 指定局部样本网格的真实源尺寸与坐标偏移，用于纯填充边距块或局部边距超限时的边缘复制
type jxrSampleWindow struct {
	enabled bool
	width   int
	height  int
	offsetX int
	offsetY int
}

// jxrForwardWindow 指定局部网格的目标宏块、真实图像四边及显式样本窗sample，core为空时执行完整变换，人工邻域边缘不执行图像边缘滤波
type jxrForwardWindow struct {
	core   image.Rectangle
	edges  [4]bool
	sample jxrSampleWindow
}

// jxrWindowCompMeta 保存窗口重叠滤波并发规划期间单分量的边界与条带几何参数
type jxrWindowCompMeta struct {
	view     *jxrComponentView
	needed   image.Rectangle
	edges    [4]bool
	xStart   int
	xEnd     int
	yStart   int
	bands    int
	left0    bool
	left1    bool
	right0   bool
	right1   bool
	chroma   bool
	hasEdges bool
}

// jxrWindowFilterTask 描述窗口重叠滤波统一并发池中的单个条带块、边缘或色度任务
type jxrWindowFilterTask struct {
	compIdx   uint8
	kind      uint8
	bandStart int
	bandEnd   int
}

// newJXRTransformPlane 校验宏块布局并在预算内分配编码侧低通、高通及状态缓冲
// 入参: ctx 已规范化Context, h 图像头, p 平面信息, maxWork 新缓冲内存预算
// 返回: *jxrCoefficients 空变换平面, error 布局、资源或取消错误
func newJXRTransformPlane(ctx context.Context, h *jxrHeader, p *jxrPlane, maxWork uint64) (*jxrCoefficients, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := checkJXRPlaneComponents(p); err != nil {
		return nil, err
	}
	if len(h.columns) < 2 || len(h.rows) < 2 || h.overlap > 2 || h.width == 0 || h.height == 0 || h.width > 1<<32 || h.height > 1<<32 {
		return nil, fmt.Errorf("%w: JPEG XR transform plane layout", ErrInvalid)
	}
	width, height := h.width+uint64(h.left)+uint64(h.right), h.height+uint64(h.top)+uint64(h.bottom)
	if width%16 != 0 || height%16 != 0 || (h.color == 1 || h.color == 2) && (h.width%2 != 0 || h.left%2 != 0 || h.right%2 != 0) || h.color == 1 && (h.height%2 != 0 || h.top%2 != 0 || h.bottom%2 != 0) {
		return nil, fmt.Errorf("%w: JPEG XR transform window alignment", ErrInvalid)
	}
	if width > uint64(^uint(0)>>1) || height > uint64(^uint(0)>>1) {
		return nil, &LimitError{Resource: "JPEG XR transform extent", Limit: uint64(^uint(0) >> 1), Required: max(width, height)}
	}
	for index, edges := range [][]uint32{h.columns, h.rows} {
		extent := width / 16
		if index == 1 {
			extent = height / 16
		}
		if edges[0] != 0 || uint64(edges[len(edges)-1]) != extent || len(edges) > 4097 {
			return nil, fmt.Errorf("%w: JPEG XR transform tile extent", ErrInvalid)
		}
		for at := 1; at < len(edges); at++ {
			if edges[at] <= edges[at-1] {
				return nil, fmt.Errorf("%w: JPEG XR transform tile order", ErrInvalid)
			}
		}
	}
	if (p.color == 1 || p.color == 2) && h.overlap == 2 {
		if width < 32 {
			return nil, fmt.Errorf("%w: JPEG XR transform chroma overlap width", ErrInvalid)
		}
		if h.hardTiles {
			for at := 1; at < len(h.columns); at++ {
				if h.columns[at]-h.columns[at-1] < 2 {
					return nil, fmt.Errorf("%w: JPEG XR transform chroma tile width", ErrInvalid)
				}
			}
		}
	}
	count := width / 16 * (height / 16)
	stride := uint64(p.channels)*272*4 + 6
	metadata := uint64(512) + uint64(p.channels)*512
	if metadata > maxWork || count > (maxWork-metadata)/stride || count > uint64(^uint(0)>>1)/(uint64(p.channels)*256*4) {
		return nil, &LimitError{Resource: "JPEG XR transform working storage", Limit: maxWork, Required: jxrSaturatedAdd(metadata, jxrSaturatedMul(count, stride))}
	}
	var plane jxrCoefficients
	if p.color != 1 && p.color != 2 {
		plane = newPooledJXRCoefficientsRawHigh(p, int(count), h.longWord)
	} else {
		plane = newPooledJXRCoefficients(p, int(count), h.longWord)
	}
	if err := ctx.Err(); err != nil {
		plane.release()
		return nil, err
	}
	return &plane, nil
}

// jxrForwardFirstBlocksFallback 在正向首级批处理触发安全边界回退时逐块执行三十二位快路或六十四位精确范围校验
// 入参: high 源与目标连续高通切片, low 接收块直流的连续低通切片, count 块数, longWord 是否使用三十二位范围
// 返回: error 数值范围错误
func jxrForwardFirstBlocksFallback(high, low []int32, count int, longWord bool) error {
	for b := range count {
		src := high[b*16 : b*16+16]
		block := (*[16]int32)(src)
		if jxrSafeBlock16Int32(block, longWord) {
			jxrForward4Int32(block)
			low[b] = block[0]
			block[0] = 0
			continue
		}
		values := [16]int64{
			int64(src[0]), int64(src[1]), int64(src[2]), int64(src[3]),
			int64(src[4]), int64(src[5]), int64(src[6]), int64(src[7]),
			int64(src[8]), int64(src[9]), int64(src[10]), int64(src[11]),
			int64(src[12]), int64(src[13]), int64(src[14]), int64(src[15]),
		}
		if err := checkJXRWords(values[:], longWord); err != nil {
			return err
		}
		check := newJXRArithmetic(longWord)
		jxrForward4(&values, &check)
		if err := check.error(); err != nil {
			return err
		}
		low[b] = int32(values[0])
		src[0] = 0
		for j := 1; j < 16; j++ {
			src[j] = int32(values[j])
		}
	}
	return nil
}

// jxrForwardSecondBlock 原地执行单个通道块的二级低通正变换，安全范围内走三十二位快路，超界回退六十四位精确校验路径
// 入参: src 长度十六的低通切片, index 通道下标, color 内部颜色格式, scaled 是否存在色度缩放, longWord 是否使用三十二位范围
// 返回: error 数值范围错误
func jxrForwardSecondBlock(src []int32, index int, color uint8, scaled, longWord bool) error {
	count := 16
	if index != 0 && color == 1 {
		count = 4
	} else if index != 0 && color == 2 {
		count = 8
	}
	if count == 4 {
		v0, v1, v2, v3 := src[0], src[1], src[2], src[3]
		if jxrSafeValues4Int32(v0, v1, v2, v3, longWord) {
			if index != 0 && scaled {
				v0, v1, v2, v3 = v0>>1, v1>>1, v2>>1, v3>>1
			}
			v0, v1, v2, v3 = jxrT2x2FastInt32(v0, v2, v1, v3, 0)
			src[0], src[1], src[2], src[3] = v0, v1, v2, v3
			return nil
		}
	} else if count == 8 {
		block8 := (*[8]int32)(src)
		if jxrSafeBlock8Int32(block8, longWord) {
			if index != 0 && scaled {
				for j := range 8 {
					block8[j] >>= 1
				}
			}
			block8[4], block8[6], block8[5], block8[7] = jxrT2x2FastInt32(block8[4], block8[5], block8[6], block8[7], 0)
			block8[0], block8[1], block8[2], block8[3] = jxrT2x2FastInt32(block8[0], block8[2], block8[1], block8[3], 0)
			block8[0], block8[4] = jxrForward2FastInt32(block8[0], block8[4])
			return nil
		}
	} else {
		block := (*[16]int32)(src)
		if jxrSafeBlock16Int32(block, longWord) {
			if index != 0 && scaled {
				for j := range 16 {
					block[j] >>= 1
				}
			}
			jxrForward4Int32(block)
			return nil
		}
	}
	var values [16]int64
	for j := range count {
		values[j] = int64(src[j])
	}
	if err := checkJXRWords(values[:count], longWord); err != nil {
		return err
	}
	if index != 0 && scaled {
		for j := range count {
			values[j] >>= 1
		}
	}
	check := newJXRArithmetic(longWord)
	if count == 4 {
		values[1], values[2] = values[2], values[1]
		values[0], values[1], values[2], values[3] = jxrT2x2(values[0], values[1], values[2], values[3], 0, &check)
	} else if count == 8 {
		values[5], values[6] = values[6], values[5]
		values[4], values[6], values[5], values[7] = jxrT2x2(values[4], values[6], values[5], values[7], 0, &check)
		values[1], values[2] = values[2], values[1]
		values[0], values[1], values[2], values[3] = jxrT2x2(values[0], values[1], values[2], values[3], 0, &check)
		values[0], values[4] = jxrForward2(values[0], values[4], &check)
	} else {
		jxrForward4(&values, &check)
	}
	if err := check.error(); err != nil {
		return err
	}
	for j := range count {
		src[j] = int32(values[j])
	}
	return nil
}

// jxrChromaWeights 返回指定色度采样相位对应的双点线性加权系数，权重之和恒为四
// 入参: phase 标准色度采样相位编码（0至4或7）
// 返回: [2]int64 偶位置与奇位置权重
func jxrChromaWeights(phase uint8) [2]int64 {
	switch phase {
	case 0:
		return [2]int64{4, 0}
	case 1:
		return [2]int64{3, 1}
	case 3:
		return [2]int64{1, 3}
	case 4:
		return [2]int64{0, 4}
	default:
		return [2]int64{2, 2}
	}
}

// jxrInputSamples 按原生位模式选择整数、浮点或共享指数预处理，不执行颜色变换
// 入参: h 图像头, p 目标平面, bits 原生位模式, values 样本缓冲, alpha 是否为透明度, exact 是否要求输入精确恢复
// 返回: int 输入分量数, error 格式、精度或数值范围错误
func jxrInputSamples(h *jxrHeader, p *jxrPlane, bits []uint32, values []int64, alpha, exact bool) (int, error) {
	if h.depth == 4 || h.depth == 7 {
		return jxrFloatInput(h, p, bits, values, alpha, exact)
	}
	if h.color == 8 && !alpha {
		return jxrRGBEInput(h, p, bits, values, exact)
	}
	return jxrIntegerInput(h, p, bits, values, alpha, exact)
}

// jxrForwardColor 执行输出颜色转换的可逆正向运算，不处理偏置、数值缩放或色度抽样
// 入参: h 图像头, p 目标平面, values 已去偏置及预缩放的颜色分量，原地替换, alpha 是否为透明度平面
// 返回: int 目标分量数, error 颜色、分量或数值范围错误
func jxrForwardColor(h *jxrHeader, p *jxrPlane, values []int64, alpha bool) (int, error) {
	color := h.color
	if alpha {
		color = 0
	}
	if !jxrPlaneColorAllowed(color, h.depth, p.color) || p.channels < 1 || p.channels > rasterMaxComponents {
		return 0, fmt.Errorf("%w: JPEG XR forward color combination", ErrInvalid)
	}
	count := p.channels
	switch color {
	case 0:
		count = 1
	case 1, 2, 3, 7, 8:
		count = 3
	case 4, 5:
		count = 4
	}
	internal := p.channels
	switch p.color {
	case 0:
		internal = 1
	case 1, 2, 3:
		internal = 3
	case 4:
		internal = 4
	}
	if p.channels != internal || len(values) < count {
		return 0, fmt.Errorf("%w: JPEG XR forward component count", ErrInvalid)
	}
	if err := checkJXRWords(values[:count], true); err != nil {
		return 0, err
	}
	check := newJXRArithmetic(true)
	switch color {
	case 0, 1, 2, 6:
	case 3:
		if p.color == 0 && (values[1] != 0 || values[2] != 0) {
			return 0, fmt.Errorf("%w: nonzero chroma for reversible grayscale input", ErrUnsupported)
		}
	case 4:
		v := check.value(values[0] - values[2])
		u := check.value(values[0] - values[1] - (v >> 1))
		y := check.value(values[3] - values[1] - (u >> 1))
		k := check.value(values[3] - (y >> 1))
		values[0], values[1], values[2], values[3] = y, u, v, k
	case 5:
		values[0], values[1], values[2], values[3] = values[3], values[0], values[1], values[2]
	case 7, 8:
		if p.color == 0 {
			if values[0] != values[1] || values[0] != values[2] {
				return 0, fmt.Errorf("%w: unequal RGB for reversible grayscale input", ErrUnsupported)
			}
			break
		}
		if !h.redBlue && (h.depth == 8 || h.depth == 9 || h.depth == 10) {
			values[0], values[2] = values[2], values[0]
		}
		v := check.value(values[2] - values[0])
		t := check.value(values[0] - values[1] + ((v + 1) >> 1))
		y := check.value(values[1] + (t >> 1))
		values[0], values[1], values[2] = y, check.value(-t), v
	}
	if err := check.error(); err != nil {
		return 0, err
	}
	return internal, nil
}

// jxrFloat32InputFastSample 将单个常规三十二位浮点位模式快速转换为编码整数，遇次正规、非有限或需舍入时回退标准函数
// 入参: bits 单精度浮点位模式, mantissa 尾数长度, bias 指数偏置, maximum 编码最大幅值, exact 是否精确恢复
// 返回: int64 编码整数值, error 精度或范围错误
func jxrFloat32InputFastSample(bits uint32, mantissa, bias uint8, maximum int64, exact bool) (int64, error) {
	if bits == 0 {
		return 0, nil
	}
	negative := bits>>31 != 0
	absBits := bits & 0x7fffffff
	if absBits == 0 {
		if exact {
			return 0, fmt.Errorf("%w: JPEG XR negative floating zero", ErrUnsupported)
		}
		return 0, nil
	}
	exp := int32(absBits >> 23)
	if exp >= 1 && exp <= 254 {
		e := exp + int32(bias) - 127
		frac := int32(absBits & 0x7fffff)
		drop := uint32(23 - mantissa)
		if e >= 1 {
			if drop == 0 || (frac&((int32(1)<<drop)-1)) == 0 {
				v := int64(e)<<mantissa | int64(uint32(frac)>>drop)
				if v <= maximum {
					if negative {
						return -v, nil
					}
					return v, nil
				}
			}
		} else if 1-e <= int32(mantissa) {
			shift := uint32(1-e) + drop
			if shift < 24 {
				full := frac | (1 << 23)
				if (full & ((int32(1) << shift) - 1)) == 0 {
					v := int64(uint32(full) >> shift)
					if v > 0 && v <= maximum {
						if negative {
							return -v, nil
						}
						return v, nil
					}
				}
			}
		}
	}
	return jxrFloatInputBits(bits, 7, mantissa, bias, exact)
}

// forward 将已填充的完整样本网格转换为两级系数，不执行预测、量化或熵编码
// 入参: ctx 已规范化Context, h 图像头
// 返回: error 变换、资源或取消错误
func (c *jxrCoefficients) forward(ctx context.Context, h *jxrHeader) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if h.overlap != 0 {
		if err := c.filterGrid(ctx, h, true, true); err != nil {
			return err
		}
	}
	if err := c.forwardFirst(ctx, h); err != nil {
		return err
	}
	if h.overlap == 2 {
		if err := c.filterGrid(ctx, h, false, true); err != nil {
			return err
		}
	}
	return c.forwardSecond(ctx, h)
}

// forwardFirst 对每个四乘四样本块执行正变换，将块直流值归入宏块低通网格
// 入参: ctx Context, h 图像头
// 返回: error 数值范围或取消错误
func (c *jxrCoefficients) forwardFirst(ctx context.Context, h *jxrHeader) error {
	return c.forwardFirstRegion(ctx, h, image.Rect(0, 0, int(h.columns[len(h.columns)-1]), int(h.rows[len(h.rows)-1])))
}

// forwardFirstRegion 只变换已预滤波的宏块矩形，不对邻域人工边缘计算无关变换
// 入参: ctx Context, h 已校验布局, region 宏块坐标矩形
// 返回: error 数值范围或取消错误
func (c *jxrCoefficients) forwardFirstRegion(ctx context.Context, h *jxrHeader, region image.Rectangle) error {
	total := region.Dx() * region.Dy()
	if c.workers > 1 && total >= 64 {
		workers, chunkSize, tasks := jxrMacroChunkPlan(total, 32, c.workers)
		if workers > 1 {
			return runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
				start := task * chunkSize
				return c.forwardFirstRange(runCtx, h, region, start, min(start+chunkSize, total))
			})
		}
	}
	return c.forwardFirstRange(ctx, h, region, 0, total)
}

// forwardFirstRange 对矩形内指定宏块区间执行首级四乘四正变换，优先通过SIMD原地批处理消除六十四位拷贝
// 入参: ctx Context, h 已校验布局, region 宏块坐标矩形, start 起始位置, end 结束位置
// 返回: error 数值范围或取消错误
func (c *jxrCoefficients) forwardFirstRange(ctx context.Context, h *jxrHeader, region image.Rectangle, start, end int) error {
	columns := int(h.columns[len(h.columns)-1])
	width := region.Dx()
	longWord := h.longWord
	channels := c.plane.channels
	color := c.plane.color
	noCancel := ctx == context.Background() || ctx == context.TODO()
	for position := start; position < end; position++ {
		if !noCancel && (position-start)&63 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		at := (region.Min.Y+position/width)*columns + region.Min.X + position%width
		low, high := c.lowMacro(at), c.highMacro(at)
		for index := 0; index < channels; index++ {
			if index == 1 && color == 1 && channels >= 3 {
				if !jxrForward4Batch4x2Int32(high[256:320], high[256:320], low[16:20], high[512:576], high[512:576], low[32:36], longWord) {
					if err := jxrForwardFirstBlocksFallback(high[256:], low[16:], 4, longWord); err != nil {
						return err
					}
					if err := jxrForwardFirstBlocksFallback(high[512:], low[32:], 4, longWord); err != nil {
						return err
					}
				}
				index++
				continue
			}
			blocks := 16
			if index != 0 && color == 1 {
				blocks = 4
			} else if index != 0 && color == 2 {
				blocks = 8
			}
			lowBase := index * 16
			highBase := index * 256
			block := 0
			if jxrUseAVX2 {
				for ; block+8 <= blocks; block += 8 {
					offset := highBase + block*16
					if !jxrForward4Batch8Int32(high[offset:offset+128], high[offset:offset+128], low[lowBase+block:lowBase+block+8], longWord) {
						if err := jxrForwardFirstBlocksFallback(high[offset:], low[lowBase+block:], 8, longWord); err != nil {
							return err
						}
					}
				}
			}
			for ; block+4 <= blocks; block += 4 {
				offset := highBase + block*16
				if !jxrForward4Batch4Int32(high[offset:offset+64], high[offset:offset+64], low[lowBase+block:lowBase+block+4], longWord) {
					if err := jxrForwardFirstBlocksFallback(high[offset:], low[lowBase+block:], 4, longWord); err != nil {
						return err
					}
				}
			}
		}
	}
	return ctx.Err()
}

// forwardSecond 对宏块低通网格执行正变换，按标准色度编码布局组织系数
// 入参: ctx Context, h 图像头
// 返回: error 数值范围或取消错误
func (c *jxrCoefficients) forwardSecond(ctx context.Context, h *jxrHeader) error {
	return c.forwardSecondRegion(ctx, h, image.Rect(0, 0, int(h.columns[len(h.columns)-1]), int(h.rows[len(h.rows)-1])))
}

// forwardSecondRegion 只变换输出所需的宏块低通值，仍执行全部标准字长检查
// 入参: ctx Context, h 已校验布局, region 宏块坐标矩形
// 返回: error 数值范围或取消错误
func (c *jxrCoefficients) forwardSecondRegion(ctx context.Context, h *jxrHeader, region image.Rectangle) error {
	total := region.Dx() * region.Dy()
	if c.workers > 1 && total >= 64 {
		workers, chunkSize, tasks := jxrMacroChunkPlan(total, 32, c.workers)
		if workers > 1 {
			return runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
				start := task * chunkSize
				return c.forwardSecondRange(runCtx, h, region, start, min(start+chunkSize, total))
			})
		}
	}
	return c.forwardSecondRange(ctx, h, region, 0, total)
}

// forwardSecondRange 对矩形内指定宏块区间执行二级低通正变换，连续安全块聚合为4/8块SIMD批处理并节流检查取消
// 入参: ctx Context, h 已校验布局, region 宏块坐标矩形, start 起始位置, end 结束位置
// 返回: error 数值范围或取消错误
func (c *jxrCoefficients) forwardSecondRange(ctx context.Context, h *jxrHeader, region image.Rectangle, start, end int) error {
	columns := int(h.columns[len(h.columns)-1])
	width := region.Dx()
	longWord := h.longWord
	channels := c.plane.channels
	color := c.plane.color
	scaled := c.plane.scaled
	noCancel := ctx == context.Background() || ctx == context.TODO()
	if color != 1 && color != 2 && region.Min.X == 0 && width == columns && (jxrUseAVX2 || jxrUseNEON) {
		baseMB := region.Min.Y * columns
		needScale := scaled && channels > 1
		var scratch [128]int32
		for segStart := start; segStart < end; segStart += 64 {
			if !noCancel {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			segEnd := min(segStart+64, end)
			totalBlocks := (segEnd - segStart) * channels
			segLow := c.low[(baseMB+segStart)*channels*16 : (baseMB+segEnd)*channels*16]
			b := 0
			if jxrUseAVX2 {
				for ; b+8 <= totalBlocks; b += 8 {
					chunk := segLow[b*16 : b*16+128]
					if !needScale {
						if jxrForward4Batch8Int32(chunk, chunk, nil, longWord) {
							continue
						}
					} else {
						for k := range 8 {
							blk := (*[16]int32)(chunk[k*16 : k*16+16])
							dst := (*[16]int32)(scratch[k*16 : k*16+16])
							if (b+k)%channels != 0 {
								for j := range 16 {
									dst[j] = blk[j] >> 1
								}
							} else {
								*dst = *blk
							}
						}
						if jxrForward4Batch8Int32(chunk, scratch[:], nil, longWord) {
							continue
						}
					}
					for k := range 8 {
						if err := jxrForwardSecondBlock(chunk[k*16:k*16+16], (b+k)%channels, color, scaled, longWord); err != nil {
							return err
						}
					}
				}
			} else if jxrUseNEON {
				for ; b+4 <= totalBlocks; b += 4 {
					chunk := segLow[b*16 : b*16+64]
					if !needScale {
						if jxrForward4Batch4Int32(chunk, chunk, nil, longWord) {
							continue
						}
					} else {
						for k := range 4 {
							blk := (*[16]int32)(chunk[k*16 : k*16+16])
							dst := (*[16]int32)(scratch[k*16 : k*16+16])
							if (b+k)%channels != 0 {
								for j := range 16 {
									dst[j] = blk[j] >> 1
								}
							} else {
								*dst = *blk
							}
						}
						if jxrForward4Batch4Int32(chunk, scratch[:64], nil, longWord) {
							continue
						}
					}
					for k := range 4 {
						if err := jxrForwardSecondBlock(chunk[k*16:k*16+16], (b+k)%channels, color, scaled, longWord); err != nil {
							return err
						}
					}
				}
			}
			for ; b < totalBlocks; b++ {
				if err := jxrForwardSecondBlock(segLow[b*16:b*16+16], b%channels, color, scaled, longWord); err != nil {
					return err
				}
			}
		}
		return ctx.Err()
	}
	for position := start; position < end; position++ {
		if !noCancel && (position-start)&63 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		at := (region.Min.Y+position/width)*columns + region.Min.X + position%width
		low := c.lowMacro(at)
		for index := range channels {
			if err := jxrForwardSecondBlock(low[index*16:index*16+16], index, color, scaled, longWord); err != nil {
				return err
			}
		}
	}
	return ctx.Err()
}

// loadSamplesWindow 按图像头或显式样本窗将原生图像反映射到编码网格并以边缘样本填充窗口外区域
// 入参: ctx 已规范化Context, raster 原生图像, h 图像头, alpha 是否加载独立透明度, exact 是否要求输入精确恢复, sample 可选显式样本窗
// 返回: error 格式、采样、数值或取消错误
func (c *jxrCoefficients) loadSamplesWindow(ctx context.Context, raster *Raster, h *jxrHeader, alpha, exact bool, sample jxrSampleWindow) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if raster == nil || h == nil || c == nil || len(raster.info.Components) == 0 || h.transform > 7 {
		return fmt.Errorf("%w: JPEG XR source image", ErrInvalid)
	}
	cw, ch, offX, offY := int(h.width), int(h.height), int(h.left), int(h.top)
	if sample.enabled {
		cw, ch, offX, offY = sample.width, sample.height, sample.offsetX, sample.offsetY
	}
	if cw <= 0 || ch <= 0 {
		return fmt.Errorf("%w: JPEG XR source dimensions", ErrInvalid)
	}
	width, height := cw, ch
	if h.transform&4 != 0 {
		width, height = height, width
	}
	if raster.Bounds() != image.Rect(0, 0, width, height) {
		return fmt.Errorf("%w: JPEG XR source dimensions", ErrInvalid)
	}
	format, err := rasterPixelFormat(raster.info)
	if err != nil {
		return err
	}
	if format.depth != h.depth || !alpha && format.color != h.color || alpha && (!raster.info.Alpha || c.plane.color != 0) {
		return fmt.Errorf("%w: JPEG XR source pixel format", ErrInvalid)
	}
	count := raster.info.Channels
	base := 0
	if alpha {
		count, base = 1, raster.info.Channels
	}
	downsample := !alpha && (c.plane.color == 1 || c.plane.color == 2) && (format.color == 3 || format.color == 7)
	if !alpha && !downsample && ((c.plane.color == 1 || c.plane.color == 2) && format.color != c.plane.color || (format.color == 1 || format.color == 2) && format.color != c.plane.color) {
		return fmt.Errorf("%w: explicit JPEG XR source chroma resampling required", ErrUnsupported)
	}
	if downsample && exact {
		return fmt.Errorf("%w: chroma downsampling requires lossy encoding", ErrUnsupported)
	}
	var componentStorage [4]Component
	components := componentStorage[:]
	if count > len(components) {
		components = make([]Component, count)
	} else {
		components = components[:count]
	}
	sourcePlane := c.plane
	if downsample {
		sourcePlane.color, sourcePlane.chromaX, sourcePlane.chromaY = format.color, 0, 0
	}
	source := jxrRasterSource{container: jxrContainer{width: uint64(cw), height: uint64(ch), transform: uint32(h.transform), format: format}, primary: jxrStream{primary: sourcePlane}}
	for index := range components {
		components[index], err = raster.component(base + index)
		if err != nil {
			return err
		}
		expected := source.componentInfo(base + index)
		actual := components[index].info
		if actual.Bounds != expected.Bounds || actual.XStep != expected.XStep || actual.YStep != expected.YStep {
			return fmt.Errorf("%w: JPEG XR source sampling grid", ErrInvalid)
		}
		if !alpha && !downsample && index > 0 && (c.plane.color == 1 || c.plane.color == 2) {
			if actual.XPositionKnown != expected.XPositionKnown || actual.YPositionKnown != expected.YPositionKnown || actual.XPositionKnown && actual.XOffset != expected.XOffset || actual.YPositionKnown && actual.YOffset != expected.YOffset {
				return fmt.Errorf("%w: JPEG XR source chroma centering", ErrInvalid)
			}
		}
	}
	var viewStorage [4]jxrComponentView
	views := c.componentViewsStorage(h, true, viewStorage[:])
	if downsample {
		return c.loadDownsampledSamples(ctx, h, components, views, cw, ch, offX, offY)
	}
	if !alpha && (c.plane.color == 1 || c.plane.color == 2) {
		color, _, bias, precision, shift, scale, err := jxrIntegerInputConfig(h, &c.plane, false)
		if err != nil {
			return err
		}
		for index, component := range components {
			view := &views[index]
			sx, sy := 1, 1
			if index > 0 {
				sx = 2
				if c.plane.color == 1 {
					sy = 2
				}
			}
			if offX%sx != 0 || offY%sy != 0 {
				return fmt.Errorf("%w: JPEG XR source chroma offset alignment", ErrInvalid)
			}
			compW, compH, compOffX, compOffY := cw/sx, ch/sy, offX/sx, offY/sy
			for y := range view.height {
				if err := ctx.Err(); err != nil {
					return err
				}
				py := min(max(y-compOffY, 0), compH-1)
				for x := range view.width {
					if x&1023 == 0 {
						if err := ctx.Err(); err != nil {
							return err
						}
					}
					px := min(max(x-compOffX, 0), compW-1)
					dx, dy := jxrRasterPosition(px, py, compW, compH, h.transform)
					sampleBits, err := component.sampleBitsAt(dx, dy)
					if err != nil {
						return err
					}
					value, err := jxrIntegerInputSample(h, color, bias, precision, shift, scale, index, sampleBits, exact)
					if err != nil {
						return err
					}
					view.set(x, y, value)
				}
			}
		}
		return ctx.Err()
	}
	mbRows := views[0].height / 16
	if c.workers > 1 && mbRows >= 8 && views[0].height%16 == 0 && views[0].width*views[0].height >= 16384 {
		workers, chunkRows, tasks := jxrMacroChunkPlan(mbRows, 4, c.workers)
		if workers > 1 {
			sharedComponents := make([]Component, len(components))
			copy(sharedComponents, components)
			sharedViews := make([]jxrComponentView, len(views))
			copy(sharedViews, views)
			return c.loadFullSamplesParallel(ctx, h, sharedComponents, sharedViews, alpha, exact, cw, ch, offX, offY, workers, chunkRows, tasks)
		}
	}
	var bitStorage [4]uint32
	var valueStorage [4]int64
	bits, values := bitStorage[:], valueStorage[:]
	if count > len(bits) {
		bits, values = make([]uint32, count), make([]int64, count)
	} else {
		bits, values = bits[:count], values[:count]
	}
	return c.loadFullSamplesRange(ctx, h, components, views, alpha, exact, cw, ch, offX, offY, 0, views[0].height, bits, values)
}

// loadDownsampledSamples 对全采样RGB或YCC444源执行正向色彩变换并按声明相位加权下采样到YUV422或YUV420视图
// 入参: ctx 已规范化Context, h 图像头, components 全采样源分量, views 目标编码视图, cw 源编码宽, ch 源编码高, offX 水平偏移, offY 垂直偏移
// 返回: error 采样、数值或取消错误
func (c *jxrCoefficients) loadDownsampledSamples(ctx context.Context, h *jxrHeader, components []Component, views []jxrComponentView, cw, ch, offX, offY int) error {
	color, _, bias, precision, shift, scale, err := jxrIntegerInputConfig(h, &c.plane, false)
	if err != nil {
		return err
	}
	sy := 1
	if c.plane.color == 1 {
		sy = 2
	}
	wx := jxrChromaWeights(c.plane.chromaX)
	wy := [2]int64{1, 0}
	if sy == 2 {
		wy = jxrChromaWeights(c.plane.chromaY)
	}
	mbRows := views[0].height / 16
	if c.workers > 1 && mbRows >= 8 && views[0].height%16 == 0 && views[0].width*views[0].height >= 16384 {
		workers, chunkRows, tasks := jxrMacroChunkPlan(mbRows, 4, c.workers)
		if workers > 1 {
			sharedComponents := make([]Component, len(components))
			copy(sharedComponents, components)
			sharedViews := make([]jxrComponentView, len(views))
			copy(sharedViews, views)
			rowsPerMB := 16 / sy
			return runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
				startCY := task * chunkRows * rowsPerMB
				endCY := min((task+1)*chunkRows*rowsPerMB, sharedViews[1].height)
				return c.loadDownsampledSamplesRange(runCtx, h, sharedComponents, sharedViews, color, bias, precision, shift, scale, sy, wx, wy, cw, ch, offX, offY, startCY, endCY)
			})
		}
	}
	return c.loadDownsampledSamplesRange(ctx, h, components, views, color, bias, precision, shift, scale, sy, wx, wy, cw, ch, offX, offY, 0, views[1].height)
}

// loadDownsampledSamplesRange 对指定色度行范围执行正向色彩变换与相位加权下采样，优先走无符号快路径
// 入参: ctx Context, h 图像头, components 源分量视图, views 目标视图, color 有效颜色模式, bias 偏置, precision 位深, shift 移位, scale 预缩放, sy 纵向步长, wx,wy 加权系数, cw,ch 源尺寸, offX,offY 偏移, startCY,endCY 色度行范围
// 返回: error 采样、数值或取消错误
func (c *jxrCoefficients) loadDownsampledSamplesRange(ctx context.Context, h *jxrHeader, components []Component, views []jxrComponentView, color uint8, bias int64, precision, shift, scale uint8, sy int, wx, wy [2]int64, cw, ch, offX, offY, startCY, endCY int) error {
	if done, err := c.loadDownsampledUnsignedFast(ctx, h, components, views, bias, scale, sy, wx, wy, cw, ch, offX, offY, startCY, endCY); err != nil || done {
		return err
	}
	var rowValues [3]int64
	for cy := startCY; cy < endCY; cy++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		yBase := cy * sy
		for cx := range views[1].width {
			if cx&511 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			xBase := cx * 2
			var sumU, sumV int64
			for dy := range sy {
				y := yBase + dy
				py := min(max(y-offY, 0), ch-1)
				for dx := range 2 {
					x := xBase + dx
					px := min(max(x-offX, 0), cw-1)
					rx, ry := jxrRasterPosition(px, py, cw, ch, h.transform)
					for index := range 3 {
						bits, err := components[index].sampleBitsAt(rx, ry)
						if err != nil {
							return err
						}
						value, err := jxrIntegerInputSample(h, color, bias, precision, shift, scale, index, bits, false)
						if err != nil {
							return err
						}
						rowValues[index] = value
					}
					if actual, err := jxrForwardColor(h, &c.plane, rowValues[:], false); err != nil || actual != 3 {
						if err != nil {
							return err
						}
						return fmt.Errorf("%w: JPEG XR downsampled component count", ErrInvalid)
					}
					views[0].set(x, y, rowValues[0])
					w := wy[dy] * wx[dx]
					sumU += w * rowValues[1]
					sumV += w * rowValues[2]
				}
			}
			if sy == 2 {
				views[1].set(cx, cy, (sumU+8)>>4)
				views[2].set(cx, cy, (sumV+8)>>4)
			} else {
				views[1].set(cx, cy, (sumU+2)>>2)
				views[2].set(cx, cy, (sumV+2)>>2)
			}
		}
	}
	return ctx.Err()
}

// loadDownsampledUnsignedFast 对无旋转八位或无移位十六位无符号RGB或YCC444源执行四像素连续块正向色度下采样
// 入参: ctx Context, h 图像头, components 源分量视图, views 目标视图, bias 偏置, scale 预缩放, sy 纵向步长, wx,wy 加权系数, cw,ch 源尺寸, offX,offY 偏移, startCY,endCY 色度行范围
// 返回: bool 是否已由快路径完成, error 数值或取消错误
func (c *jxrCoefficients) loadDownsampledUnsignedFast(ctx context.Context, h *jxrHeader, components []Component, views []jxrComponentView, bias int64, scale uint8, sy int, wx, wy [2]int64, cw, ch, offX, offY, startCY, endCY int) (bool, error) {
	if h.transform != 0 || (h.depth != 1 && (h.depth != 2 || c.plane.shift != 0)) || (h.color != 7 && h.color != 3) || len(components) != 3 || len(views) != 3 {
		return false, nil
	}
	v0, v1, v2 := &views[0], &views[1], &views[2]
	if len(v0.data) == 0 || len(v1.data) != len(v0.data) || len(v2.data) != len(v0.data) || &v1.data[0] != &v0.data[0] || &v2.data[0] != &v0.data[0] {
		return false, nil
	}
	if v0.xShift != 4 || v0.yShift != 4 || v0.micro != 4 || v1.xShift != 3 || v1.micro != 4 || v2.xShift != 3 || v2.micro != 4 || v1.yShift != v2.yShift || v0.offset != 0 || v1.offset != 256 || v2.offset != 512 || v1.stride != v0.stride || v2.stride != v0.stride || v1.columns != v0.columns || v2.columns != v0.columns || v0.width != v1.width*2 || v0.height != v1.height*sy {
		return false, nil
	}
	var srcVals [3][]uint16
	var srcStrides, srcOffsets [3]int
	planar := true
	for i := range 3 {
		comp := components[i]
		if comp.source == nil || comp.source.words != nil || comp.source.bounds != image.Rect(0, 0, cw, ch) {
			return false, nil
		}
		st := comp.source.channels
		if comp.source.alpha {
			st++
		}
		if st < 1 || comp.index < 0 || comp.index >= st || len(comp.source.values) < cw*ch*st {
			return false, nil
		}
		srcVals[i], srcStrides[i], srcOffsets[i] = comp.source.values, st, comp.index
		if st != 1 || comp.index != 0 {
			planar = false
		}
	}
	data := v0.data
	vStride, vCols := v0.stride, v0.columns
	cYShift, cYMask := v1.yShift, int(v1.masks>>4)
	cWidth := v1.width
	mask8 := uint16(0)
	if h.depth == 1 {
		mask8 = ^uint16(255)
	}
	biasScaled := bias << scale
	isRGB := h.color == 7
	s0All, s1All, s2All := srcVals[0], srcVals[1], srcVals[2]
	st0, st1, st2 := srcStrides[0], srcStrides[1], srcStrides[2]
	o0, o1, o2 := srcOffsets[0], srcOffsets[1], srcOffsets[2]
	wx0, wx1 := wx[0], wx[1]
	wy0, wy1 := wy[0], wy[1]
	w00, w01, w10, w11 := wy0*wx0, wy0*wx1, wy1*wx0, wy1*wx1
	for cy := startCY; cy < endCY; cy++ {
		if err := ctx.Err(); err != nil {
			return true, err
		}
		yBase := cy * sy
		py0 := min(max(yBase-offY, 0), ch-1)
		yRow0 := (yBase>>4)*vCols*vStride + (yBase&12)<<4 + (yBase&3)<<2
		cRow := (cy>>cYShift)*vCols*vStride + (cy&cYMask&^3)<<3 + (cy&3)<<2
		r0a := s0All[py0*cw*st0+o0:]
		r1a := s1All[py0*cw*st1+o1:]
		r2a := s2All[py0*cw*st2+o2:]
		var yRow1 int
		var r0b, r1b, r2b []uint16
		if sy == 2 {
			py1 := min(max(yBase+1-offY, 0), ch-1)
			yRow1 = ((yBase+1)>>4)*vCols*vStride + ((yBase+1)&12)<<4 + ((yBase+1)&3)<<2
			r0b = s0All[py1*cw*st0+o0:]
			r1b = s1All[py1*cw*st1+o1:]
			r2b = s2All[py1*cw*st2+o2:]
		}
		for cx := 0; cx < cWidth; {
			if cx&511 == 0 {
				if err := ctx.Err(); err != nil {
					return true, err
				}
			}
			xBase := cx * 2
			if cx&1 == 0 && cx+2 <= cWidth && xBase >= offX && xBase+4 <= offX+cw {
				px := xBase - offX
				yIdx0 := yRow0 + (xBase>>4)*vStride + (xBase&12)<<2
				cIdx := cRow + (cx>>3)*vStride + (cx&4)<<2 + (cx & 3)
				dy0 := data[yIdx0 : yIdx0+4]
				var a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3 uint16
				if planar {
					pa, pb, pc := r0a[px:px+4], r1a[px:px+4], r2a[px:px+4]
					a0, a1, a2, a3 = pa[0], pa[1], pa[2], pa[3]
					b0, b1, b2, b3 = pb[0], pb[1], pb[2], pb[3]
					c0, c1, c2, c3 = pc[0], pc[1], pc[2], pc[3]
				} else {
					p0, p1, p2 := px*st0, px*st1, px*st2
					a0, a1, a2, a3 = r0a[p0], r0a[p0+st0], r0a[p0+st0*2], r0a[p0+st0*3]
					b0, b1, b2, b3 = r1a[p1], r1a[p1+st1], r1a[p1+st1*2], r1a[p1+st1*3]
					c0, c1, c2, c3 = r2a[p2], r2a[p2+st2], r2a[p2+st2*2], r2a[p2+st2*3]
				}
				if (a0|a1|a2|a3|b0|b1|b2|b3|c0|c1|c2|c3)&mask8 != 0 {
					return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
				}
				var u0, v0s, u1, v1s, u2, v2s, u3, v3s int64
				if isRGB {
					v0s = (int64(c0) - int64(a0)) << scale
					t0 := ((int64(a0) - int64(b0)) << scale) + ((v0s + 1) >> 1)
					dy0[0] = int32((int64(b0) << scale) - biasScaled + (t0 >> 1))
					u0 = -t0
					v1s = (int64(c1) - int64(a1)) << scale
					t1 := ((int64(a1) - int64(b1)) << scale) + ((v1s + 1) >> 1)
					dy0[1] = int32((int64(b1) << scale) - biasScaled + (t1 >> 1))
					u1 = -t1
					v2s = (int64(c2) - int64(a2)) << scale
					t2 := ((int64(a2) - int64(b2)) << scale) + ((v2s + 1) >> 1)
					dy0[2] = int32((int64(b2) << scale) - biasScaled + (t2 >> 1))
					u2 = -t2
					v3s = (int64(c3) - int64(a3)) << scale
					t3 := ((int64(a3) - int64(b3)) << scale) + ((v3s + 1) >> 1)
					dy0[3] = int32((int64(b3) << scale) - biasScaled + (t3 >> 1))
					u3 = -t3
				} else {
					dy0[0], u0, v0s = int32((int64(a0)<<scale)-biasScaled), (int64(b0)<<scale)-biasScaled, (int64(c0)<<scale)-biasScaled
					dy0[1], u1, v1s = int32((int64(a1)<<scale)-biasScaled), (int64(b1)<<scale)-biasScaled, (int64(c1)<<scale)-biasScaled
					dy0[2], u2, v2s = int32((int64(a2)<<scale)-biasScaled), (int64(b2)<<scale)-biasScaled, (int64(c2)<<scale)-biasScaled
					dy0[3], u3, v3s = int32((int64(a3)<<scale)-biasScaled), (int64(b3)<<scale)-biasScaled, (int64(c3)<<scale)-biasScaled
				}
				sumU0, sumV0 := w00*u0+w01*u1, w00*v0s+w01*v1s
				sumU1, sumV1 := w00*u2+w01*u3, w00*v2s+w01*v3s
				if sy == 2 {
					yIdx1 := yRow1 + (xBase>>4)*vStride + (xBase&12)<<2
					dy1 := data[yIdx1 : yIdx1+4]
					if planar {
						pa, pb, pc := r0b[px:px+4], r1b[px:px+4], r2b[px:px+4]
						a0, a1, a2, a3 = pa[0], pa[1], pa[2], pa[3]
						b0, b1, b2, b3 = pb[0], pb[1], pb[2], pb[3]
						c0, c1, c2, c3 = pc[0], pc[1], pc[2], pc[3]
					} else {
						p0, p1, p2 := px*st0, px*st1, px*st2
						a0, a1, a2, a3 = r0b[p0], r0b[p0+st0], r0b[p0+st0*2], r0b[p0+st0*3]
						b0, b1, b2, b3 = r1b[p1], r1b[p1+st1], r1b[p1+st1*2], r1b[p1+st1*3]
						c0, c1, c2, c3 = r2b[p2], r2b[p2+st2], r2b[p2+st2*2], r2b[p2+st2*3]
					}
					if (a0|a1|a2|a3|b0|b1|b2|b3|c0|c1|c2|c3)&mask8 != 0 {
						return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
					}
					if isRGB {
						v0s = (int64(c0) - int64(a0)) << scale
						t0 := ((int64(a0) - int64(b0)) << scale) + ((v0s + 1) >> 1)
						dy1[0] = int32((int64(b0) << scale) - biasScaled + (t0 >> 1))
						u0 = -t0
						v1s = (int64(c1) - int64(a1)) << scale
						t1 := ((int64(a1) - int64(b1)) << scale) + ((v1s + 1) >> 1)
						dy1[1] = int32((int64(b1) << scale) - biasScaled + (t1 >> 1))
						u1 = -t1
						v2s = (int64(c2) - int64(a2)) << scale
						t2 := ((int64(a2) - int64(b2)) << scale) + ((v2s + 1) >> 1)
						dy1[2] = int32((int64(b2) << scale) - biasScaled + (t2 >> 1))
						u2 = -t2
						v3s = (int64(c3) - int64(a3)) << scale
						t3 := ((int64(a3) - int64(b3)) << scale) + ((v3s + 1) >> 1)
						dy1[3] = int32((int64(b3) << scale) - biasScaled + (t3 >> 1))
						u3 = -t3
					} else {
						dy1[0], u0, v0s = int32((int64(a0)<<scale)-biasScaled), (int64(b0)<<scale)-biasScaled, (int64(c0)<<scale)-biasScaled
						dy1[1], u1, v1s = int32((int64(a1)<<scale)-biasScaled), (int64(b1)<<scale)-biasScaled, (int64(c1)<<scale)-biasScaled
						dy1[2], u2, v2s = int32((int64(a2)<<scale)-biasScaled), (int64(b2)<<scale)-biasScaled, (int64(c2)<<scale)-biasScaled
						dy1[3], u3, v3s = int32((int64(a3)<<scale)-biasScaled), (int64(b3)<<scale)-biasScaled, (int64(c3)<<scale)-biasScaled
					}
					sumU0 += w10*u0 + w11*u1
					sumV0 += w10*v0s + w11*v1s
					sumU1 += w10*u2 + w11*u3
					sumV1 += w10*v2s + w11*v3s
					data[cIdx+256], data[cIdx+257] = int32((sumU0+8)>>4), int32((sumU1+8)>>4)
					data[cIdx+512], data[cIdx+513] = int32((sumV0+8)>>4), int32((sumV1+8)>>4)
				} else {
					data[cIdx+256], data[cIdx+257] = int32((sumU0+2)>>2), int32((sumU1+2)>>2)
					data[cIdx+512], data[cIdx+513] = int32((sumV0+2)>>2), int32((sumV1+2)>>2)
				}
				cx += 2
				continue
			}
			var sumU, sumV int64
			for dy := range sy {
				yRow, r0, r1, r2 := yRow0, r0a, r1a, r2a
				if dy == 1 {
					yRow, r0, r1, r2 = yRow1, r0b, r1b, r2b
				}
				for dx := range 2 {
					x := xBase + dx
					px := min(max(x-offX, 0), cw-1)
					ra, rb, rc := r0[px*st0], r1[px*st1], r2[px*st2]
					if (ra|rb|rc)&mask8 != 0 {
						return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
					}
					var yv, uv, vv int64
					if isRGB {
						vv = (int64(rc) - int64(ra)) << scale
						t := ((int64(ra) - int64(rb)) << scale) + ((vv + 1) >> 1)
						yv = (int64(rb) << scale) - biasScaled + (t >> 1)
						uv = -t
					} else {
						yv, uv, vv = (int64(ra)<<scale)-biasScaled, (int64(rb)<<scale)-biasScaled, (int64(rc)<<scale)-biasScaled
					}
					data[yRow+(x>>4)*vStride+(x&12)<<2+(x&3)] = int32(yv)
					w := wy[dy] * wx[dx]
					sumU += w * uv
					sumV += w * vv
				}
			}
			cIdx := cRow + (cx>>3)*vStride + (cx&4)<<2 + (cx & 3)
			if sy == 2 {
				data[cIdx+256] = int32((sumU + 8) >> 4)
				data[cIdx+512] = int32((sumV + 8) >> 4)
			} else {
				data[cIdx+256] = int32((sumU + 2) >> 2)
				data[cIdx+512] = int32((sumV + 2) >> 2)
			}
			cx++
		}
	}
	return true, ctx.Err()
}

// loadFullSamplesParallel 将大尺寸全采样图像按宏块行分片并行装载到编码视图
// 入参: ctx Context, h 图像头, components 源分量视图, views 目标编码视图, alpha 是否加载透明度, exact 是否精确恢复, cw 源编码宽, ch 源编码高, offX 水平偏移, offY 垂直偏移, workers 并发槽位数, chunkRows 单片宏块行数, tasks 分片数
// 返回: error 格式、采样、数值或取消错误
func (c *jxrCoefficients) loadFullSamplesParallel(ctx context.Context, h *jxrHeader, components []Component, views []jxrComponentView, alpha, exact bool, cw, ch, offX, offY, workers, chunkRows, tasks int) error {
	count := len(components)
	return runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
		var bStorage [4]uint32
		var vStorage [4]int64
		rowBits, rowValues := bStorage[:], vStorage[:]
		if count > len(rowBits) {
			rowBits, rowValues = make([]uint32, count), make([]int64, count)
		} else {
			rowBits, rowValues = rowBits[:count], rowValues[:count]
		}
		startY := task * chunkRows * 16
		endY := min((task+1)*chunkRows*16, views[0].height)
		return c.loadFullSamplesRange(runCtx, h, components, views, alpha, exact, cw, ch, offX, offY, startY, endY, rowBits, rowValues)
	})
}

// loadFullSamplesRange 将指定行范围的全采样原始分量反映射并执行正向色彩变换写入视图
// 入参: ctx Context, h 图像头, components 源分量视图, views 目标编码视图, alpha 是否加载透明度, exact 是否精确恢复, cw 源编码宽, ch 源编码高, offX 水平偏移, offY 垂直偏移, startY 起始行, endY 结束行, rowBits 临时位模式缓冲, rowValues 临时样本缓冲
// 返回: error 格式、采样、数值或取消错误
func (c *jxrCoefficients) loadFullSamplesRange(ctx context.Context, h *jxrHeader, components []Component, views []jxrComponentView, alpha, exact bool, cw, ch, offX, offY, startY, endY int, rowBits []uint32, rowValues []int64) error {
	if done, err := c.loadFullUnsignedFast(ctx, h, components, views, alpha, cw, ch, offX, offY, startY, endY); err != nil || done {
		return err
	}
	if done, err := c.loadFullFloat32Fast(ctx, h, components, views, alpha, exact, cw, ch, offX, offY, startY, endY); err != nil || done {
		return err
	}
	integerMode := h.depth != 4 && h.depth != 7 && (h.color != 8 || alpha)
	var color, precision, shift, scale uint8
	var count int
	var bias int64
	if integerMode {
		var err error
		color, count, bias, precision, shift, scale, err = jxrIntegerInputConfig(h, &c.plane, alpha)
		if err != nil {
			return err
		}
		if len(rowBits) < count || len(rowValues) < count {
			return fmt.Errorf("%w: JPEG XR integer input component count", ErrInvalid)
		}
	}
	for y := startY; y < endY; y++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		py := min(max(y-offY, 0), ch-1)
		for x := range views[0].width {
			if x&1023 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			px := min(max(x-offX, 0), cw-1)
			dx, dy := jxrRasterPosition(px, py, cw, ch, h.transform)
			for index, component := range components {
				v, err := component.sampleBitsAt(dx, dy)
				if err != nil {
					return err
				}
				rowBits[index] = v
			}
			if integerMode {
				for index := range count {
					value, err := jxrIntegerInputSample(h, color, bias, precision, shift, scale, index, rowBits[index], exact)
					if err != nil {
						return err
					}
					rowValues[index] = value
				}
			} else if _, err := jxrInputSamples(h, &c.plane, rowBits, rowValues, alpha, exact); err != nil {
				return err
			}
			if actual, err := jxrForwardColor(h, &c.plane, rowValues, alpha); err != nil || actual != len(views) {
				if err != nil {
					return err
				}
				return fmt.Errorf("%w: JPEG XR loaded component count", ErrInvalid)
			}
			for index := range views {
				views[index].set(x, y, rowValues[index])
			}
		}
	}
	return ctx.Err()
}

// loadFullUnsignedFast 对无旋转八位或无移位十六位无符号灰度、RGB、YCC444与CMYK执行四像素连续块正向装载与颜色变换
// 入参: ctx Context, h 图像头, components 源分量视图, views 目标编码视图, alpha 是否为透明度平面, cw,ch 源尺寸, offX,offY 偏移, startY,endY 目标行范围
// 返回: bool 是否已由快路径完成, error 数值或取消错误
func (c *jxrCoefficients) loadFullUnsignedFast(ctx context.Context, h *jxrHeader, components []Component, views []jxrComponentView, alpha bool, cw, ch, offX, offY, startY, endY int) (bool, error) {
	if h.transform != 0 || (h.depth != 1 && (h.depth != 2 || c.plane.shift != 0)) {
		return false, nil
	}
	effColor := h.color
	if alpha {
		effColor = 0
	}
	count := 0
	switch effColor {
	case 0:
		if c.plane.color != 0 || len(views) != 1 || len(components) != 1 {
			return false, nil
		}
		count = 1
	case 3, 7:
		if c.plane.color != 3 || len(views) != 3 || len(components) != 3 {
			return false, nil
		}
		count = 3
	case 4, 5:
		if c.plane.color != 4 || len(views) != 4 || len(components) != 4 {
			return false, nil
		}
		count = 4
	default:
		return false, nil
	}
	viewW, viewH := views[0].width, views[0].height
	layout, ok := checkJXRUnsignedViews(views, count, 0, 0, viewW, viewH)
	if !ok {
		return false, nil
	}
	var srcVals [4][]uint16
	var srcStrides, srcOffsets [4]int
	planar := true
	for i := range count {
		comp := components[i]
		if comp.source == nil || comp.source.words != nil || comp.source.bounds != image.Rect(0, 0, cw, ch) {
			return false, nil
		}
		st := comp.source.channels
		if comp.source.alpha {
			st++
		}
		if st < 1 || comp.index < 0 || comp.index >= st || len(comp.source.values) < cw*ch*st {
			return false, nil
		}
		srcVals[i], srcStrides[i], srcOffsets[i] = comp.source.values, st, comp.index
		if st != 1 || comp.index != 0 {
			planar = false
		}
	}
	scale := uint8(0)
	if c.plane.scaled {
		scale = 3
	}
	bias := int64(128)
	mask8 := uint16(0)
	if h.depth == 1 {
		mask8 = ^uint16(255)
	} else {
		bias = 32768
	}
	biasScaled := bias << scale
	halfBiasScaled := (bias >> 1) << scale
	data, vStride, vCols := layout.data, layout.stride, layout.cols
	midStart := min(max(0, offX), viewW)
	midEnd := min(max(0, offX+cw), viewW)
	s0All, s1All, s2All, s3All := srcVals[0], srcVals[1], srcVals[2], srcVals[3]
	st0, st1, st2, st3 := srcStrides[0], srcStrides[1], srcStrides[2], srcStrides[3]
	o0, o1, o2, o3 := srcOffsets[0], srcOffsets[1], srcOffsets[2], srcOffsets[3]
	biasScaled32, halfBiasScaled32 := int32(biasScaled), int32(halfBiasScaled)
	rgbInterleaved := effColor == 7 && !planar && (st0 == 3 || st0 == 4) && st1 == st0 && st2 == st0 && o0 == 0 && o1 == 1 && o2 == 2 && len(s0All) == len(s1All) && len(s1All) == len(s2All) && &s0All[0] == &s1All[0] && &s1All[0] == &s2All[0]
	cmykInterleaved := effColor == 4 && !planar && st0 == 4 && st1 == 4 && st2 == 4 && st3 == 4 && o0 == 0 && o1 == 1 && o2 == 2 && o3 == 3 && len(s0All) == len(s1All) && len(s1All) == len(s2All) && len(s2All) == len(s3All) && &s0All[0] == &s1All[0] && &s1All[0] == &s2All[0] && &s2All[0] == &s3All[0]
	for y := startY; y < endY; {
		if err := ctx.Err(); err != nil {
			return true, err
		}
		if (effColor == 0 || effColor == 7 || effColor == 4) && y&3 == 0 && y+4 <= endY && y >= offY && y-offY+4 <= ch && (planar || effColor == 0 || rgbInterleaved || cmykInterleaved) {
			py0 := y - offY
			rowBase0 := (y>>4)*vCols*vStride + (y&12)<<4
			alignStart := (midStart + 7) &^ 7
			if alignStart > midEnd {
				alignStart = midEnd
			}
			alignEnd := midEnd &^ 7
			if alignEnd < alignStart {
				alignEnd = alignStart
			}
			for dy := range 4 {
				py := py0 + dy
				rowBase := rowBase0 + dy*4
				switch effColor {
				case 0:
					r0 := s0All[py*cw*st0+o0:]
					if midStart > 0 {
						v := r0[0]
						if v&mask8 != 0 {
							return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
						}
						fill := int32((int64(v) << scale) - biasScaled)
						for x := 0; x < midStart; x++ {
							data[rowBase+(x>>4)*vStride+(x&12)<<2+(x&3)] = fill
						}
					}
					for x := midStart; x < alignStart; x++ {
						v := r0[(x-offX)*st0]
						if v&mask8 != 0 {
							return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
						}
						data[rowBase+(x>>4)*vStride+(x&12)<<2+(x&3)] = int32((int64(v) << scale) - biasScaled)
					}
					for x := alignEnd; x < midEnd; x++ {
						v := r0[(x-offX)*st0]
						if v&mask8 != 0 {
							return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
						}
						data[rowBase+(x>>4)*vStride+(x&12)<<2+(x&3)] = int32((int64(v) << scale) - biasScaled)
					}
					if midEnd < viewW {
						v := r0[(cw-1)*st0]
						if v&mask8 != 0 {
							return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
						}
						fill := int32((int64(v) << scale) - biasScaled)
						for x := midEnd; x < viewW; x++ {
							data[rowBase+(x>>4)*vStride+(x&12)<<2+(x&3)] = fill
						}
					}
				case 7:
					r0, r1, r2 := s0All[py*cw*st0+o0:], s1All[py*cw*st1+o1:], s2All[py*cw*st2+o2:]
					if midStart > 0 {
						ra, rb, rc := r0[0], r1[0], r2[0]
						if (ra|rb|rc)&mask8 != 0 {
							return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
						}
						v := (int64(rc) - int64(ra)) << scale
						t := ((int64(ra) - int64(rb)) << scale) + ((v + 1) >> 1)
						f0, f1, f2 := int32((int64(rb)<<scale)-biasScaled+(t>>1)), int32(-t), int32(v)
						for x := 0; x < midStart; x++ {
							idx := rowBase + (x>>4)*vStride + (x&12)<<2 + (x & 3)
							data[idx], data[idx+256], data[idx+512] = f0, f1, f2
						}
					}
					for x := midStart; x < alignStart; x++ {
						px := x - offX
						ra, rb, rc := r0[px*st0], r1[px*st1], r2[px*st2]
						if (ra|rb|rc)&mask8 != 0 {
							return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
						}
						v := (int64(rc) - int64(ra)) << scale
						t := ((int64(ra) - int64(rb)) << scale) + ((v + 1) >> 1)
						idx := rowBase + (x>>4)*vStride + (x&12)<<2 + (x & 3)
						data[idx], data[idx+256], data[idx+512] = int32((int64(rb)<<scale)-biasScaled+(t>>1)), int32(-t), int32(v)
					}
					for x := alignEnd; x < midEnd; x++ {
						px := x - offX
						ra, rb, rc := r0[px*st0], r1[px*st1], r2[px*st2]
						if (ra|rb|rc)&mask8 != 0 {
							return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
						}
						v := (int64(rc) - int64(ra)) << scale
						t := ((int64(ra) - int64(rb)) << scale) + ((v + 1) >> 1)
						idx := rowBase + (x>>4)*vStride + (x&12)<<2 + (x & 3)
						data[idx], data[idx+256], data[idx+512] = int32((int64(rb)<<scale)-biasScaled+(t>>1)), int32(-t), int32(v)
					}
					if midEnd < viewW {
						ra, rb, rc := r0[(cw-1)*st0], r1[(cw-1)*st1], r2[(cw-1)*st2]
						if (ra|rb|rc)&mask8 != 0 {
							return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
						}
						v := (int64(rc) - int64(ra)) << scale
						t := ((int64(ra) - int64(rb)) << scale) + ((v + 1) >> 1)
						f0, f1, f2 := int32((int64(rb)<<scale)-biasScaled+(t>>1)), int32(-t), int32(v)
						for x := midEnd; x < viewW; x++ {
							idx := rowBase + (x>>4)*vStride + (x&12)<<2 + (x & 3)
							data[idx], data[idx+256], data[idx+512] = f0, f1, f2
						}
					}
				case 4:
					r0, r1, r2, r3 := s0All[py*cw*st0+o0:], s1All[py*cw*st1+o1:], s2All[py*cw*st2+o2:], s3All[py*cw*st3+o3:]
					if midStart > 0 {
						ra, rb, rc, rd := r0[0], r1[0], r2[0], r3[0]
						if (ra|rb|rc|rd)&mask8 != 0 {
							return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
						}
						cv, mv, yv, kv := (int64(ra)<<scale)-halfBiasScaled, (int64(rb)<<scale)-halfBiasScaled, (int64(rc)<<scale)-halfBiasScaled, (int64(rd)<<scale)+halfBiasScaled
						v := cv - yv
						u := cv - mv - (v >> 1)
						yy := kv - mv - (u >> 1)
						f0, f1, f2, f3 := int32(yy), int32(u), int32(v), int32(kv-(yy>>1))
						for x := 0; x < midStart; x++ {
							idx := rowBase + (x>>4)*vStride + (x&12)<<2 + (x & 3)
							data[idx], data[idx+256], data[idx+512], data[idx+768] = f0, f1, f2, f3
						}
					}
					for x := midStart; x < alignStart; x++ {
						px := x - offX
						ra, rb, rc, rd := r0[px*st0], r1[px*st1], r2[px*st2], r3[px*st3]
						if (ra|rb|rc|rd)&mask8 != 0 {
							return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
						}
						cv, mv, yv, kv := (int64(ra)<<scale)-halfBiasScaled, (int64(rb)<<scale)-halfBiasScaled, (int64(rc)<<scale)-halfBiasScaled, (int64(rd)<<scale)+halfBiasScaled
						v := cv - yv
						u := cv - mv - (v >> 1)
						yy := kv - mv - (u >> 1)
						idx := rowBase + (x>>4)*vStride + (x&12)<<2 + (x & 3)
						data[idx], data[idx+256], data[idx+512], data[idx+768] = int32(yy), int32(u), int32(v), int32(kv-(yy>>1))
					}
					for x := alignEnd; x < midEnd; x++ {
						px := x - offX
						ra, rb, rc, rd := r0[px*st0], r1[px*st1], r2[px*st2], r3[px*st3]
						if (ra|rb|rc|rd)&mask8 != 0 {
							return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
						}
						cv, mv, yv, kv := (int64(ra)<<scale)-halfBiasScaled, (int64(rb)<<scale)-halfBiasScaled, (int64(rc)<<scale)-halfBiasScaled, (int64(rd)<<scale)+halfBiasScaled
						v := cv - yv
						u := cv - mv - (v >> 1)
						yy := kv - mv - (u >> 1)
						idx := rowBase + (x>>4)*vStride + (x&12)<<2 + (x & 3)
						data[idx], data[idx+256], data[idx+512], data[idx+768] = int32(yy), int32(u), int32(v), int32(kv-(yy>>1))
					}
					if midEnd < viewW {
						ra, rb, rc, rd := r0[(cw-1)*st0], r1[(cw-1)*st1], r2[(cw-1)*st2], r3[(cw-1)*st3]
						if (ra|rb|rc|rd)&mask8 != 0 {
							return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
						}
						cv, mv, yv, kv := (int64(ra)<<scale)-halfBiasScaled, (int64(rb)<<scale)-halfBiasScaled, (int64(rc)<<scale)-halfBiasScaled, (int64(rd)<<scale)+halfBiasScaled
						v := cv - yv
						u := cv - mv - (v >> 1)
						yy := kv - mv - (u >> 1)
						f0, f1, f2, f3 := int32(yy), int32(u), int32(v), int32(kv-(yy>>1))
						for x := midEnd; x < viewW; x++ {
							idx := rowBase + (x>>4)*vStride + (x&12)<<2 + (x & 3)
							data[idx], data[idx+256], data[idx+512], data[idx+768] = f0, f1, f2, f3
						}
					}
				}
			}
			rowStride0 := cw * st0
			srcBase0 := py0*rowStride0 + o0
			for x := alignStart; x < alignEnd; x += 8 {
				if x&1023 == 0 {
					if err := ctx.Err(); err != nil {
						return true, err
					}
				}
				px := x - offX
				idx := rowBase0 + (x>>4)*vStride + (x&12)<<2
				var loadOK bool
				switch effColor {
				case 0:
					if planar {
						loadOK = jxrLoadGrayPlanar8(s0All[srcBase0+px:], data[idx:], 4, rowStride0, mask8, scale, biasScaled32)
					} else {
						loadOK = jxrLoadStrided8(s0All[srcBase0+px*st0:], data[idx:], st0, 4, rowStride0, mask8, scale, biasScaled32)
					}
				case 7:
					if planar {
						loadOK = jxrLoadRGBPlanar8(s0All[srcBase0+px:], s1All[py0*cw+o1+px:], s2All[py0*cw+o2+px:], data[idx:], 4, cw, mask8, scale, biasScaled32)
					} else {
						loadOK = jxrLoadRGBInterleaved8(s0All[srcBase0+px*st0:], data[idx:], st0, 4, rowStride0, mask8, scale, biasScaled32)
					}
				case 4:
					if planar {
						loadOK = jxrLoadCMYKPlanar8(s0All[srcBase0+px:], s1All[py0*cw+o1+px:], s2All[py0*cw+o2+px:], s3All[py0*cw+o3+px:], data[idx:], 4, cw, mask8, scale, halfBiasScaled32)
					} else {
						loadOK = jxrLoadCMYKInterleaved8(s0All[srcBase0+px*4:], data[idx:], 4, rowStride0, mask8, scale, halfBiasScaled32)
					}
				}
				if !loadOK {
					return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
				}
			}
			y += 4
			continue
		}
		py := min(max(y-offY, 0), ch-1)
		rowBase := (y>>4)*vCols*vStride + (y&12)<<4 + (y&3)<<2
		switch effColor {
		case 0:
			r0 := s0All[py*cw*st0+o0:]
			if midStart > 0 {
				v := r0[0]
				if v&mask8 != 0 {
					return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
				}
				fill := int32((int64(v) << scale) - biasScaled)
				for x := 0; x < midStart; x++ {
					data[rowBase+(x>>4)*vStride+(x&12)<<2+(x&3)] = fill
				}
			}
			x := midStart
			for ; x < midEnd && x&3 != 0; x++ {
				v := r0[(x-offX)*st0]
				if v&mask8 != 0 {
					return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
				}
				data[rowBase+(x>>4)*vStride+(x&12)<<2+(x&3)] = int32((int64(v) << scale) - biasScaled)
			}
			for ; x+4 <= midEnd; x += 4 {
				if x&1023 == 0 {
					if err := ctx.Err(); err != nil {
						return true, err
					}
				}
				px := x - offX
				var a0, a1, a2, a3 uint16
				if planar {
					p := r0[px : px+4]
					a0, a1, a2, a3 = p[0], p[1], p[2], p[3]
				} else {
					p := px * st0
					a0, a1, a2, a3 = r0[p], r0[p+st0], r0[p+st0*2], r0[p+st0*3]
				}
				if (a0|a1|a2|a3)&mask8 != 0 {
					return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
				}
				idx := rowBase + (x>>4)*vStride + (x&12)<<2
				d0 := data[idx : idx+4]
				d0[0] = int32((int64(a0) << scale) - biasScaled)
				d0[1] = int32((int64(a1) << scale) - biasScaled)
				d0[2] = int32((int64(a2) << scale) - biasScaled)
				d0[3] = int32((int64(a3) << scale) - biasScaled)
			}
			for ; x < midEnd; x++ {
				v := r0[(x-offX)*st0]
				if v&mask8 != 0 {
					return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
				}
				data[rowBase+(x>>4)*vStride+(x&12)<<2+(x&3)] = int32((int64(v) << scale) - biasScaled)
			}
			if midEnd < viewW {
				v := r0[(cw-1)*st0]
				if v&mask8 != 0 {
					return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
				}
				fill := int32((int64(v) << scale) - biasScaled)
				for x := midEnd; x < viewW; x++ {
					data[rowBase+(x>>4)*vStride+(x&12)<<2+(x&3)] = fill
				}
			}
		case 7:
			r0, r1, r2 := s0All[py*cw*st0+o0:], s1All[py*cw*st1+o1:], s2All[py*cw*st2+o2:]
			if midStart > 0 {
				ra, rb, rc := r0[0], r1[0], r2[0]
				if (ra|rb|rc)&mask8 != 0 {
					return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
				}
				v := (int64(rc) - int64(ra)) << scale
				t := ((int64(ra) - int64(rb)) << scale) + ((v + 1) >> 1)
				f0, f1, f2 := int32((int64(rb)<<scale)-biasScaled+(t>>1)), int32(-t), int32(v)
				for x := 0; x < midStart; x++ {
					idx := rowBase + (x>>4)*vStride + (x&12)<<2 + (x & 3)
					data[idx], data[idx+256], data[idx+512] = f0, f1, f2
				}
			}
			x := midStart
			for ; x < midEnd && x&3 != 0; x++ {
				px := x - offX
				ra, rb, rc := r0[px*st0], r1[px*st1], r2[px*st2]
				if (ra|rb|rc)&mask8 != 0 {
					return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
				}
				v := (int64(rc) - int64(ra)) << scale
				t := ((int64(ra) - int64(rb)) << scale) + ((v + 1) >> 1)
				idx := rowBase + (x>>4)*vStride + (x&12)<<2 + (x & 3)
				data[idx], data[idx+256], data[idx+512] = int32((int64(rb)<<scale)-biasScaled+(t>>1)), int32(-t), int32(v)
			}
			for ; x+4 <= midEnd; x += 4 {
				if x&1023 == 0 {
					if err := ctx.Err(); err != nil {
						return true, err
					}
				}
				px := x - offX
				var a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3 uint16
				if planar {
					pa, pb, pc := r0[px:px+4], r1[px:px+4], r2[px:px+4]
					a0, a1, a2, a3 = pa[0], pa[1], pa[2], pa[3]
					b0, b1, b2, b3 = pb[0], pb[1], pb[2], pb[3]
					c0, c1, c2, c3 = pc[0], pc[1], pc[2], pc[3]
				} else {
					p0, p1, p2 := px*st0, px*st1, px*st2
					a0, a1, a2, a3 = r0[p0], r0[p0+st0], r0[p0+st0*2], r0[p0+st0*3]
					b0, b1, b2, b3 = r1[p1], r1[p1+st1], r1[p1+st1*2], r1[p1+st1*3]
					c0, c1, c2, c3 = r2[p2], r2[p2+st2], r2[p2+st2*2], r2[p2+st2*3]
				}
				if (a0|a1|a2|a3|b0|b1|b2|b3|c0|c1|c2|c3)&mask8 != 0 {
					return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
				}
				idx := rowBase + (x>>4)*vStride + (x&12)<<2
				d0, d1, d2 := data[idx:idx+4], data[idx+256:idx+260], data[idx+512:idx+516]
				v0 := (int64(c0) - int64(a0)) << scale
				t0 := ((int64(a0) - int64(b0)) << scale) + ((v0 + 1) >> 1)
				d0[0], d1[0], d2[0] = int32((int64(b0)<<scale)-biasScaled+(t0>>1)), int32(-t0), int32(v0)
				v1 := (int64(c1) - int64(a1)) << scale
				t1 := ((int64(a1) - int64(b1)) << scale) + ((v1 + 1) >> 1)
				d0[1], d1[1], d2[1] = int32((int64(b1)<<scale)-biasScaled+(t1>>1)), int32(-t1), int32(v1)
				v2 := (int64(c2) - int64(a2)) << scale
				t2 := ((int64(a2) - int64(b2)) << scale) + ((v2 + 1) >> 1)
				d0[2], d1[2], d2[2] = int32((int64(b2)<<scale)-biasScaled+(t2>>1)), int32(-t2), int32(v2)
				v3 := (int64(c3) - int64(a3)) << scale
				t3 := ((int64(a3) - int64(b3)) << scale) + ((v3 + 1) >> 1)
				d0[3], d1[3], d2[3] = int32((int64(b3)<<scale)-biasScaled+(t3>>1)), int32(-t3), int32(v3)
			}
			for ; x < midEnd; x++ {
				px := x - offX
				ra, rb, rc := r0[px*st0], r1[px*st1], r2[px*st2]
				if (ra|rb|rc)&mask8 != 0 {
					return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
				}
				v := (int64(rc) - int64(ra)) << scale
				t := ((int64(ra) - int64(rb)) << scale) + ((v + 1) >> 1)
				idx := rowBase + (x>>4)*vStride + (x&12)<<2 + (x & 3)
				data[idx], data[idx+256], data[idx+512] = int32((int64(rb)<<scale)-biasScaled+(t>>1)), int32(-t), int32(v)
			}
			if midEnd < viewW {
				ra, rb, rc := r0[(cw-1)*st0], r1[(cw-1)*st1], r2[(cw-1)*st2]
				if (ra|rb|rc)&mask8 != 0 {
					return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
				}
				v := (int64(rc) - int64(ra)) << scale
				t := ((int64(ra) - int64(rb)) << scale) + ((v + 1) >> 1)
				f0, f1, f2 := int32((int64(rb)<<scale)-biasScaled+(t>>1)), int32(-t), int32(v)
				for x := midEnd; x < viewW; x++ {
					idx := rowBase + (x>>4)*vStride + (x&12)<<2 + (x & 3)
					data[idx], data[idx+256], data[idx+512] = f0, f1, f2
				}
			}
		case 3:
			r0, r1, r2 := s0All[py*cw*st0+o0:], s1All[py*cw*st1+o1:], s2All[py*cw*st2+o2:]
			if midStart > 0 {
				ra, rb, rc := r0[0], r1[0], r2[0]
				if (ra|rb|rc)&mask8 != 0 {
					return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
				}
				f0, f1, f2 := int32((int64(ra)<<scale)-biasScaled), int32((int64(rb)<<scale)-biasScaled), int32((int64(rc)<<scale)-biasScaled)
				for x := 0; x < midStart; x++ {
					idx := rowBase + (x>>4)*vStride + (x&12)<<2 + (x & 3)
					data[idx], data[idx+256], data[idx+512] = f0, f1, f2
				}
			}
			x := midStart
			for ; x < midEnd && x&3 != 0; x++ {
				px := x - offX
				ra, rb, rc := r0[px*st0], r1[px*st1], r2[px*st2]
				if (ra|rb|rc)&mask8 != 0 {
					return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
				}
				idx := rowBase + (x>>4)*vStride + (x&12)<<2 + (x & 3)
				data[idx], data[idx+256], data[idx+512] = int32((int64(ra)<<scale)-biasScaled), int32((int64(rb)<<scale)-biasScaled), int32((int64(rc)<<scale)-biasScaled)
			}
			for ; x+4 <= midEnd; x += 4 {
				if x&1023 == 0 {
					if err := ctx.Err(); err != nil {
						return true, err
					}
				}
				px := x - offX
				var a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3 uint16
				if planar {
					pa, pb, pc := r0[px:px+4], r1[px:px+4], r2[px:px+4]
					a0, a1, a2, a3 = pa[0], pa[1], pa[2], pa[3]
					b0, b1, b2, b3 = pb[0], pb[1], pb[2], pb[3]
					c0, c1, c2, c3 = pc[0], pc[1], pc[2], pc[3]
				} else {
					p0, p1, p2 := px*st0, px*st1, px*st2
					a0, a1, a2, a3 = r0[p0], r0[p0+st0], r0[p0+st0*2], r0[p0+st0*3]
					b0, b1, b2, b3 = r1[p1], r1[p1+st1], r1[p1+st1*2], r1[p1+st1*3]
					c0, c1, c2, c3 = r2[p2], r2[p2+st2], r2[p2+st2*2], r2[p2+st2*3]
				}
				if (a0|a1|a2|a3|b0|b1|b2|b3|c0|c1|c2|c3)&mask8 != 0 {
					return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
				}
				idx := rowBase + (x>>4)*vStride + (x&12)<<2
				d0, d1, d2 := data[idx:idx+4], data[idx+256:idx+260], data[idx+512:idx+516]
				d0[0], d0[1], d0[2], d0[3] = int32((int64(a0)<<scale)-biasScaled), int32((int64(a1)<<scale)-biasScaled), int32((int64(a2)<<scale)-biasScaled), int32((int64(a3)<<scale)-biasScaled)
				d1[0], d1[1], d1[2], d1[3] = int32((int64(b0)<<scale)-biasScaled), int32((int64(b1)<<scale)-biasScaled), int32((int64(b2)<<scale)-biasScaled), int32((int64(b3)<<scale)-biasScaled)
				d2[0], d2[1], d2[2], d2[3] = int32((int64(c0)<<scale)-biasScaled), int32((int64(c1)<<scale)-biasScaled), int32((int64(c2)<<scale)-biasScaled), int32((int64(c3)<<scale)-biasScaled)
			}
			for ; x < midEnd; x++ {
				px := x - offX
				ra, rb, rc := r0[px*st0], r1[px*st1], r2[px*st2]
				if (ra|rb|rc)&mask8 != 0 {
					return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
				}
				idx := rowBase + (x>>4)*vStride + (x&12)<<2 + (x & 3)
				data[idx], data[idx+256], data[idx+512] = int32((int64(ra)<<scale)-biasScaled), int32((int64(rb)<<scale)-biasScaled), int32((int64(rc)<<scale)-biasScaled)
			}
			if midEnd < viewW {
				ra, rb, rc := r0[(cw-1)*st0], r1[(cw-1)*st1], r2[(cw-1)*st2]
				if (ra|rb|rc)&mask8 != 0 {
					return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
				}
				f0, f1, f2 := int32((int64(ra)<<scale)-biasScaled), int32((int64(rb)<<scale)-biasScaled), int32((int64(rc)<<scale)-biasScaled)
				for x := midEnd; x < viewW; x++ {
					idx := rowBase + (x>>4)*vStride + (x&12)<<2 + (x & 3)
					data[idx], data[idx+256], data[idx+512] = f0, f1, f2
				}
			}
		case 4:
			r0, r1, r2, r3 := s0All[py*cw*st0+o0:], s1All[py*cw*st1+o1:], s2All[py*cw*st2+o2:], s3All[py*cw*st3+o3:]
			if midStart > 0 {
				ra, rb, rc, rd := r0[0], r1[0], r2[0], r3[0]
				if (ra|rb|rc|rd)&mask8 != 0 {
					return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
				}
				cv, mv, yv, kv := (int64(ra)<<scale)-halfBiasScaled, (int64(rb)<<scale)-halfBiasScaled, (int64(rc)<<scale)-halfBiasScaled, (int64(rd)<<scale)+halfBiasScaled
				v := cv - yv
				u := cv - mv - (v >> 1)
				yy := kv - mv - (u >> 1)
				f0, f1, f2, f3 := int32(yy), int32(u), int32(v), int32(kv-(yy>>1))
				for x := 0; x < midStart; x++ {
					idx := rowBase + (x>>4)*vStride + (x&12)<<2 + (x & 3)
					data[idx], data[idx+256], data[idx+512], data[idx+768] = f0, f1, f2, f3
				}
			}
			x := midStart
			for ; x < midEnd && x&3 != 0; x++ {
				px := x - offX
				ra, rb, rc, rd := r0[px*st0], r1[px*st1], r2[px*st2], r3[px*st3]
				if (ra|rb|rc|rd)&mask8 != 0 {
					return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
				}
				cv, mv, yv, kv := (int64(ra)<<scale)-halfBiasScaled, (int64(rb)<<scale)-halfBiasScaled, (int64(rc)<<scale)-halfBiasScaled, (int64(rd)<<scale)+halfBiasScaled
				v := cv - yv
				u := cv - mv - (v >> 1)
				yy := kv - mv - (u >> 1)
				idx := rowBase + (x>>4)*vStride + (x&12)<<2 + (x & 3)
				data[idx], data[idx+256], data[idx+512], data[idx+768] = int32(yy), int32(u), int32(v), int32(kv-(yy>>1))
			}
			for ; x+4 <= midEnd; x += 4 {
				if x&1023 == 0 {
					if err := ctx.Err(); err != nil {
						return true, err
					}
				}
				px := x - offX
				var a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, e0, e1, e2, e3 uint16
				if planar {
					pa, pb, pc, pd := r0[px:px+4], r1[px:px+4], r2[px:px+4], r3[px:px+4]
					a0, a1, a2, a3 = pa[0], pa[1], pa[2], pa[3]
					b0, b1, b2, b3 = pb[0], pb[1], pb[2], pb[3]
					c0, c1, c2, c3 = pc[0], pc[1], pc[2], pc[3]
					e0, e1, e2, e3 = pd[0], pd[1], pd[2], pd[3]
				} else {
					p0, p1, p2, p3 := px*st0, px*st1, px*st2, px*st3
					a0, a1, a2, a3 = r0[p0], r0[p0+st0], r0[p0+st0*2], r0[p0+st0*3]
					b0, b1, b2, b3 = r1[p1], r1[p1+st1], r1[p1+st1*2], r1[p1+st1*3]
					c0, c1, c2, c3 = r2[p2], r2[p2+st2], r2[p2+st2*2], r2[p2+st2*3]
					e0, e1, e2, e3 = r3[p3], r3[p3+st3], r3[p3+st3*2], r3[p3+st3*3]
				}
				if (a0|a1|a2|a3|b0|b1|b2|b3|c0|c1|c2|c3|e0|e1|e2|e3)&mask8 != 0 {
					return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
				}
				idx := rowBase + (x>>4)*vStride + (x&12)<<2
				d0, d1, d2, d3 := data[idx:idx+4], data[idx+256:idx+260], data[idx+512:idx+516], data[idx+768:idx+772]
				cc0, mm0, yy0, kk0 := (int64(a0)<<scale)-halfBiasScaled, (int64(b0)<<scale)-halfBiasScaled, (int64(c0)<<scale)-halfBiasScaled, (int64(e0)<<scale)+halfBiasScaled
				v0 := cc0 - yy0
				u0 := cc0 - mm0 - (v0 >> 1)
				l0 := kk0 - mm0 - (u0 >> 1)
				d0[0], d1[0], d2[0], d3[0] = int32(l0), int32(u0), int32(v0), int32(kk0-(l0>>1))
				cc1, mm1, yy1, kk1 := (int64(a1)<<scale)-halfBiasScaled, (int64(b1)<<scale)-halfBiasScaled, (int64(c1)<<scale)-halfBiasScaled, (int64(e1)<<scale)+halfBiasScaled
				v1 := cc1 - yy1
				u1 := cc1 - mm1 - (v1 >> 1)
				l1 := kk1 - mm1 - (u1 >> 1)
				d0[1], d1[1], d2[1], d3[1] = int32(l1), int32(u1), int32(v1), int32(kk1-(l1>>1))
				cc2, mm2, yy2, kk2 := (int64(a2)<<scale)-halfBiasScaled, (int64(b2)<<scale)-halfBiasScaled, (int64(c2)<<scale)-halfBiasScaled, (int64(e2)<<scale)+halfBiasScaled
				v2 := cc2 - yy2
				u2 := cc2 - mm2 - (v2 >> 1)
				l2 := kk2 - mm2 - (u2 >> 1)
				d0[2], d1[2], d2[2], d3[2] = int32(l2), int32(u2), int32(v2), int32(kk2-(l2>>1))
				cc3, mm3, yy3, kk3 := (int64(a3)<<scale)-halfBiasScaled, (int64(b3)<<scale)-halfBiasScaled, (int64(c3)<<scale)-halfBiasScaled, (int64(e3)<<scale)+halfBiasScaled
				v3 := cc3 - yy3
				u3 := cc3 - mm3 - (v3 >> 1)
				l3 := kk3 - mm3 - (u3 >> 1)
				d0[3], d1[3], d2[3], d3[3] = int32(l3), int32(u3), int32(v3), int32(kk3-(l3>>1))
			}
			for ; x < midEnd; x++ {
				px := x - offX
				ra, rb, rc, rd := r0[px*st0], r1[px*st1], r2[px*st2], r3[px*st3]
				if (ra|rb|rc|rd)&mask8 != 0 {
					return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
				}
				cv, mv, yv, kv := (int64(ra)<<scale)-halfBiasScaled, (int64(rb)<<scale)-halfBiasScaled, (int64(rc)<<scale)-halfBiasScaled, (int64(rd)<<scale)+halfBiasScaled
				v := cv - yv
				u := cv - mv - (v >> 1)
				yy := kv - mv - (u >> 1)
				idx := rowBase + (x>>4)*vStride + (x&12)<<2 + (x & 3)
				data[idx], data[idx+256], data[idx+512], data[idx+768] = int32(yy), int32(u), int32(v), int32(kv-(yy>>1))
			}
			if midEnd < viewW {
				ra, rb, rc, rd := r0[(cw-1)*st0], r1[(cw-1)*st1], r2[(cw-1)*st2], r3[(cw-1)*st3]
				if (ra|rb|rc|rd)&mask8 != 0 {
					return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
				}
				cv, mv, yv, kv := (int64(ra)<<scale)-halfBiasScaled, (int64(rb)<<scale)-halfBiasScaled, (int64(rc)<<scale)-halfBiasScaled, (int64(rd)<<scale)+halfBiasScaled
				v := cv - yv
				u := cv - mv - (v >> 1)
				yy := kv - mv - (u >> 1)
				f0, f1, f2, f3 := int32(yy), int32(u), int32(v), int32(kv-(yy>>1))
				for x := midEnd; x < viewW; x++ {
					idx := rowBase + (x>>4)*vStride + (x&12)<<2 + (x & 3)
					data[idx], data[idx+256], data[idx+512], data[idx+768] = f0, f1, f2, f3
				}
			}
		case 5:
			r0, r1, r2, r3 := s0All[py*cw*st0+o0:], s1All[py*cw*st1+o1:], s2All[py*cw*st2+o2:], s3All[py*cw*st3+o3:]
			if midStart > 0 {
				ra, rb, rc, rd := r0[0], r1[0], r2[0], r3[0]
				if (ra|rb|rc|rd)&mask8 != 0 {
					return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
				}
				f0, f1, f2, f3 := int32((int64(rd)<<scale)-biasScaled), int32((int64(ra)<<scale)-biasScaled), int32((int64(rb)<<scale)-biasScaled), int32((int64(rc)<<scale)-biasScaled)
				for x := 0; x < midStart; x++ {
					idx := rowBase + (x>>4)*vStride + (x&12)<<2 + (x & 3)
					data[idx], data[idx+256], data[idx+512], data[idx+768] = f0, f1, f2, f3
				}
			}
			x := midStart
			for ; x < midEnd && x&3 != 0; x++ {
				px := x - offX
				ra, rb, rc, rd := r0[px*st0], r1[px*st1], r2[px*st2], r3[px*st3]
				if (ra|rb|rc|rd)&mask8 != 0 {
					return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
				}
				idx := rowBase + (x>>4)*vStride + (x&12)<<2 + (x & 3)
				data[idx], data[idx+256], data[idx+512], data[idx+768] = int32((int64(rd)<<scale)-biasScaled), int32((int64(ra)<<scale)-biasScaled), int32((int64(rb)<<scale)-biasScaled), int32((int64(rc)<<scale)-biasScaled)
			}
			for ; x+4 <= midEnd; x += 4 {
				if x&1023 == 0 {
					if err := ctx.Err(); err != nil {
						return true, err
					}
				}
				px := x - offX
				var a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, e0, e1, e2, e3 uint16
				if planar {
					pa, pb, pc, pd := r0[px:px+4], r1[px:px+4], r2[px:px+4], r3[px:px+4]
					a0, a1, a2, a3 = pa[0], pa[1], pa[2], pa[3]
					b0, b1, b2, b3 = pb[0], pb[1], pb[2], pb[3]
					c0, c1, c2, c3 = pc[0], pc[1], pc[2], pc[3]
					e0, e1, e2, e3 = pd[0], pd[1], pd[2], pd[3]
				} else {
					p0, p1, p2, p3 := px*st0, px*st1, px*st2, px*st3
					a0, a1, a2, a3 = r0[p0], r0[p0+st0], r0[p0+st0*2], r0[p0+st0*3]
					b0, b1, b2, b3 = r1[p1], r1[p1+st1], r1[p1+st1*2], r1[p1+st1*3]
					c0, c1, c2, c3 = r2[p2], r2[p2+st2], r2[p2+st2*2], r2[p2+st2*3]
					e0, e1, e2, e3 = r3[p3], r3[p3+st3], r3[p3+st3*2], r3[p3+st3*3]
				}
				if (a0|a1|a2|a3|b0|b1|b2|b3|c0|c1|c2|c3|e0|e1|e2|e3)&mask8 != 0 {
					return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
				}
				idx := rowBase + (x>>4)*vStride + (x&12)<<2
				d0, d1, d2, d3 := data[idx:idx+4], data[idx+256:idx+260], data[idx+512:idx+516], data[idx+768:idx+772]
				d0[0], d0[1], d0[2], d0[3] = int32((int64(e0)<<scale)-biasScaled), int32((int64(e1)<<scale)-biasScaled), int32((int64(e2)<<scale)-biasScaled), int32((int64(e3)<<scale)-biasScaled)
				d1[0], d1[1], d1[2], d1[3] = int32((int64(a0)<<scale)-biasScaled), int32((int64(a1)<<scale)-biasScaled), int32((int64(a2)<<scale)-biasScaled), int32((int64(a3)<<scale)-biasScaled)
				d2[0], d2[1], d2[2], d2[3] = int32((int64(b0)<<scale)-biasScaled), int32((int64(b1)<<scale)-biasScaled), int32((int64(b2)<<scale)-biasScaled), int32((int64(b3)<<scale)-biasScaled)
				d3[0], d3[1], d3[2], d3[3] = int32((int64(c0)<<scale)-biasScaled), int32((int64(c1)<<scale)-biasScaled), int32((int64(c2)<<scale)-biasScaled), int32((int64(c3)<<scale)-biasScaled)
			}
			for ; x < midEnd; x++ {
				px := x - offX
				ra, rb, rc, rd := r0[px*st0], r1[px*st1], r2[px*st2], r3[px*st3]
				if (ra|rb|rc|rd)&mask8 != 0 {
					return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
				}
				idx := rowBase + (x>>4)*vStride + (x&12)<<2 + (x & 3)
				data[idx], data[idx+256], data[idx+512], data[idx+768] = int32((int64(rd)<<scale)-biasScaled), int32((int64(ra)<<scale)-biasScaled), int32((int64(rb)<<scale)-biasScaled), int32((int64(rc)<<scale)-biasScaled)
			}
			if midEnd < viewW {
				ra, rb, rc, rd := r0[(cw-1)*st0], r1[(cw-1)*st1], r2[(cw-1)*st2], r3[(cw-1)*st3]
				if (ra|rb|rc|rd)&mask8 != 0 {
					return true, fmt.Errorf("%w: JPEG XR integer input bit width", ErrInvalid)
				}
				f0, f1, f2, f3 := int32((int64(rd)<<scale)-biasScaled), int32((int64(ra)<<scale)-biasScaled), int32((int64(rb)<<scale)-biasScaled), int32((int64(rc)<<scale)-biasScaled)
				for x := midEnd; x < viewW; x++ {
					idx := rowBase + (x>>4)*vStride + (x&12)<<2 + (x & 3)
					data[idx], data[idx+256], data[idx+512], data[idx+768] = f0, f1, f2, f3
				}
			}
		}
		y++
	}
	return true, ctx.Err()
}

// loadFullFloat32Fast 对无旋转三十二位浮点灰度及RGB执行快速批量样本装载与颜色变换，遇特殊位模式回退标准映射
// 入参: ctx Context, h 图像头, components 源分量视图, views 目标编码视图, alpha 是否透明度平面, exact 是否精确恢复, cw,ch 源尺寸, offX,offY 偏移, startY,endY 目标行范围
// 返回: bool 是否已由快路径完成, error 数值、精度或取消错误
func (c *jxrCoefficients) loadFullFloat32Fast(ctx context.Context, h *jxrHeader, components []Component, views []jxrComponentView, alpha, exact bool, cw, ch, offX, offY, startY, endY int) (bool, error) {
	if h.transform != 0 || h.depth != 7 || c.plane.mantissa > 23 {
		return false, nil
	}
	effColor := h.color
	if alpha {
		effColor = 0
	}
	count := 0
	switch effColor {
	case 0:
		if c.plane.color != 0 || len(views) != 1 || len(components) != 1 {
			return false, nil
		}
		count = 1
	case 7:
		if c.plane.color != 3 || len(views) != 3 || len(components) != 3 {
			return false, nil
		}
		count = 3
	default:
		return false, nil
	}
	viewW, viewH := views[0].width, views[0].height
	layout, ok := checkJXRUnsignedViews(views, count, 0, 0, viewW, viewH)
	if !ok {
		return false, nil
	}
	var srcWords [3][]uint32
	var srcStrides, srcOffsets [3]int
	for i := range count {
		comp := components[i]
		if comp.source == nil || comp.source.words == nil || comp.source.bounds != image.Rect(0, 0, cw, ch) {
			return false, nil
		}
		st := comp.source.channels
		if comp.source.alpha {
			st++
		}
		if st < 1 || comp.index < 0 || comp.index >= st || len(comp.source.words) < cw*ch*st {
			return false, nil
		}
		srcWords[i], srcStrides[i], srcOffsets[i] = comp.source.words, st, comp.index
	}
	mantissa, bias, scaled := c.plane.mantissa, c.plane.exponent, c.plane.scaled
	maximum := min(int64(1<<31-1), (int64(bias)+129)<<mantissa-1)
	data, vStride, vCols := layout.data, layout.stride, layout.cols
	midStart := min(max(0, offX), viewW)
	midEnd := min(max(0, offX+cw), viewW)
	s0All, s1All, s2All := srcWords[0], srcWords[1], srcWords[2]
	st0, st1, st2 := srcStrides[0], srcStrides[1], srcStrides[2]
	o0, o1, o2 := srcOffsets[0], srcOffsets[1], srcOffsets[2]
	convert := func(bits uint32) (int64, error) {
		v, err := jxrFloat32InputFastSample(bits, mantissa, bias, maximum, exact)
		if err != nil {
			return 0, err
		}
		if scaled {
			v <<= 3
		}
		if v < jxrLongWordMin || v > jxrLongWordMax {
			return 0, fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
		}
		return v, nil
	}
	for y := startY; y < endY; y++ {
		if err := ctx.Err(); err != nil {
			return true, err
		}
		py := min(max(y-offY, 0), ch-1)
		rowBase := (y>>4)*vCols*vStride + (y&12)<<4 + (y&3)<<2
		if effColor == 0 {
			r0 := s0All[py*cw*st0+o0:]
			if midStart > 0 {
				v, err := convert(r0[0])
				if err != nil {
					return true, err
				}
				fill := int32(v)
				for x := 0; x < midStart; x++ {
					data[rowBase+(x>>4)*vStride+(x&12)<<2+(x&3)] = fill
				}
			}
			for x := midStart; x < midEnd; x++ {
				if x&1023 == 0 {
					if err := ctx.Err(); err != nil {
						return true, err
					}
				}
				v, err := convert(r0[(x-offX)*st0])
				if err != nil {
					return true, err
				}
				data[rowBase+(x>>4)*vStride+(x&12)<<2+(x&3)] = int32(v)
			}
			if midEnd < viewW {
				v, err := convert(r0[(cw-1)*st0])
				if err != nil {
					return true, err
				}
				fill := int32(v)
				for x := midEnd; x < viewW; x++ {
					data[rowBase+(x>>4)*vStride+(x&12)<<2+(x&3)] = fill
				}
			}
		} else {
			r0, r1, r2 := s0All[py*cw*st0+o0:], s1All[py*cw*st1+o1:], s2All[py*cw*st2+o2:]
			fwdRGB := func(ra, rb, rc uint32) (int32, int32, int32, error) {
				vr, err := convert(ra)
				if err != nil {
					return 0, 0, 0, err
				}
				vg, err := convert(rb)
				if err != nil {
					return 0, 0, 0, err
				}
				vb, err := convert(rc)
				if err != nil {
					return 0, 0, 0, err
				}
				v := vb - vr
				t := vr - vg + ((v + 1) >> 1)
				yy := vg + (t >> 1)
				nt := -t
				if ((uint64(v)+jxrInt32Bias)|(uint64(t)+jxrInt32Bias)|(uint64(yy)+jxrInt32Bias)|(uint64(nt)+jxrInt32Bias))>>32 != 0 {
					return 0, 0, 0, fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
				}
				return int32(yy), int32(nt), int32(v), nil
			}
			if midStart > 0 {
				f0, f1, f2, err := fwdRGB(r0[0], r1[0], r2[0])
				if err != nil {
					return true, err
				}
				for x := 0; x < midStart; x++ {
					idx := rowBase + (x>>4)*vStride + (x&12)<<2 + (x & 3)
					data[idx], data[idx+256], data[idx+512] = f0, f1, f2
				}
			}
			for x := midStart; x < midEnd; x++ {
				if x&1023 == 0 {
					if err := ctx.Err(); err != nil {
						return true, err
					}
				}
				px := x - offX
				f0, f1, f2, err := fwdRGB(r0[px*st0], r1[px*st1], r2[px*st2])
				if err != nil {
					return true, err
				}
				idx := rowBase + (x>>4)*vStride + (x&12)<<2 + (x & 3)
				data[idx], data[idx+256], data[idx+512] = f0, f1, f2
			}
			if midEnd < viewW {
				f0, f1, f2, err := fwdRGB(r0[(cw-1)*st0], r1[(cw-1)*st1], r2[(cw-1)*st2])
				if err != nil {
					return true, err
				}
				for x := midEnd; x < viewW; x++ {
					idx := rowBase + (x>>4)*vStride + (x&12)<<2 + (x & 3)
					data[idx], data[idx+256], data[idx+512] = f0, f1, f2
				}
			}
		}
	}
	return true, ctx.Err()
}

// forwardWindow 对软重叠邻域仅执行核心及其必要依赖，子采样低通使用自身网格及真实角部规则
// 入参: ctx Context, h 已校验局部布局, window 核心宏块及左上右下真实边缘
// 返回: error 布局、能力、数值范围或取消错误
func (c *jxrCoefficients) forwardWindow(ctx context.Context, h *jxrHeader, window jxrForwardWindow) error {
	bounds := image.Rect(0, 0, int(h.columns[len(h.columns)-1]), int(h.rows[len(h.rows)-1]))
	if h.hardTiles || h.overlap < 1 || h.overlap > 2 || window.core.Empty() || !window.core.In(bounds) {
		return fmt.Errorf("%w: JPEG XR forward window", ErrInvalid)
	}
	first := window.core
	if h.overlap == 2 {
		first = first.Inset(-1).Intersect(bounds)
	}
	if err := c.filterWindow(ctx, h, true, first, window.edges, true); err != nil {
		return err
	}
	if err := c.forwardFirstRegion(ctx, h, first); err != nil {
		return err
	}
	if h.overlap == 2 {
		if err := c.filterWindow(ctx, h, false, window.core, window.edges, true); err != nil {
			return err
		}
	}
	return c.forwardSecondRegion(ctx, h, window.core)
}

// filterWindow 按各分量网格及片尺寸处理所需矩形的滤波片，边缘片仅在真实图像边缘执行
// 入参: ctx Context, h 局部布局, samples 样本级而非低通级, region 所需宏块矩形, edges 左上右下真实边缘, pre 是否执行预滤波
// 返回: error 邻域不足、数值范围或取消错误
func (c *jxrCoefficients) filterWindow(ctx context.Context, h *jxrHeader, samples bool, region image.Rectangle, edges [4]bool, pre bool) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	var storage [len(jxrModelComponentWeight[0])]jxrComponentView
	views := c.componentViewsStorage(h, samples, storage[:])
	for index := range views {
		if err := c.filterWindowView(ctx, h, &views[index], index, samples, region, edges, pre); err != nil {
			return err
		}
	}
	return ctx.Err()
}

// filterWindowParallel 在多核大图流式解码条件下将全部分量的四行条带与边缘扁平化后，以单次同步屏障充分利用多核并行，按值接收图像头避免调用方堆逃逸
// 入参: ctx Context, h 局部布局, samples 样本级而非低通级, region 所需宏块矩形, edges 左上右下真实边缘, pre 是否执行预滤波
// 返回: error 邻域不足、数值范围或取消错误
func (c *jxrCoefficients) filterWindowParallel(ctx context.Context, h jxrHeader, samples bool, region image.Rectangle, edges [4]bool, pre bool) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	var storage [len(jxrModelComponentWeight[0])]jxrComponentView
	views := c.componentViewsStorage(&h, samples, storage[:])
	if c.workers <= 1 {
		for index := range views {
			if err := c.filterWindowView(ctx, &h, &views[index], index, samples, region, edges, pre); err != nil {
				return err
			}
		}
		return ctx.Err()
	}
	if h.hardTiles && (len(h.columns) > 2 || len(h.rows) > 2) {
		if workers := resolveJXRWorkers(c.workers, len(views)); workers > 1 {
			if err := runJXRWorkers(ctx, workers, len(views), func(runCtx context.Context, index int) error {
				return c.filterWindowView(runCtx, &h, &views[index], index, samples, region, edges, pre)
			}); err != nil {
				return err
			}
			return ctx.Err()
		}
		for index := range views {
			if err := c.filterWindowView(ctx, &h, &views[index], index, samples, region, edges, pre); err != nil {
				return err
			}
		}
		return ctx.Err()
	}
	var metas [len(jxrModelComponentWeight[0])]jxrWindowCompMeta
	totalBands, totalPatches := 0, 0
	for index := range views {
		v := &views[index]
		sx, sy := v.blockWidth*v.micro, v.blockHeight*v.micro
		needed := image.Rect(region.Min.X*sx, region.Min.Y*sy, region.Max.X*sx, region.Max.Y*sy)
		chroma := !samples && index != 0 && (c.plane.color == 1 || c.plane.color == 2)
		margin := 2
		if chroma {
			margin = 1
		}
		if !edges[0] && needed.Min.X < margin || !edges[1] && needed.Min.Y < margin || !edges[2] && needed.Max.X > v.width-margin || !edges[3] && needed.Max.Y > v.height-margin {
			return fmt.Errorf("%w: JPEG XR forward window halo", ErrInvalid)
		}
		meta := jxrWindowCompMeta{view: v, needed: needed, edges: edges, chroma: chroma}
		if !chroma && !needed.Empty() {
			xStart := 2
			if needed.Min.X > 2 {
				xStart = 2 + ((needed.Min.X - 2) &^ 3)
			}
			xEnd := min(v.width-2, needed.Max.X)
			yStart := 2
			if needed.Min.Y > 2 {
				yStart = 2 + ((needed.Min.Y - 2) &^ 3)
			}
			yEnd := min(v.height-2, needed.Max.Y)
			meta.xStart, meta.xEnd, meta.yStart = xStart, xEnd, yStart
			meta.left0 = edges[0] && needed.Min.X <= 0 && needed.Max.X > 0
			meta.left1 = edges[0] && needed.Min.X <= 1 && needed.Max.X > 1
			meta.right0 = edges[2] && needed.Min.X <= v.width-2 && needed.Max.X > v.width-2
			meta.right1 = edges[2] && needed.Min.X <= v.width-1 && needed.Max.X > v.width-1
			if yStart < yEnd {
				meta.bands = (yEnd - yStart + 3) / 4
				totalBands += meta.bands
				if xEnd > xStart {
					totalPatches += meta.bands * ((xEnd - xStart + 3) / 4)
				}
			}
			topEdge := edges[1] && needed.Min.Y <= 1 && needed.Max.Y > 0
			botEdge := edges[3] && needed.Min.Y <= v.height-1 && needed.Max.Y > v.height-2
			meta.hasEdges = topEdge || botEdge
		}
		metas[index] = meta
	}
	wantWorkers := min(c.workers, max(1, totalPatches/512))
	maxBandTasks := max(1, wantWorkers*2)
	chunk := 1
	if totalBands > maxBandTasks {
		chunk = (totalBands + maxBandTasks - 1) / maxBandTasks
	}
	var taskBuf [256]jxrWindowFilterTask
	tasks := taskBuf[:0]
	if estTasks := min(totalBands, maxBandTasks+len(views)) + len(views); estTasks > len(taskBuf) {
		tasks = make([]jxrWindowFilterTask, 0, estTasks)
	}
	for index := range views {
		meta := &metas[index]
		if meta.chroma {
			tasks = append(tasks, jxrWindowFilterTask{compIdx: uint8(index), kind: 2})
			continue
		}
		if meta.needed.Empty() {
			continue
		}
		step := chunk
		if meta.xEnd-meta.xStart < 128 && meta.bands > 1 {
			step = max(step, meta.bands)
		}
		for b := 0; b < meta.bands; b += step {
			end := min(b+step, meta.bands)
			tasks = append(tasks, jxrWindowFilterTask{compIdx: uint8(index), kind: 0, bandStart: b, bandEnd: end})
		}
		if meta.hasEdges {
			tasks = append(tasks, jxrWindowFilterTask{compIdx: uint8(index), kind: 1})
		}
	}
	if len(tasks) == 0 {
		return ctx.Err()
	}
	runTask := func(runCtx context.Context, idx int) error {
		t := tasks[idx]
		meta := &metas[t.compIdx]
		switch t.kind {
		case 0:
			for b := t.bandStart; b < t.bandEnd; b++ {
				if err := meta.view.filterComponentWindowBand(runCtx, meta.xStart, meta.xEnd, meta.yStart+b*4, meta.left0, meta.left1, meta.right0, meta.right1, pre); err != nil {
					return err
				}
			}
			return nil
		case 1:
			return meta.view.filterComponentWindowEdges(runCtx, meta.needed, meta.edges, meta.xStart, meta.xEnd, pre)
		default:
			return meta.view.filterChromaWindow(runCtx, meta.needed, meta.edges, pre)
		}
	}
	if w := resolveJXRWorkers(wantWorkers, len(tasks)); w > 1 {
		if err := runJXRWorkers(ctx, w, len(tasks), runTask); err != nil {
			return err
		}
		return ctx.Err()
	}
	for idx := range tasks {
		if err := runTask(ctx, idx); err != nil {
			return err
		}
	}
	return ctx.Err()
}

// filterWindowView 在单个分量视图上按真实硬分块或整区执行所需窗口重叠滤波，避免单核路径产生闭包堆分配
// 入参: ctx Context, h 局部布局, v 分量视图, index 分量下标, samples 样本级而非低通级, region 所需宏块矩形, edges 左上右下真实边缘, pre 是否预滤波
// 返回: error 邻域、数值范围或取消错误
func (c *jxrCoefficients) filterWindowView(ctx context.Context, h *jxrHeader, v *jxrComponentView, index int, samples bool, region image.Rectangle, edges [4]bool, pre bool) error {
	sx, sy := v.blockWidth*v.micro, v.blockHeight*v.micro
	needed := image.Rect(region.Min.X*sx, region.Min.Y*sy, region.Max.X*sx, region.Max.Y*sy)
	chroma := !samples && index != 0 && (c.plane.color == 1 || c.plane.color == 2)
	if h.hardTiles && (len(h.columns) > 2 || len(h.rows) > 2) {
		for row := 0; row+1 < len(h.rows); row++ {
			for column := 0; column+1 < len(h.columns); column++ {
				left, right := int(h.columns[column])*sx, int(h.columns[column+1])*sx
				top, bottom := int(h.rows[row])*sy, int(h.rows[row+1])*sy
				part := needed.Intersect(image.Rect(left, top, right, bottom))
				if part.Empty() {
					continue
				}
				local := *v
				local.width, local.height = right-left, bottom-top
				local.offset += (int(h.rows[row])*v.columns + int(h.columns[column])) * v.stride
				localEdges := [4]bool{column > 0 || edges[0], row > 0 || edges[1], column+2 < len(h.columns) || edges[2], row+2 < len(h.rows) || edges[3]}
				if err := local.filterComponentWindow(ctx, part.Sub(image.Pt(left, top)), localEdges, chroma, pre); err != nil {
					return err
				}
			}
		}
		return nil
	}
	return v.filterComponentWindow(ctx, needed, edges, chroma, pre)
}

// filterComponentWindow 在同一真实滤波分区内处理所需片，视图可保留原宏块行步幅而裁短水平范围
// 入参: ctx Context, needed 分量局部所需范围, edges 左上右下真实分区边缘, chroma 是否为子采样低通, pre 是否预滤波
// 返回: error 邻域、数值范围或取消错误
func (v *jxrComponentView) filterComponentWindow(ctx context.Context, needed image.Rectangle, edges [4]bool, chroma, pre bool) error {
	margin := 2
	if chroma {
		margin = 1
	}
	if !edges[0] && needed.Min.X < margin || !edges[1] && needed.Min.Y < margin || !edges[2] && needed.Max.X > v.width-margin || !edges[3] && needed.Max.Y > v.height-margin {
		return fmt.Errorf("%w: JPEG XR forward window halo", ErrInvalid)
	}
	if chroma {
		return v.filterChromaWindow(ctx, needed, edges, pre)
	}
	if needed.Empty() {
		return ctx.Err()
	}
	xStart := 2
	if needed.Min.X > 2 {
		xStart = 2 + ((needed.Min.X - 2) &^ 3)
	}
	xEnd := min(v.width-2, needed.Max.X)
	yStart := 2
	if needed.Min.Y > 2 {
		yStart = 2 + ((needed.Min.Y - 2) &^ 3)
	}
	yEnd := min(v.height-2, needed.Max.Y)
	left0 := edges[0] && needed.Min.X <= 0 && needed.Max.X > 0
	left1 := edges[0] && needed.Min.X <= 1 && needed.Max.X > 1
	right0 := edges[2] && needed.Min.X <= v.width-2 && needed.Max.X > v.width-2
	right1 := edges[2] && needed.Min.X <= v.width-1 && needed.Max.X > v.width-1
	for y := yStart; y < yEnd; y += 4 {
		if err := v.filterComponentWindowBand(ctx, xStart, xEnd, y, left0, left1, right0, right1, pre); err != nil {
			return err
		}
	}
	return v.filterComponentWindowEdges(ctx, needed, edges, xStart, xEnd, pre)
}

// filterComponentWindowEdges 在真实上下边界执行窗口水平四点边缘片与四角二乘二片重叠滤波
// 入参: ctx Context, needed 分量局部所需范围, edges 左上右下真实分区边缘, xStart, xEnd 水平起止范围, pre 是否预滤波
// 返回: error 数值范围或取消错误
func (v *jxrComponentView) filterComponentWindowEdges(ctx context.Context, needed image.Rectangle, edges [4]bool, xStart, xEnd int, pre bool) error {
	var edgeY [4]int
	edgeYCount := 0
	for edge, y := range [4]int{0, 1, v.height - 2, v.height - 1} {
		if edges[(edge/2)*2+1] && needed.Min.Y <= y && needed.Max.Y > y {
			edgeY[edgeYCount] = y
			edgeYCount++
		}
	}
	if edgeYCount != 0 && xStart < xEnd {
		for x := xStart; x < xEnd; x += 4 {
			if (x-xStart)&255 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			for idx := range edgeYCount {
				if err := v.filterPatch4(x, edgeY[idx], 4, 1, pre); err != nil {
					return err
				}
			}
		}
	}
	for row, y := range [2]int{0, v.height - 2} {
		for column, x := range [2]int{0, v.width - 2} {
			if edges[column*2] && edges[row*2+1] && image.Rect(x, y, x+2, y+2).Overlaps(needed) {
				if err := ctx.Err(); err != nil {
					return err
				}
				if err := v.filterPatch4(x, y, 2, 2, pre); err != nil {
					return err
				}
			}
		}
	}
	return ctx.Err()
}

// filterComponentWindowBand 在单个四行水平条带上执行窗口重叠滤波及左右边缘片，避免单核路径产生闭包堆分配
// 入参: ctx Context, xStart, xEnd 水平范围, y 条带起始行, left0, left1, right0, right1 左右真实边缘标志, pre 是否预滤波
// 返回: error 数值范围或取消错误
func (v *jxrComponentView) filterComponentWindowBand(ctx context.Context, xStart, xEnd, y int, left0, left1, right0, right1, pre bool) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	fastSample := v.xShift > 2 && v.micro == 4
	fastLow444 := v.micro == 1 && v.blockWidth == 4 && v.blockHeight == 4 && v.xShift == 2 && v.yShift == 2
	safeLong := v.wordBits == 0 || v.wordBits == 32
	data := v.data
	stride := v.stride
	xs := v.xShift
	xMask, yMask := int(v.masks&15), int(v.masks>>4)
	if fastSample {
		topBase := (y>>v.yShift)*v.columns*stride + v.offset + (y&yMask&^3)<<xs + 8
		botBase := ((y+2)>>v.yShift)*v.columns*stride + v.offset + ((y+2)&yMask&^3)<<xs
		if !pre && xStart < xEnd && xStart&3 == 2 {
			count := (xEnd - xStart + 3) / 4
			blocksPerMB := 1 << (xs - 2)
			for pos := 0; pos < count; {
				x := xStart + pos*4
				firstMB := x >> xs
				startSub := (x & xMask) >> 2
				done := jxrOverlap4x4BandInt32(data[topBase+firstMB*stride:], data[botBase+firstMB*stride:], stride, startSub, blocksPerMB, count-pos, safeLong)
				pos += done
				if pos < count {
					if err := v.filterPatch4x4(xStart+pos*4, y, false); err != nil {
						return err
					}
					pos++
				}
			}
		} else {
			for x := xStart; x < xEnd; x += 4 {
				x0 := (x>>xs)*stride + (x&xMask&^3)<<2 + 2
				x1 := ((x+2)>>xs)*stride + ((x+2)&xMask&^3)<<2
				i00, i01, i10, i11 := topBase+x0, topBase+x1, botBase+x0, botBase+x1
				s00 := data[i00 : i00+6]
				s01 := data[i01 : i01+6]
				s10 := data[i10 : i10+6]
				s11 := data[i11 : i11+6]
				if !pre && jxrOverlap4x4PatchInt32(s00, s01, s10, s11, safeLong) {
					continue
				}
				values := [16]int64{
					int64(s00[0]), int64(s00[1]), int64(s01[0]), int64(s01[1]),
					int64(s00[4]), int64(s00[5]), int64(s01[4]), int64(s01[5]),
					int64(s10[0]), int64(s10[1]), int64(s11[0]), int64(s11[1]),
					int64(s10[4]), int64(s10[5]), int64(s11[4]), int64(s11[5]),
				}
				if err := v.applyPatch4x4(&values, pre); err != nil {
					return err
				}
				s00[0], s00[1], s00[4], s00[5] = int32(values[0]), int32(values[1]), int32(values[4]), int32(values[5])
				s01[0], s01[1], s01[4], s01[5] = int32(values[2]), int32(values[3]), int32(values[6]), int32(values[7])
				s10[0], s10[1], s10[4], s10[5] = int32(values[8]), int32(values[9]), int32(values[12]), int32(values[13])
				s11[0], s11[1], s11[4], s11[5] = int32(values[10]), int32(values[11]), int32(values[14]), int32(values[15])
			}
		}
	} else if fastLow444 {
		topBase := (y>>2)*v.columns*stride + v.offset + 8
		botBase := ((y+2)>>2)*v.columns*stride + v.offset
		if !pre && xStart < xEnd && xStart&3 == 2 {
			count := (xEnd - xStart + 3) / 4
			for pos := 0; pos < count; {
				x := xStart + pos*4
				firstMB := x >> 2
				done := jxrOverlap4x4BandInt32(data[topBase+firstMB*stride:], data[botBase+firstMB*stride:], stride, 0, 1, count-pos, safeLong)
				pos += done
				if pos < count {
					if err := v.filterPatch4x4(xStart+pos*4, y, false); err != nil {
						return err
					}
					pos++
				}
			}
		} else {
			for x := xStart; x < xEnd; x += 4 {
				x0 := (x>>2)*stride + 2
				x1 := ((x + 2) >> 2) * stride
				i00, i01, i10, i11 := topBase+x0, topBase+x1, botBase+x0, botBase+x1
				s00 := data[i00 : i00+6]
				s01 := data[i01 : i01+6]
				s10 := data[i10 : i10+6]
				s11 := data[i11 : i11+6]
				if !pre && jxrOverlap4x4PatchInt32(s00, s01, s10, s11, safeLong) {
					continue
				}
				values := [16]int64{
					int64(s00[0]), int64(s00[1]), int64(s01[0]), int64(s01[1]),
					int64(s00[4]), int64(s00[5]), int64(s01[4]), int64(s01[5]),
					int64(s10[0]), int64(s10[1]), int64(s11[0]), int64(s11[1]),
					int64(s10[4]), int64(s10[5]), int64(s11[4]), int64(s11[5]),
				}
				if err := v.applyPatch4x4(&values, pre); err != nil {
					return err
				}
				s00[0], s00[1], s00[4], s00[5] = int32(values[0]), int32(values[1]), int32(values[4]), int32(values[5])
				s01[0], s01[1], s01[4], s01[5] = int32(values[2]), int32(values[3]), int32(values[6]), int32(values[7])
				s10[0], s10[1], s10[4], s10[5] = int32(values[8]), int32(values[9]), int32(values[12]), int32(values[13])
				s11[0], s11[1], s11[4], s11[5] = int32(values[10]), int32(values[11]), int32(values[14]), int32(values[15])
			}
		}
	} else {
		for x := xStart; x < xEnd; x += 4 {
			if err := v.filterPatch4x4(x, y, pre); err != nil {
				return err
			}
		}
	}
	if left0 {
		if err := v.filterPatch4(0, y, 1, 4, pre); err != nil {
			return err
		}
	}
	if left1 {
		if err := v.filterPatch4(1, y, 1, 4, pre); err != nil {
			return err
		}
	}
	if right0 {
		if err := v.filterPatch4(v.width-2, y, 1, 4, pre); err != nil {
			return err
		}
	}
	if right1 {
		if err := v.filterPatch4(v.width-1, y, 1, 4, pre); err != nil {
			return err
		}
	}
	return nil
}

// filterChromaWindow 执行所需色度低通预滤波或后滤波片及真实角部残差，人工邻域边缘不参与边缘运算
// 入参: ctx Context, needed 当前分量的所需低通矩形, edges 左上右下真实边缘, pre 是否执行预滤波
// 返回: error 邻域、数值或取消错误
func (v *jxrComponentView) filterChromaWindow(ctx context.Context, needed image.Rectangle, edges [4]bool, pre bool) error {
	if v.width < 4 || needed.Empty() || !needed.In(image.Rect(0, 0, v.width, v.height)) {
		return fmt.Errorf("%w: JPEG XR chroma filter window", ErrInvalid)
	}
	if err := v.chromaWindowCorners(ctx, needed, edges, -1); err != nil {
		return err
	}
	xStart := 1
	if needed.Min.X > 1 {
		xStart = 1 + ((needed.Min.X - 1) &^ 1)
	}
	xEnd := min(v.width-1, needed.Max.X)
	yStart := 1
	if needed.Min.Y > 1 {
		yStart = 1 + ((needed.Min.Y - 1) &^ 1)
	}
	yEnd := min(v.height-1, needed.Max.Y)
	leftEdge := edges[0] && needed.Min.X <= 0 && needed.Max.X > 0
	rightEdge := edges[2] && needed.Min.X <= v.width-1 && needed.Max.X > v.width-1
	fastChroma := v.xShift == 1 && v.micro == 1
	data := v.data
	stride := v.stride
	yMask := int(v.masks >> 4)
	safeLong := v.wordBits == 0 || v.wordBits == 32
	for y := yStart; y < yEnd; y += 2 {
		if err := ctx.Err(); err != nil {
			return err
		}
		if fastChroma && xStart < xEnd && xStart&1 == 1 {
			topBase := (y>>v.yShift)*v.columns*stride + v.offset + (y&yMask)<<1
			botBase := ((y+1)>>v.yShift)*v.columns*stride + v.offset + ((y+1)&yMask)<<1
			count := (xEnd - xStart + 1) / 2
			for pos := 0; pos < count; {
				mbOff := ((xStart + pos*2) >> 1) * stride
				var done int
				if pre {
					done = jxrPrefilter2x2BandInt32Scalar(data[topBase+mbOff:], data[botBase+mbOff:], stride, count-pos, safeLong)
				} else {
					done = jxrOverlap2x2BandInt32(data[topBase+mbOff:], data[botBase+mbOff:], stride, count-pos, safeLong)
				}
				pos += done
				if pos < count {
					if err := v.filterChromaPatch2x2(xStart+pos*2, y, pre); err != nil {
						return err
					}
					pos++
				}
			}
		} else {
			for x := xStart; x < xEnd; x += 2 {
				if err := v.filterChromaPatch2x2(x, y, pre); err != nil {
					return err
				}
			}
		}
		if leftEdge {
			if err := v.filterChromaPatch2(0, y, 1, 2, pre); err != nil {
				return err
			}
		}
		if rightEdge {
			if err := v.filterChromaPatch2(v.width-1, y, 1, 2, pre); err != nil {
				return err
			}
		}
	}
	var edgeY [2]int
	edgeYCount := 0
	for edge, y := range [2]int{0, v.height - 1} {
		if edges[edge*2+1] && needed.Min.Y <= y && needed.Max.Y > y {
			edgeY[edgeYCount] = y
			edgeYCount++
		}
	}
	if edgeYCount != 0 && xStart < xEnd {
		for x := xStart; x < xEnd; x += 2 {
			if (x-xStart)&127 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			for idx := range edgeYCount {
				if err := v.filterChromaPatch2(x, edgeY[idx], 2, 1, pre); err != nil {
					return err
				}
			}
		}
	}
	return v.chromaWindowCorners(ctx, needed, edges, 1)
}

// chromaWindowCorners 仅在所需真实角部转换或恢复相邻系数残差，保持标准有符号字长保护
// 入参: ctx Context, needed 所需低通矩形, edges 真实边缘, direction 减去相邻值为负一，恢复为一
// 返回: error 数值范围或取消错误
func (v *jxrComponentView) chromaWindowCorners(ctx context.Context, needed image.Rectangle, edges [4]bool, direction int64) error {
	for row, y := range [2]int{0, v.height - 1} {
		for column, x := range [2]int{0, v.width - 1} {
			if err := ctx.Err(); err != nil {
				return err
			}
			if !edges[column*2] || !edges[row*2+1] || !image.Pt(x, y).In(needed) {
				continue
			}
			neighbor := x + 1
			if column != 0 {
				neighbor = x - 1
			}
			value := v.at(x, y) + direction*v.at(neighbor, y)
			low, high := jxrWordBounds(v.wordBits == 32)
			if value < low || value > high {
				return fmt.Errorf("%w: JPEG XR %d-bit coefficient range", ErrInvalid, v.wordBits)
			}
			if value < -jxrCoefficientLimit || value > jxrCoefficientLimit {
				return jxrCoefficientRangeError("JPEG XR chroma corner coefficient range", value)
			}
			v.set(x, y, value)
		}
	}
	return nil
}
