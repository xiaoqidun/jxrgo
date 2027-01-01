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
	"sort"
)

// jxrCoefficientRows 提供单个局部块的连续宏块行，具体布局自行保留其频带和预测状态
type jxrCoefficientRows interface {
	readRow(context.Context, *jxrCoefficientImage, int) error
}

// jxrRegionRowOutput 保存逐行转换共用的原生输出、坐标及工作分量，不持有整个局部块样本
type jxrRegionRowOutput struct {
	source    *jxrRasterSource
	target    *Raster
	origin    image.Point
	region    image.Rectangle
	width     int
	height    int
	workers   int
	transform uint8
	alphaOnly bool
	valueBuf  [8]int64
	codeBuf   [8]uint32
	values    []int64
	codes     []uint32
	samples   *jxrUpsampleRows
	alphaRows *jxrStripAlphaRows
}

// jxrRegionInfo 保留原生数值及颜色元数据，建立网格对齐区域的零起点分量描述和存储预算
// 入参: original 原图信息, region 显示区域
// 返回: Info 区域信息, uint64 样本及元数据工作预算, error 区域或网格错误
func jxrRegionInfo(original Info, region image.Rectangle) (Info, uint64, error) {
	if region.Empty() || !region.In(original.Bounds) || len(original.Components) == 0 {
		return Info{}, 0, fmt.Errorf("%w: JPEG XR region bounds", ErrInvalid)
	}
	work := uint64(512) + uint64(len(original.Components))*256 + uint64(len(original.ICCProfile)) + uint64(len(original.EXIF)) + uint64(len(original.GPS)) + uint64(len(original.XMP)) + uint64(len(original.IPTC)) + jxrDescriptionWork(original.Description)
	if original.ColorEncoding != nil {
		work += 4
	}
	for _, component := range original.Components {
		sx, sy := int(component.XStep), int(component.YStep)
		if sx < 1 || sy < 1 || region.Min.X%sx != 0 || region.Max.X%sx != 0 || region.Min.Y%sy != 0 || region.Max.Y%sy != 0 {
			return Info{}, 0, fmt.Errorf("%w: JPEG XR region sampling alignment", ErrInvalid)
		}
		bytes := component.storageBytes()
		count := uint64(region.Dx()/sx) * uint64(region.Dy()/sy)
		if count > uint64(^uint(0)>>1)/bytes || count > (^uint64(0)-work)/bytes {
			return Info{}, 0, fmt.Errorf("%w: JPEG XR region sample storage", ErrLimit)
		}
		work += count * bytes
	}
	info := original
	info.Bounds = image.Rect(0, 0, region.Dx(), region.Dy())
	info.Components = cloneComponentInfo(original.Components)
	for index := range info.Components {
		component := &info.Components[index]
		component.Bounds = image.Rect(0, 0, region.Dx()/int(component.XStep), region.Dy()/int(component.YStep))
	}
	return info, work, nil
}

// jxrRegionPosition 将编码可见网格中的矩形映射到显示方向，保留半开边界
// 入参: bounds 原矩形, width, height 完整编码图像尺寸, transform 容器方向
// 返回: image.Rectangle 显示网格矩形
func jxrRegionPosition(bounds image.Rectangle, width, height int, transform uint8) image.Rectangle {
	x0, y0 := jxrRasterPosition(bounds.Min.X, bounds.Min.Y, width, height, transform)
	x1, y1 := jxrRasterPosition(bounds.Max.X-1, bounds.Max.Y-1, width, height, transform)
	return image.Rect(min(x0, x1), min(y0, y1), max(x0, x1)+1, max(y0, y1)+1)
}

// DecodeRegion 按显示方向逐块重建指定区域为原点归零的独立原生图像，不分配整幅系数图像
// region须非空、位于Info范围内且边界对齐各分量采样网格，仅解码相交分块及必要重叠邻域，NewDecoderAt按需读取
// 入参: ctx Context，nil采用Background, region 显示方向的像素区域
// 返回: *Raster 独立原生区域图像, error 区域、数据、能力、资源、取消或关闭错误
func (d *Decoder) DecodeRegion(ctx context.Context, region image.Rectangle) (*Raster, error) {
	if d == nil {
		return nil, ErrClosed
	}
	if ctx == nil {
		ctx = context.Background()
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	raster, err := d.decodeRegionLocked(ctx, region)
	if err != nil {
		return nil, wrapJXRError("Decoder.DecodeRegion", err)
	}
	return raster, nil
}

// decodeRegionLocked 在调用方持有锁时重建区域，供显式图像选择共用相同窗口及预算规则
// 入参: ctx 已规范化Context, region 显示方向区域
// 返回: *Raster 原生区域, error 区域、数据、资源、取消或关闭错误
func (d *Decoder) decodeRegionLocked(ctx context.Context, region image.Rectangle) (*Raster, error) {
	if d.closed {
		return nil, ErrClosed
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	d.bindInputContext(ctx)
	defer d.bindInputContext(nil)
	if len(d.data) == 0 {
		return nil, fmt.Errorf("%w: uninitialized decoder", ErrInvalid)
	}
	if d.source.container.uncompressed {
		return d.decodeUncompressedLocked(ctx, region, 0)
	}
	info, outputWork, err := jxrRegionInfo(d.info, region)
	if err != nil {
		return nil, err
	}
	sources := [2]jxrRasterSource{d.source}
	sources[0].alpha = nil
	sources[0].container.alpha = nil
	sources[0].container.alphaInput = nil
	sources[0].container.format.alpha = d.source.primary.alpha != nil
	if !sources[0].container.format.alpha {
		sources[0].container.format.premultiply = false
	}
	passes := 1
	if d.source.alpha != nil {
		passes++
		s := d.source.alpha
		sources[1] = jxrCodedSource(*s, d.source.container.alpha)
		sources[1].container.imageInput = d.source.container.alphaInput
		sources[1].container.transform = 0
		sources[1].setWorkers(d.workers)
	}
	retained := d.inputWork() + d.retainedHeaderWork() + uint64(len(d.info.Components))*128 + 3584
	if retained > d.limits.MaxMemoryBytes || outputWork > d.limits.MaxMemoryBytes-retained {
		return nil, &LimitError{Resource: "max memory bytes", Limit: d.limits.MaxMemoryBytes, Required: jxrSaturatedAdd(retained, outputWork), Detail: "JPEG XR region output memory"}
	}
	available := d.limits.MaxMemoryBytes - retained - outputWork
	for pass := range passes {
		source := &sources[pass]
		h := &source.primary.header
		bounds := source.regionTileRange(region, uint8(d.source.container.transform))
		for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
			for x := bounds.Min.X; x < bounds.Max.X; x++ {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
				selected, _, err := source.regionTile(y*(len(h.columns)-1) + x)
				if err != nil {
					return nil, err
				}
				if work := selected.regionDecodeWork(); work > min(available, uint64(^uint(0)>>1)) {
					return nil, &LimitError{Resource: "max memory bytes", Limit: d.limits.MaxMemoryBytes, Required: jxrSaturatedAdd(jxrSaturatedAdd(retained, outputWork), work), Detail: "JPEG XR region tile memory"}
				}
			}
		}
	}
	output, err := newRasterContext(ctx, info, Limits{MaxPixels: d.limits.MaxPixels, MaxMemoryBytes: outputWork})
	if err != nil {
		return nil, err
	}
	for pass := range passes {
		source := &sources[pass]
		h := &source.primary.header
		bounds := source.regionTileRange(region, uint8(d.source.container.transform))
		for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
			for x := bounds.Min.X; x < bounds.Max.X; x++ {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
				selected, coded, err := source.regionTile(y*(len(h.columns)-1) + x)
				if err != nil {
					return nil, err
				}
				if err := selected.copyRegionTile(ctx, output, coded.Min, region, int(h.width), int(h.height), uint8(d.source.container.transform), pass != 0, available); err != nil {
					return nil, err
				}
			}
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return output, nil
}

// regionTileRange 反映射显示区域并二分查找相交分块，不为未涉及的分块创建局部头部
// 入参: region 已校验的显示区域, transform 容器方向
// 返回: image.Rectangle 分块列行的半开范围
func (source *jxrRasterSource) regionTileRange(region image.Rectangle, transform uint8) image.Rectangle {
	h := &source.primary.header
	width, height := int(h.width), int(h.height)
	if transform&4 != 0 {
		width, height = height, width
	}
	inverse := [8]uint8{0, 1, 2, 3, 7, 5, 6, 4}
	coded := jxrRegionPosition(region, width, height, inverse[transform])
	x0 := sort.Search(len(h.columns)-1, func(n int) bool { return int(h.columns[n+1])*16-int(h.left) > coded.Min.X })
	x1 := sort.Search(len(h.columns)-1, func(n int) bool { return int(h.columns[n])*16-int(h.left) >= coded.Max.X })
	y0 := sort.Search(len(h.rows)-1, func(n int) bool { return int(h.rows[n+1])*16-int(h.top) > coded.Min.Y })
	y1 := sort.Search(len(h.rows)-1, func(n int) bool { return int(h.rows[n])*16-int(h.top) >= coded.Max.Y })
	return image.Rect(x0, y0, x1, y1)
}

// regionTile 建立目标原始分块及其必要相邻分块的局部视图，不复制或改写包字节
// 入参: tile 原码流中的分块编号
// 返回: jxrRasterSource 局部重建视图, image.Rectangle 目标分块的原编码可见区域, error 索引错误
func (source *jxrRasterSource) regionTile(tile int) (jxrRasterSource, image.Rectangle, error) {
	h := &source.primary.header
	columns, rows := len(h.columns)-1, len(h.rows)-1
	if columns < 1 || rows < 1 || tile < 0 || tile >= columns*rows {
		return jxrRasterSource{}, image.Rectangle{}, fmt.Errorf("%w: JPEG XR region tile index", ErrInvalid)
	}
	x, y := tile%columns, tile/columns
	x0, y0 := int(h.columns[x])*16, int(h.rows[y])*16
	x1, y1 := int(h.columns[x+1])*16, int(h.rows[y+1])*16
	coded := image.Rect(x0-int(h.left), y0-int(h.top), x1-int(h.left), y1-int(h.top)).Intersect(image.Rect(0, 0, int(h.width), int(h.height)))
	if coded.Empty() {
		return jxrRasterSource{}, coded, nil
	}
	selected := *source
	selected.primary.header = *h
	local := &selected.primary.header
	local.width, local.height, local.transform = uint64(coded.Dx()), uint64(coded.Dy()), 0
	local.left, local.top = uint32(coded.Min.X+int(h.left)-x0), uint32(coded.Min.Y+int(h.top)-y0)
	local.right, local.bottom = uint32(x1-x0-coded.Dx())-local.left, uint32(y1-y0-coded.Dy())-local.top
	local.columns, local.rows = []uint32{0, uint32((x1 - x0) / 16)}, []uint32{0, uint32((y1 - y0) / 16)}
	packets := 1
	if h.frequency {
		packets = 4 - int(source.primary.primary.bands)
	}
	if tile*packets > len(source.primary.packets)-packets {
		return jxrRasterSource{}, image.Rectangle{}, fmt.Errorf("%w: JPEG XR region packet storage", ErrInvalid)
	}
	selected.primary.packets = source.primary.packets[tile*packets : (tile+1)*packets : (tile+1)*packets]
	selected.container.width, selected.container.height, selected.container.transform = uint64(coded.Dx()), uint64(coded.Dy()), 0
	selected.container.profile, selected.container.encoding = nil, nil
	selected.container.colorHint = ColorHintNone
	upsample := (source.primary.primary.color == 1 || source.primary.primary.color == 2) && (h.color == 3 || h.color == 7)
	if columns*rows > 1 && (h.overlap != 0 && !h.hardTiles || upsample) {
		return source.regionNeighborhood(tile, selected, coded)
	}
	return selected, coded, nil
}

// copyRegionTile 重建单块并复制所需样本，局部图像引用不跨越下一块的分配
// 入参: ctx Context, target 区域输出, origin 分块编码网格原点, region 显示区域, width, height 原编码尺寸, transform 显示方向, alphaOnly 是否只复制独立透明度, maximum 单块工作预算
// 返回: error 重建、网格、样本或取消错误
func (source *jxrRasterSource) copyRegionTile(ctx context.Context, target *Raster, origin image.Point, region image.Rectangle, width, height int, transform uint8, alphaOnly bool, maximum uint64) error {
	if source.coefficientRegionRows() {
		return source.copyCoefficientRegionRows(ctx, target, origin, region, width, height, transform, alphaOnly, maximum)
	}
	stride := source.container.format.channels
	if source.container.format.alpha {
		stride++
	}
	units := (uint64(stride)*source.sampleBytes() + 7) / 8
	tile, err := source.decodeContext(ctx, uint64(source.container.width)*uint64(source.container.height)*units, maximum)
	if err != nil {
		return err
	}
	start, end := 0, len(tile.info.Components)
	if alphaOnly {
		if source.container.format.alpha {
			start = end - 1
		} else {
			end = 1
		}
	}
	for index := start; index < end; index++ {
		component, err := tile.component(index)
		if err != nil {
			return err
		}
		destination := index
		if alphaOnly {
			destination = len(target.info.Components) - 1
		}
		out := &target.planes[destination]
		info := target.info.Components[destination]
		sx, sy := int(component.info.XStep), int(component.info.YStep)
		x0, y0 := region.Min.X/int(info.XStep), region.Min.Y/int(info.YStep)
		src := component.source
		srcStride := src.channels
		if src.alpha {
			srcStride++
		}
		srcW, srcH := src.bounds.Dx(), src.bounds.Dy()
		outW, outH := out.bounds.Dx(), out.bounds.Dy()
		orgX, orgY := origin.X/sx, origin.Y/sy
		if transform == 0 {
			dstX0, dstY0 := orgX-x0, orgY-y0
			sx0, sy0 := max(0, -dstX0), max(0, -dstY0)
			sx1, sy1 := min(srcW, outW-dstX0), min(srcH, outH-dstY0)
			copyW := sx1 - sx0
			if copyW <= 0 || sy0 >= sy1 {
				continue
			}
			if src.words != nil {
				srcWords, dstWords := src.words, out.words
				if srcStride == 1 {
					for y := sy0; y < sy1; y++ {
						if err := ctx.Err(); err != nil {
							return err
						}
						from := y*srcW + sx0
						to := (y+dstY0)*outW + sx0 + dstX0
						copy(dstWords[to:to+copyW], srcWords[from:from+copyW])
					}
					continue
				}
				for y := sy0; y < sy1; y++ {
					if err := ctx.Err(); err != nil {
						return err
					}
					from := (y*srcW+sx0)*srcStride + component.index
					to := (y+dstY0)*outW + sx0 + dstX0
					for x := range copyW {
						dstWords[to+x] = srcWords[from+x*srcStride]
					}
				}
				continue
			}
			srcVals, dstVals := src.values, out.values
			if srcStride == 1 {
				for y := sy0; y < sy1; y++ {
					if err := ctx.Err(); err != nil {
						return err
					}
					from := y*srcW + sx0
					to := (y+dstY0)*outW + sx0 + dstX0
					copy(dstVals[to:to+copyW], srcVals[from:from+copyW])
				}
				continue
			}
			for y := sy0; y < sy1; y++ {
				if err := ctx.Err(); err != nil {
					return err
				}
				from := (y*srcW+sx0)*srcStride + component.index
				to := (y+dstY0)*outW + sx0 + dstX0
				for x := range copyW {
					dstVals[to+x] = srcVals[from+x*srcStride]
				}
			}
			continue
		}
		cw, ch := width/sx, height/sy
		if src.words != nil {
			srcWords, dstWords := src.words, out.words
			for y := range srcH {
				if err := ctx.Err(); err != nil {
					return err
				}
				rowOff := y*srcW*srcStride + component.index
				for x := range srcW {
					px, py := jxrRasterPosition(x+orgX, y+orgY, cw, ch, transform)
					px, py = px-x0, py-y0
					if uint(px) >= uint(outW) || uint(py) >= uint(outH) {
						continue
					}
					dstWords[py*outW+px] = srcWords[rowOff+x*srcStride]
				}
			}
			continue
		}
		srcVals, dstVals := src.values, out.values
		for y := range srcH {
			if err := ctx.Err(); err != nil {
				return err
			}
			rowOff := y*srcW*srcStride + component.index
			for x := range srcW {
				px, py := jxrRasterPosition(x+orgX, y+orgY, cw, ch, transform)
				px, py = px-x0, py-y0
				if uint(px) >= uint(outW) || uint(py) >= uint(outH) {
					continue
				}
				dstVals[py*outW+px] = srcVals[rowOff+x*srcStride]
			}
		}
	}
	return nil
}

// regionNeighborhood 保留原始分块预测边界并在目标块外扩展两宏块重叠重建邻域，仅裁剪输出描述
// 入参: tile 原分块编号, selected 目标分块视图, coded 原编码可见区域
// 返回: jxrRasterSource 含邻块的局部重建源, image.Rectangle 目标可见区域, error 索引错误
func (source *jxrRasterSource) regionNeighborhood(tile int, selected jxrRasterSource, coded image.Rectangle) (jxrRasterSource, image.Rectangle, error) {
	h := &source.primary.header
	columns := len(h.columns) - 1
	x, y := tile%columns, tile/columns
	x0 := sort.Search(len(h.columns)-1, func(n int) bool { return h.columns[n+1] > uint32(max(0, int(h.columns[x])-2)) })
	x1 := sort.Search(len(h.columns)-1, func(n int) bool { return h.columns[n] >= h.columns[x+1]+2 })
	y0 := sort.Search(len(h.rows)-1, func(n int) bool { return h.rows[n+1] > uint32(max(0, int(h.rows[y])-2)) })
	y1 := sort.Search(len(h.rows)-1, func(n int) bool { return h.rows[n] >= h.rows[y+1]+2 })
	packets := 1
	if h.frequency {
		packets = 4 - int(source.primary.primary.bands)
	}
	if x0 >= x1 || y0 >= y1 || x1-x0 > 5 || y1-y0 > 5 || (y1*columns)*packets > len(source.primary.packets) {
		return jxrRasterSource{}, image.Rectangle{}, fmt.Errorf("%w: JPEG XR region neighborhood index", ErrInvalid)
	}
	local := &selected.primary.header
	local.columns, local.rows = make([]uint32, x1-x0+1), make([]uint32, y1-y0+1)
	for n := range local.columns {
		local.columns[n] = h.columns[x0+n] - h.columns[x0]
	}
	for n := range local.rows {
		local.rows[n] = h.rows[y0+n] - h.rows[y0]
	}
	local.left, local.top = uint32(coded.Min.X+int(h.left))-h.columns[x0]*16, uint32(coded.Min.Y+int(h.top))-h.rows[y0]*16
	local.right = local.columns[len(local.columns)-1]*16 - local.left - uint32(coded.Dx())
	local.bottom = local.rows[len(local.rows)-1]*16 - local.top - uint32(coded.Dy())
	selected.primary.packets = make([]uint64, (x1-x0)*(y1-y0)*packets)
	for row := y0; row < y1; row++ {
		from := (row*columns + x0) * packets
		to := (row - y0) * (x1 - x0) * packets
		copy(selected.primary.packets[to:to+(x1-x0)*packets], source.primary.packets[from:from+(x1-x0)*packets])
	}
	return selected, coded, nil
}

// coefficientRegionRows 判定局部块能否逐行重建，额外熵状态和邻行窗口只在总容量较整块更小时采用
// 返回: bool 是否采用连续行系数及必要重叠邻域
func (source *jxrRasterSource) coefficientRegionRows() bool {
	s := &source.primary
	if source.alpha != nil || s.header.overlap > 2 || len(s.header.columns) < 2 || len(s.header.rows) < 2 || len(s.header.columns) > 6 || len(s.header.rows) > 6 {
		return false
	}
	multiple := len(s.header.columns) != 2 || len(s.header.rows) != 2
	color := source.container.format.color
	if color == 1 || color == 2 {
		if s.primary.color != color || s.header.left%2 != 0 || color == 1 && s.header.top%2 != 0 {
			return false
		}
	} else if (s.primary.color == 1 || s.primary.color == 2) && s.header.color != 3 && s.header.color != 7 {
		return false
	}
	if !multiple && s.header.overlap == 0 && !s.header.frequency && jxrUpsampleRowWork(s) == 0 {
		return true
	}
	work := jxrCoefficientRowWork(s)
	auxiliary := uint64(max(3, s.primary.channels, source.container.format.channels))*12 + 256
	return work <= ^uint64(0)-auxiliary && work+auxiliary < source.decodeWork()
}

// regionDecodeWork 计算局部块实际采用的重建工作，符合行条件时不计整块系数或临时样本图
// 返回: uint64 工作字节数，溢出返回最大值
func (source *jxrRasterSource) regionDecodeWork() uint64 {
	if !source.coefficientRegionRows() {
		return source.decodeWork()
	}
	work := jxrCoefficientRowWork(&source.primary)
	auxiliary := uint64(max(3, source.primary.primary.channels, source.container.format.channels))*12 + 256
	if work > ^uint64(0)-auxiliary {
		return ^uint64(0)
	}
	return work + auxiliary
}

// copyCoefficientRegionRows 逐行解码局部块全部选中包并校验熵与可见样本，仅向目标区域写入原生码值
// 入参: ctx Context, target 区域输出, origin 局部块编码原点, region 显示区域, width, height 原编码尺寸, transform 显示方向, alphaOnly 是否只复制独立透明度, maximum 当前块预算
// 返回: error 数据、数值、资源或取消错误
func (source *jxrRasterSource) copyCoefficientRegionRows(ctx context.Context, target *Raster, origin image.Point, region image.Rectangle, width, height int, transform uint8, alphaOnly bool, maximum uint64) error {
	if source.regionDecodeWork() > min(maximum, uint64(^uint(0)>>1)) {
		return fmt.Errorf("%w: JPEG XR region row memory", ErrLimit)
	}
	s := &source.primary
	frame := jxrRowReconstructionStream(s)
	var reader jxrCoefficientRows
	var err error
	if len(s.header.columns) != 2 || len(s.header.rows) != 2 {
		reader, err = newJXRNeighborhoodRows(ctx, source.container.image, s, maximum)
	} else if s.header.frequency {
		reader, err = newJXRFrequencyRows(ctx, source.container.image, s, 0, maximum)
	} else {
		reader, err = newJXRSpatialRows(ctx, source.container.image, s, 0, maximum)
	}
	if err != nil {
		return err
	}
	defer releaseJXRRowReader(reader)
	channels := max(3, s.primary.channels, source.container.format.channels)
	var output *jxrRegionRowOutput
	if cached := jxrRegionRowOutputPool.Get(); cached != nil {
		output = cached.(*jxrRegionRowOutput)
	} else {
		output = &jxrRegionRowOutput{}
	}
	*output = jxrRegionRowOutput{source: source, target: target, origin: origin, region: region, width: width, height: height, transform: transform, alphaOnly: alphaOnly}
	defer func() {
		*output = jxrRegionRowOutput{}
		jxrRegionRowOutputPool.Put(output)
	}()
	if channels <= len(output.valueBuf) {
		output.values = output.valueBuf[:channels]
		output.codes = output.codeBuf[:channels]
	} else {
		var pixelPool *jxrPixelScratch
		output.values, output.codes, pixelPool = getJXRPixelScratch(channels)
		defer putJXRPixelScratch(pixelPool)
	}
	if jxrUpsampleRowWork(&frame) != 0 {
		output.samples, err = newJXRUpsampleRows(ctx, &frame, maximum)
		if err != nil {
			return err
		}
		defer output.samples.release()
	}
	if err := walkJXRReconstructedRows(ctx, s, reader, maximum, output.accept); err != nil {
		return err
	}
	return output.finish(ctx)
}

// accept 将已完成后滤波的样本行交给必要色度邻域缓存，无垂直上采样时直接复制区域
// 入参: ctx Context, h 当前样本窗口, views 主分量样本, alpha 透明度样本, row 原块行号
// 返回: error 行缓存、样本转换、输出或取消错误
func (output *jxrRegionRowOutput) accept(ctx context.Context, h *jxrHeader, views []jxrComponentView, alpha *jxrComponentView, row int) error {
	if output.samples != nil {
		return output.samples.accept(ctx, jxrSampleRowOutput{region: output}, h, views, alpha, row)
	}
	return output.copy(ctx, h, views, alpha, row)
}

// finish 在熵和重建全部成功后刷新延迟的色度输出，不允许尾包失败返回部分图像
// 入参: ctx Context
// 返回: error 最后一行输出、数值或取消错误
func (output *jxrRegionRowOutput) finish(ctx context.Context) error {
	if output.samples != nil {
		return output.samples.finish(ctx, jxrSampleRowOutput{region: output})
	}
	return ctx.Err()
}

// copy 将完整重建行的可见原生码值复制到目标区域，并在存在独立透明度流时同步推进对应可见行
// 入参: ctx Context, h 当前样本窗口及目标行偏移, views 主平面样本, alpha 透明度视图, macroY 原块宏块行号
// 返回: error 输出数值、分量或取消错误
func (output *jxrRegionRowOutput) copy(ctx context.Context, h *jxrHeader, views []jxrComponentView, alpha *jxrComponentView, macroY int) error {
	if err := output.copyMain(ctx, h, views, alpha, macroY); err != nil {
		return err
	}
	if output.alphaRows != nil {
		s := &output.source.primary
		first, last := max(0, macroY*16-int(s.header.top)), min(int(s.header.height), (macroY+1)*16-int(s.header.top))
		if first < last {
			if err := output.alphaRows.copy(ctx, output, first, last); err != nil {
				return err
			}
		}
	}
	return ctx.Err()
}

// copyMain 将完整重建行的主图可见原生码值复制到目标区域，数值检查仍覆盖该块的全部可见样本
// 入参: ctx Context, h 当前样本窗口及目标行偏移, views 主平面样本, alpha 透明度视图, macroY 原块宏块行号
// 返回: error 输出数值、分量或取消错误
func (output *jxrRegionRowOutput) copyMain(ctx context.Context, h *jxrHeader, views []jxrComponentView, alpha *jxrComponentView, macroY int) error {
	if color := output.source.container.format.color; color == 1 || color == 2 {
		return output.copyNative(ctx, h, views, alpha, macroY)
	}
	if done, err := output.copyUnsignedFast(ctx, h, views, alpha, macroY); err != nil || done {
		return err
	}
	if done, err := output.copyFloat32Fast(ctx, h, views, alpha, macroY); err != nil || done {
		return err
	}
	if done, err := output.copyFloat16Fast(ctx, h, views, alpha, macroY); err != nil || done {
		return err
	}
	if done, err := output.copyUpsampledFast(ctx, h, views, alpha, macroY); err != nil || done {
		return err
	}
	source := output.source
	s := &source.primary
	target, origin, region := output.target, output.origin, output.region
	width, height, transform, alphaOnly := output.width, output.height, output.transform, output.alphaOnly
	values, codes := output.values, output.codes
	for y := range 16 {
		if err := ctx.Err(); err != nil {
			return err
		}
		visibleY := macroY*16 + y - int(s.header.top)
		if visibleY < 0 || visibleY >= int(s.header.height) {
			continue
		}
		for x := range int(s.header.width) {
			if x&1023 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			if err := jxrRasterSampleComponents(views, h, &s.primary, x, y, values); err != nil {
				return err
			}
			count, err := jxrRasterBitsComponents(h, &s.primary, source.container.format.number, values, false, codes)
			if err != nil {
				return err
			}
			if count != source.container.format.channels {
				return fmt.Errorf("%w: JPEG XR spatial region row channels", ErrInvalid)
			}
			alphaCode := uint32(0)
			if alpha != nil {
				sample := [1]int64{alpha.at(x+int(h.left), y+int(h.top))}
				var result [1]uint32
				if _, err := jxrRasterBitsComponents(h, s.alpha, source.container.format.number, sample[:], true, result[:]); err != nil {
					return err
				}
				alphaCode = result[0]
			}
			px, py := jxrRasterPosition(x+origin.X, visibleY+origin.Y, width, height, transform)
			if !image.Pt(px, py).In(region) {
				continue
			}
			at := (py-region.Min.Y)*region.Dx() + px - region.Min.X
			if !alphaOnly {
				for i := range count {
					target.planes[i].storeBits(at, codes[i])
				}
			}
			if alphaOnly && !source.container.format.alpha {
				alphaCode = codes[0]
			}
			if source.container.format.alpha || alphaOnly {
				target.planes[len(target.planes)-1].storeBits(at, alphaCode)
			}
		}
	}
	return ctx.Err()
}

// copyUpsampledFast 在无旋转的四二零或四二二上采样完整行路径上执行融合SIMD色度上采样并直写目标平面，支持交织透明度
// 入参: ctx Context, h 当前样本窗口及行偏移, views 主平面样本, alpha 透明度视图, macroY 原块宏块行号
// 返回: bool 是否已由快路径完成, error 数值范围或取消错误
func (output *jxrRegionRowOutput) copyUpsampledFast(ctx context.Context, h *jxrHeader, views []jxrComponentView, alpha *jxrComponentView, macroY int) (bool, error) {
	if output.transform != 0 || output.alphaOnly || output.alphaRows != nil {
		return false, nil
	}
	source := output.source
	s := &source.primary
	format := &source.container.format
	if format.alpha != (alpha != nil) {
		return false, nil
	}
	y0 := max(0, int(s.header.top)-macroY*16)
	y1 := min(16, int(s.header.top)+int(s.header.height)-macroY*16)
	if y0 >= y1 {
		return true, ctx.Err()
	}
	rowW := int(s.header.width)
	origin, region := output.origin, output.region
	py0 := macroY*16 + y0 - int(s.header.top) + origin.Y
	py1 := macroY*16 + y1 - int(s.header.top) + origin.Y
	if origin.X < region.Min.X || origin.X+rowW > region.Max.X || py0 < region.Min.Y || py1 > region.Max.Y {
		return false, nil
	}
	hLeft, hTop := int(h.left), int(h.top)
	uLayout, ok := checkJXRUpsampledFast(h, &s.primary, format.number, format.channels, views, hLeft, hTop+y0, rowW, y1-y0)
	if !ok {
		return false, nil
	}
	var aLayout jxrUnsignedViewLayout
	var aRing uint8
	var aRingRows [3]uint8
	var aOff, aRound, aHigh int64
	var aScale uint8
	hasAlpha := alpha != nil
	if hasAlpha {
		if s.alpha == nil || s.alpha.color != 0 || s.alpha.channels != 1 || format.number != jxrUnsigned || (s.header.depth == 2 && s.alpha.shift != 0) {
			return false, nil
		}
		var aOK bool
		aLayout, aRing, aRingRows, aOK = jxrCheckAlphaViewRing(alpha, hLeft, hTop+y0, rowW, y1-y0)
		if !aOK {
			return false, nil
		}
		aOff, _, aRound, aHigh, aScale = jxrUnsignedFastParams(s.header.depth, s.alpha.scaled)
	}
	target := output.target
	regionW, regionPixels := region.Dx(), region.Dx()*region.Dy()
	needPlanes := 3
	if hasAlpha {
		needPlanes = 4
	}
	if len(target.planes) < needPlanes {
		return false, nil
	}
	for i := range needPlanes {
		if target.planes[i].words != nil || len(target.planes[i].values) < regionPixels {
			return false, nil
		}
	}
	p0, p1, p2 := target.planes[0].values, target.planes[1].values, target.planes[2].values
	var pAlpha []uint16
	if hasAlpha {
		pAlpha = target.planes[len(target.planes)-1].values
	}
	xOff := origin.X - region.Min.X
	for y := y0; y < y1; y++ {
		if err := ctx.Err(); err != nil {
			return true, err
		}
		sy := y + hTop
		py := macroY*16 + y - int(s.header.top) + origin.Y
		dstBase := (py-region.Min.Y)*regionW + xOff
		for start := 0; start < rowW; start += 1024 {
			if start > 0 {
				if err := ctx.Err(); err != nil {
					return true, err
				}
			}
			seg := min(1024, rowW-start)
			if err := jxrWriteUpsampledPlanarRow(&uLayout, sy, hLeft+start, seg, dstBase+start, 1, p0, p1, p2); err != nil {
				return true, err
			}
		}
		if hasAlpha {
			aMacroRow := sy >> 4
			if aRing != 0 {
				aMacroRow = int(aRingRows[aMacroRow])
			}
			aRowBase := aMacroRow*aLayout.cols*aLayout.stride + aLayout.offset + (sy&12)<<4 + (sy&3)<<2
			aData, aStride := aLayout.data, aLayout.stride
			dstA := pAlpha[dstBase : dstBase+rowW]
			for x := range rowW {
				sx := hLeft + x
				av, aOK := jxrFastUnsignedGray1(int64(aData[aRowBase+(sx>>4)*aStride+(sx&12)<<2+(sx&3)]), aOff, aRound, aHigh, aScale)
				if !aOK {
					return true, fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
				}
				dstA[x] = av
			}
		}
	}
	return true, ctx.Err()
}

// copyUnsignedFast 在无旋转无子采样的无符号整数主流路径上将重建行直接写入目标区域平面切片
// 入参: ctx Context, h 当前样本窗口及行偏移, views 主平面样本, alpha 透明度视图, macroY 原块宏块行号
// 返回: bool 是否已由快路径完成, error 数值范围或取消错误
func (output *jxrRegionRowOutput) copyUnsignedFast(ctx context.Context, h *jxrHeader, views []jxrComponentView, alpha *jxrComponentView, macroY int) (bool, error) {
	if output.transform != 0 {
		return false, nil
	}
	source := output.source
	s := &source.primary
	y0 := max(0, int(s.header.top)-macroY*16)
	y1 := min(16, int(s.header.top)+int(s.header.height)-macroY*16)
	if y0 >= y1 {
		return true, ctx.Err()
	}
	rowW := int(s.header.width)
	format := &source.container.format
	spec, ok := makeJXRUnsignedFastSpec(h, &s.primary, format.number, format.channels, false)
	if !ok {
		return false, nil
	}
	if format.alpha != (alpha != nil) || output.alphaOnly && !format.alpha && (spec.color != 0 || spec.outChannels != 1) {
		return false, nil
	}
	hLeft, hTop := int(h.left), int(h.top)
	layout, ok := checkJXRUnsignedViews(views, spec.inChannels, hLeft, hTop+y0, rowW, y1-y0)
	if !ok {
		return false, nil
	}
	var aSpec jxrUnsignedFastSpec
	var aLayout jxrUnsignedViewLayout
	if alpha != nil {
		if s.alpha == nil {
			return false, nil
		}
		var aSpecOK, aViewOK bool
		aSpec, aSpecOK = makeJXRUnsignedFastSpec(h, s.alpha, format.number, 1, true)
		aLayout, aViewOK = checkJXRUnsignedViews([]jxrComponentView{*alpha}, 1, hLeft, hTop+y0, rowW, y1-y0)
		if !aSpecOK || !aViewOK {
			return false, nil
		}
	}
	target, origin, region := output.target, output.origin, output.region
	regionW, regionPixels := region.Dx(), region.Dx()*region.Dy()
	var p0, p1, p2, p3, pAlpha []uint16
	if !output.alphaOnly {
		if len(target.planes) < spec.outChannels {
			return false, nil
		}
		for i := range spec.outChannels {
			if target.planes[i].words != nil || len(target.planes[i].values) < regionPixels {
				return false, nil
			}
		}
		p0 = target.planes[0].values
		if spec.outChannels > 1 {
			p1 = target.planes[1].values
		}
		if spec.outChannels > 2 {
			p2 = target.planes[2].values
		}
		if spec.outChannels > 3 {
			p3 = target.planes[3].values
		}
	}
	if format.alpha || output.alphaOnly {
		if len(target.planes) == 0 {
			return false, nil
		}
		last := &target.planes[len(target.planes)-1]
		if last.words != nil || len(last.values) < regionPixels {
			return false, nil
		}
		pAlpha = last.values
	}
	writeStart := max(0, region.Min.X-origin.X)
	writeEnd := min(rowW, region.Max.X-origin.X)
	writeLen := writeEnd - writeStart
	hasAlpha := alpha != nil
	rowCount := y1 - y0
	if output.workers > 1 && rowCount >= 4 && rowW >= 256 {
		return true, output.copyUnsignedFastParallel(ctx, s, spec, layout, aSpec, aLayout, hasAlpha, hLeft, hTop, rowW, macroY, writeStart, writeEnd, writeLen, regionW, p0, p1, p2, p3, pAlpha, y0, rowCount)
	}
	for y := y0; y < y1; y++ {
		if err := output.copyUnsignedFastRow(ctx, s, &spec, layout, &aSpec, aLayout, hasAlpha, hLeft, hTop, rowW, macroY, writeStart, writeEnd, writeLen, regionW, p0, p1, p2, p3, pAlpha, y); err != nil {
			return true, err
		}
	}
	return true, ctx.Err()
}

// copyUnsignedFastParallel 在多核大宽度行带路径上并发转换无符号整数像素行，与单核路径分离避免规格结构逃逸
// 入参: ctx Context, s 主码流, spec 主平面参数, layout 主平面布局, aSpec 透明度参数, aLayout 透明度布局, hasAlpha 是否含透明度, hLeft, hTop 源起点, rowW 源宽, macroY 宏块行号, writeStart, writeEnd, writeLen 可见写区间, regionW 目标行宽, p0, p1, p2, p3, pAlpha 目标平面切片, y0 起始行, rowCount 行数
// 返回: error 数值范围或取消错误
func (output *jxrRegionRowOutput) copyUnsignedFastParallel(ctx context.Context, s *jxrStream, spec jxrUnsignedFastSpec, layout jxrUnsignedViewLayout, aSpec jxrUnsignedFastSpec, aLayout jxrUnsignedViewLayout, hasAlpha bool, hLeft, hTop, rowW, macroY, writeStart, writeEnd, writeLen, regionW int, p0, p1, p2, p3, pAlpha []uint16, y0, rowCount int) error {
	w := resolveJXRWorkers(output.workers, rowCount)
	if w <= 1 {
		for idx := range rowCount {
			if err := output.copyUnsignedFastRow(ctx, s, &spec, layout, &aSpec, aLayout, hasAlpha, hLeft, hTop, rowW, macroY, writeStart, writeEnd, writeLen, regionW, p0, p1, p2, p3, pAlpha, y0+idx); err != nil {
				return err
			}
		}
		return ctx.Err()
	}
	if err := runJXRWorkers(ctx, w, rowCount, func(runCtx context.Context, idx int) error {
		return output.copyUnsignedFastRow(runCtx, s, &spec, layout, &aSpec, aLayout, hasAlpha, hLeft, hTop, rowW, macroY, writeStart, writeEnd, writeLen, regionW, p0, p1, p2, p3, pAlpha, y0+idx)
	}); err != nil {
		return err
	}
	return ctx.Err()
}

// copyUnsignedFastRow 在无旋转无子采样的无符号整数路径上将单行重建样本写入目标平面切片，避免单核路径产生闭包堆分配
// 入参: ctx Context, s 主码流, spec 主平面快路径参数, layout 主平面视图布局, aSpec 透明度参数, aLayout 透明度布局, hasAlpha 是否含透明度, hLeft, hTop 源起点, rowW 源宽, macroY 宏块行号, writeStart, writeEnd, writeLen 可见写区间, regionW 目标行宽, p0, p1, p2, p3, pAlpha 目标平面切片, y 宏块内行号
// 返回: error 数值范围或取消错误
func (output *jxrRegionRowOutput) copyUnsignedFastRow(ctx context.Context, s *jxrStream, spec *jxrUnsignedFastSpec, layout jxrUnsignedViewLayout, aSpec *jxrUnsignedFastSpec, aLayout jxrUnsignedViewLayout, hasAlpha bool, hLeft, hTop, rowW, macroY, writeStart, writeEnd, writeLen, regionW int, p0, p1, p2, p3, pAlpha []uint16, y int) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	origin, region := output.origin, output.region
	sy := y + hTop
	py := macroY*16 + y - int(s.header.top) + origin.Y
	if py < region.Min.Y || py >= region.Max.Y || writeLen <= 0 {
		for start := 0; start < rowW; start += 1024 {
			if start > 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			seg := min(1024, rowW-start)
			if err := jxrCheckUnsignedRow(spec, layout, sy, hLeft+start, seg); err != nil {
				return err
			}
			if hasAlpha {
				if err := jxrCheckUnsignedRow(aSpec, aLayout, sy, hLeft+start, seg); err != nil {
					return err
				}
			}
		}
		return nil
	}
	for start := 0; start < writeStart; start += 1024 {
		if start > 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		seg := min(1024, writeStart-start)
		if err := jxrCheckUnsignedRow(spec, layout, sy, hLeft+start, seg); err != nil {
			return err
		}
		if hasAlpha {
			if err := jxrCheckUnsignedRow(aSpec, aLayout, sy, hLeft+start, seg); err != nil {
				return err
			}
		}
	}
	dstBase := (py-region.Min.Y)*regionW + writeStart + origin.X - region.Min.X
	for offX := 0; offX < writeLen; offX += 1024 {
		if offX > 0 || writeStart > 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		seg := min(1024, writeLen-offX)
		xLeft, dOff := hLeft+writeStart+offX, dstBase+offX
		if !output.alphaOnly {
			var d1, d2, d3 []uint16
			if p1 != nil {
				d1 = p1[dOff:]
			}
			if p2 != nil {
				d2 = p2[dOff:]
			}
			if p3 != nil {
				d3 = p3[dOff:]
			}
			if err := jxrWriteUnsignedPlanarRow(spec, layout, sy, xLeft, seg, p0[dOff:], d1, d2, d3); err != nil {
				return err
			}
			if hasAlpha {
				if err := jxrWriteUnsignedPlanarRow(aSpec, aLayout, sy, xLeft, seg, pAlpha[dOff:], nil, nil, nil); err != nil {
					return err
				}
			}
		} else if !hasAlpha {
			if err := jxrWriteUnsignedPlanarRow(spec, layout, sy, xLeft, seg, pAlpha[dOff:], nil, nil, nil); err != nil {
				return err
			}
		} else {
			if err := jxrCheckUnsignedRow(spec, layout, sy, xLeft, seg); err != nil {
				return err
			}
			if err := jxrWriteUnsignedPlanarRow(aSpec, aLayout, sy, xLeft, seg, pAlpha[dOff:], nil, nil, nil); err != nil {
				return err
			}
		}
	}
	for start := writeEnd; start < rowW; start += 1024 {
		if err := ctx.Err(); err != nil {
			return err
		}
		seg := min(1024, rowW-start)
		if err := jxrCheckUnsignedRow(spec, layout, sy, hLeft+start, seg); err != nil {
			return err
		}
		if hasAlpha {
			if err := jxrCheckUnsignedRow(aSpec, aLayout, sy, hLeft+start, seg); err != nil {
				return err
			}
		}
	}
	return nil
}

// copyFloat32Fast 在无旋转无子采样的三十二位浮点路径上将重建行直接写入目标平面words切片
// 入参: ctx Context, h 当前样本窗口及行偏移, views 主平面样本, alpha 透明度视图, macroY 原块宏块行号
// 返回: bool 是否已由浮点快路径完成, error 数值范围或取消错误
func (output *jxrRegionRowOutput) copyFloat32Fast(ctx context.Context, h *jxrHeader, views []jxrComponentView, alpha *jxrComponentView, macroY int) (bool, error) {
	if output.transform != 0 || output.alphaOnly {
		return false, nil
	}
	source := output.source
	s := &source.primary
	format := &source.container.format
	if format.number != jxrFloat || h.depth != 7 || s.primary.mantissa > 23 || format.alpha != (alpha != nil) {
		return false, nil
	}
	if !((h.color == 0 && s.primary.color == 0 && s.primary.channels == 1 && format.channels == 1) || (h.color == 7 && s.primary.color == 3 && s.primary.channels == 3 && format.channels == 3)) {
		return false, nil
	}
	y0 := max(0, int(s.header.top)-macroY*16)
	y1 := min(16, int(s.header.top)+int(s.header.height)-macroY*16)
	if y0 >= y1 {
		return true, ctx.Err()
	}
	rowW := int(s.header.width)
	origin, region := output.origin, output.region
	py0 := macroY*16 + y0 - int(s.header.top) + origin.Y
	py1 := macroY*16 + y1 - int(s.header.top) + origin.Y
	if origin.X < region.Min.X || origin.X+rowW > region.Max.X || py0 < region.Min.Y || py1 > region.Max.Y {
		return false, nil
	}
	hLeft, hTop := int(h.left), int(h.top)
	layout, ok := checkJXRUnsignedViews(views, s.primary.channels, hLeft, hTop+y0, rowW, y1-y0)
	if !ok {
		return false, nil
	}
	var aLayout jxrUnsignedViewLayout
	var aMantissa, aBias uint8
	var aScaled bool
	if alpha != nil {
		if s.alpha == nil || s.alpha.color != 0 || s.alpha.channels != 1 || s.alpha.mantissa > 23 {
			return false, nil
		}
		var aOK bool
		aLayout, aOK = checkJXRUnsignedViews([]jxrComponentView{*alpha}, 1, hLeft, hTop+y0, rowW, y1-y0)
		if !aOK {
			return false, nil
		}
		aMantissa, aBias, aScaled = s.alpha.mantissa, s.alpha.exponent, s.alpha.scaled
	}
	target := output.target
	regionW, regionPixels := region.Dx(), region.Dx()*region.Dy()
	needPlanes := format.channels
	if alpha != nil {
		needPlanes++
	}
	if len(target.planes) < needPlanes {
		return false, nil
	}
	for i := range needPlanes {
		if len(target.planes[i].words) < regionPixels {
			return false, nil
		}
	}
	p0 := target.planes[0].words
	var p1, p2, pAlpha []uint32
	if format.channels == 3 {
		p1, p2 = target.planes[1].words, target.planes[2].words
	}
	if alpha != nil {
		pAlpha = target.planes[len(target.planes)-1].words
	}
	data, vStride, vCols, vOffset := layout.data, layout.stride, layout.cols, layout.offset
	aData, aStride, aCols, aOffset := aLayout.data, aLayout.stride, aLayout.cols, aLayout.offset
	mantissa, bias, scaled := s.primary.mantissa, s.primary.exponent, s.primary.scaled
	f32Params := makeJXRFloat32PackParams(mantissa, bias, scaled, aMantissa, aBias, aScaled)
	f32AlphaParams := makeJXRFloat32PackParams(aMantissa, aBias, aScaled, 0, 0, false)
	xOff := origin.X - region.Min.X
	for y := y0; y < y1; y++ {
		if err := ctx.Err(); err != nil {
			return true, err
		}
		sy := y + hTop
		py := macroY*16 + y - int(s.header.top) + origin.Y
		dstBase := (py-region.Min.Y)*regionW + xOff
		rowBase := (sy>>4)*vCols*vStride + vOffset + (sy&12)<<4 + (sy&3)<<2
		aRowBase := 0
		if alpha != nil {
			aRowBase = (sy>>4)*aCols*aStride + aOffset + (sy&12)<<4 + (sy&3)<<2
		}
		for start := 0; start < rowW; start += 1024 {
			if start > 0 {
				if err := ctx.Err(); err != nil {
					return true, err
				}
			}
			n := min(1024, rowW-start)
			dOff := dstBase + start
			xBase := hLeft + start
			if h.color == 0 {
				d0 := p0[dOff : dOff+n]
				i := 0
				for ; i < n && (xBase+i)&3 != 0; i++ {
					sx := xBase + i
					v := int64(data[rowBase+(sx>>4)*vStride+(sx&12)<<2+(sx&3)])
					if scaled {
						v = (v + 3) >> 3
					}
					if v == -1<<31 {
						return true, fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
					}
					d0[i] = jxrFloat32BitsFast(v, mantissa, bias)
				}
				for i+4 <= n {
					sx := xBase + i
					idx := rowBase + (sx>>4)*vStride + (sx&12)<<2
					if sx&7 == 0 && i+8 <= n {
						if jxrPackFloat32Gray8(data[idx:], d0[i:i+8], &f32Params) {
							i += 8
							continue
						}
					}
					src := data[idx : idx+4]
					for k := range 4 {
						v := int64(src[k])
						if scaled {
							v = (v + 3) >> 3
						}
						if v == -1<<31 {
							return true, fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
						}
						d0[i+k] = jxrFloat32BitsFast(v, mantissa, bias)
					}
					i += 4
				}
				for ; i < n; i++ {
					sx := xBase + i
					v := int64(data[rowBase+(sx>>4)*vStride+(sx&12)<<2+(sx&3)])
					if scaled {
						v = (v + 3) >> 3
					}
					if v == -1<<31 {
						return true, fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
					}
					d0[i] = jxrFloat32BitsFast(v, mantissa, bias)
				}
			} else {
				d0, d1, d2 := p0[dOff:dOff+n], p1[dOff:dOff+n], p2[dOff:dOff+n]
				i := 0
				for ; i < n && (xBase+i)&3 != 0; i++ {
					sx := xBase + i
					idx := rowBase + (sx>>4)*vStride + (sx&12)<<2 + (sx & 3)
					v0, v1, v2 := int64(data[idx]), int64(data[idx+256]), int64(data[idx+512])
					t := -v1
					g := v0 - (t >> 1)
					r := t + g - ((v2 + 1) >> 1)
					b := v2 + r
					if ((uint64(t)+jxrInt32Bias)|(uint64(g)+jxrInt32Bias)|(uint64(r)+jxrInt32Bias)|(uint64(b)+jxrInt32Bias))>>32 != 0 {
						return true, fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
					}
					if scaled {
						r, g, b = (r+3)>>3, (g+3)>>3, (b+3)>>3
					}
					if r == -1<<31 || g == -1<<31 || b == -1<<31 {
						return true, fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
					}
					d0[i], d1[i], d2[i] = jxrFloat32BitsFast(r, mantissa, bias), jxrFloat32BitsFast(g, mantissa, bias), jxrFloat32BitsFast(b, mantissa, bias)
				}
				for i+4 <= n {
					sx := xBase + i
					idx := rowBase + (sx>>4)*vStride + (sx&12)<<2
					if sx&7 == 0 && i+8 <= n {
						if jxrPackFloat32PlanarRGB8(data[idx:], d0[i:i+8], d1[i:i+8], d2[i:i+8], &f32Params) {
							i += 8
							continue
						}
					}
					s0, s1, s2 := data[idx:idx+4], data[idx+256:idx+260], data[idx+512:idx+516]
					for k := range 4 {
						v0, v1, v2 := int64(s0[k]), int64(s1[k]), int64(s2[k])
						t := -v1
						g := v0 - (t >> 1)
						r := t + g - ((v2 + 1) >> 1)
						b := v2 + r
						if ((uint64(t)+jxrInt32Bias)|(uint64(g)+jxrInt32Bias)|(uint64(r)+jxrInt32Bias)|(uint64(b)+jxrInt32Bias))>>32 != 0 {
							return true, fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
						}
						if scaled {
							r, g, b = (r+3)>>3, (g+3)>>3, (b+3)>>3
						}
						if r == -1<<31 || g == -1<<31 || b == -1<<31 {
							return true, fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
						}
						d0[i+k], d1[i+k], d2[i+k] = jxrFloat32BitsFast(r, mantissa, bias), jxrFloat32BitsFast(g, mantissa, bias), jxrFloat32BitsFast(b, mantissa, bias)
					}
					i += 4
				}
				for ; i < n; i++ {
					sx := xBase + i
					idx := rowBase + (sx>>4)*vStride + (sx&12)<<2 + (sx & 3)
					v0, v1, v2 := int64(data[idx]), int64(data[idx+256]), int64(data[idx+512])
					t := -v1
					g := v0 - (t >> 1)
					r := t + g - ((v2 + 1) >> 1)
					b := v2 + r
					if ((uint64(t)+jxrInt32Bias)|(uint64(g)+jxrInt32Bias)|(uint64(r)+jxrInt32Bias)|(uint64(b)+jxrInt32Bias))>>32 != 0 {
						return true, fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
					}
					if scaled {
						r, g, b = (r+3)>>3, (g+3)>>3, (b+3)>>3
					}
					if r == -1<<31 || g == -1<<31 || b == -1<<31 {
						return true, fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
					}
					d0[i], d1[i], d2[i] = jxrFloat32BitsFast(r, mantissa, bias), jxrFloat32BitsFast(g, mantissa, bias), jxrFloat32BitsFast(b, mantissa, bias)
				}
			}
			if alpha != nil {
				da := pAlpha[dOff : dOff+n]
				i := 0
				for ; i < n && (xBase+i)&7 != 0; i++ {
					ax := xBase + i
					v := int64(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)])
					if aScaled {
						v = (v + 3) >> 3
					}
					if v == -1<<31 {
						return true, fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
					}
					da[i] = jxrFloat32BitsFast(v, aMantissa, aBias)
				}
				for i+8 <= n {
					ax := xBase + i
					aIdx := aRowBase + (ax>>4)*aStride + (ax&12)<<2
					if jxrPackFloat32Gray8(aData[aIdx:], da[i:i+8], &f32AlphaParams) {
						i += 8
						continue
					}
					for k := range 8 {
						ak := ax + k
						v := int64(aData[aRowBase+(ak>>4)*aStride+(ak&12)<<2+(ak&3)])
						if aScaled {
							v = (v + 3) >> 3
						}
						if v == -1<<31 {
							return true, fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
						}
						da[i+k] = jxrFloat32BitsFast(v, aMantissa, aBias)
					}
					i += 8
				}
				for ; i < n; i++ {
					ax := xBase + i
					v := int64(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)])
					if aScaled {
						v = (v + 3) >> 3
					}
					if v == -1<<31 {
						return true, fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
					}
					da[i] = jxrFloat32BitsFast(v, aMantissa, aBias)
				}
			}
		}
	}
	return true, ctx.Err()
}

// copyFloat16Fast 在无旋转无子采样的半精度浮点路径上将重建行向量化写入目标平面values切片
// 入参: ctx Context, h 当前样本窗口及行偏移, views 主平面样本, alpha 透明度视图, macroY 原块宏块行号
// 返回: bool 是否已由半精度浮点快路径完成, error 数值范围或取消错误
func (output *jxrRegionRowOutput) copyFloat16Fast(ctx context.Context, h *jxrHeader, views []jxrComponentView, alpha *jxrComponentView, macroY int) (bool, error) {
	if output.transform != 0 || output.alphaOnly {
		return false, nil
	}
	source := output.source
	s := &source.primary
	format := &source.container.format
	if format.number != jxrHalf || h.depth != 4 || format.alpha != (alpha != nil) {
		return false, nil
	}
	if !((h.color == 0 && s.primary.color == 0 && s.primary.channels == 1 && format.channels == 1) || (h.color == 7 && s.primary.color == 3 && s.primary.channels == 3 && format.channels == 3)) {
		return false, nil
	}
	y0 := max(0, int(s.header.top)-macroY*16)
	y1 := min(16, int(s.header.top)+int(s.header.height)-macroY*16)
	if y0 >= y1 {
		return true, ctx.Err()
	}
	rowW := int(s.header.width)
	origin, region := output.origin, output.region
	py0 := macroY*16 + y0 - int(s.header.top) + origin.Y
	py1 := macroY*16 + y1 - int(s.header.top) + origin.Y
	if origin.X < region.Min.X || origin.X+rowW > region.Max.X || py0 < region.Min.Y || py1 > region.Max.Y {
		return false, nil
	}
	hLeft, hTop := int(h.left), int(h.top)
	layout, ok := checkJXRUnsignedViews(views, s.primary.channels, hLeft, hTop+y0, rowW, y1-y0)
	if !ok {
		return false, nil
	}
	var aLayout jxrUnsignedViewLayout
	var aScaled bool
	if alpha != nil {
		if s.alpha == nil || s.alpha.color != 0 || s.alpha.channels != 1 {
			return false, nil
		}
		var aOK bool
		aLayout, aOK = checkJXRUnsignedViews([]jxrComponentView{*alpha}, 1, hLeft, hTop+y0, rowW, y1-y0)
		if !aOK {
			return false, nil
		}
		aScaled = s.alpha.scaled
	}
	target := output.target
	regionW, regionPixels := region.Dx(), region.Dx()*region.Dy()
	needPlanes := format.channels
	if alpha != nil {
		needPlanes++
	}
	if len(target.planes) < needPlanes {
		return false, nil
	}
	for i := range needPlanes {
		if target.planes[i].words != nil || len(target.planes[i].values) < regionPixels {
			return false, nil
		}
	}
	p0 := target.planes[0].values
	var p1, p2, pAlpha []uint16
	if format.channels == 3 {
		p1, p2 = target.planes[1].values, target.planes[2].values
	}
	if alpha != nil {
		pAlpha = target.planes[len(target.planes)-1].values
	}
	data, vStride, vCols, vOffset := layout.data, layout.stride, layout.cols, layout.offset
	aData, aStride, aCols, aOffset := aLayout.data, aLayout.stride, aLayout.cols, aLayout.offset
	scaled := s.primary.scaled
	xOff := origin.X - region.Min.X
	for y := y0; y < y1; y++ {
		if err := ctx.Err(); err != nil {
			return true, err
		}
		sy := y + hTop
		py := macroY*16 + y - int(s.header.top) + origin.Y
		dstBase := (py-region.Min.Y)*regionW + xOff
		rowBase := (sy>>4)*vCols*vStride + vOffset + (sy&12)<<4 + (sy&3)<<2
		aRowBase := 0
		if alpha != nil {
			aRowBase = (sy>>4)*aCols*aStride + aOffset + (sy&12)<<4 + (sy&3)<<2
		}
		for start := 0; start < rowW; start += 1024 {
			if start > 0 {
				if err := ctx.Err(); err != nil {
					return true, err
				}
			}
			n := min(1024, rowW-start)
			dOff := dstBase + start
			xBase := hLeft + start
			if h.color == 0 {
				d0 := p0[dOff : dOff+n]
				i := 0
				for ; i < n && (xBase+i)&7 != 0; i++ {
					sx := xBase + i
					d0[i] = jxrFloat16AssembleInt32(data[rowBase+(sx>>4)*vStride+(sx&12)<<2+(sx&3)], scaled)
				}
				for i+8 <= n {
					sx := xBase + i
					idx := rowBase + (sx>>4)*vStride + (sx&12)<<2
					if jxrPackFloat16Gray8(data[idx:], d0[i:i+8], scaled) {
						i += 8
						continue
					}
					for k := range 8 {
						sk := sx + k
						d0[i+k] = jxrFloat16AssembleInt32(data[rowBase+(sk>>4)*vStride+(sk&12)<<2+(sk&3)], scaled)
					}
					i += 8
				}
				for ; i < n; i++ {
					sx := xBase + i
					d0[i] = jxrFloat16AssembleInt32(data[rowBase+(sx>>4)*vStride+(sx&12)<<2+(sx&3)], scaled)
				}
			} else {
				d0, d1, d2 := p0[dOff:dOff+n], p1[dOff:dOff+n], p2[dOff:dOff+n]
				i := 0
				for ; i < n && (xBase+i)&7 != 0; i++ {
					sx := xBase + i
					idx := rowBase + (sx>>4)*vStride + (sx&12)<<2 + (sx & 3)
					v0, v1, v2 := int64(data[idx]), int64(data[idx+256]), int64(data[idx+512])
					t := -v1
					g := v0 - (t >> 1)
					r := t + g - ((v2 + 1) >> 1)
					b := v2 + r
					if ((uint64(t)+jxrInt32Bias)|(uint64(g)+jxrInt32Bias)|(uint64(r)+jxrInt32Bias)|(uint64(b)+jxrInt32Bias))>>32 != 0 {
						return true, fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
					}
					d0[i], d1[i], d2[i] = jxrFloat16AssembleInt32(int32(r), scaled), jxrFloat16AssembleInt32(int32(g), scaled), jxrFloat16AssembleInt32(int32(b), scaled)
				}
				for i+8 <= n {
					sx := xBase + i
					idx := rowBase + (sx>>4)*vStride + (sx&12)<<2
					if jxrPackFloat16PlanarRGB8(data[idx:], d0[i:i+8], d1[i:i+8], d2[i:i+8], scaled) {
						i += 8
						continue
					}
					for k := range 8 {
						sk := sx + k
						kIdx := rowBase + (sk>>4)*vStride + (sk&12)<<2 + (sk & 3)
						v0, v1, v2 := int64(data[kIdx]), int64(data[kIdx+256]), int64(data[kIdx+512])
						t := -v1
						g := v0 - (t >> 1)
						r := t + g - ((v2 + 1) >> 1)
						b := v2 + r
						if ((uint64(t)+jxrInt32Bias)|(uint64(g)+jxrInt32Bias)|(uint64(r)+jxrInt32Bias)|(uint64(b)+jxrInt32Bias))>>32 != 0 {
							return true, fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
						}
						d0[i+k], d1[i+k], d2[i+k] = jxrFloat16AssembleInt32(int32(r), scaled), jxrFloat16AssembleInt32(int32(g), scaled), jxrFloat16AssembleInt32(int32(b), scaled)
					}
					i += 8
				}
				for ; i < n; i++ {
					sx := xBase + i
					idx := rowBase + (sx>>4)*vStride + (sx&12)<<2 + (sx & 3)
					v0, v1, v2 := int64(data[idx]), int64(data[idx+256]), int64(data[idx+512])
					t := -v1
					g := v0 - (t >> 1)
					r := t + g - ((v2 + 1) >> 1)
					b := v2 + r
					if ((uint64(t)+jxrInt32Bias)|(uint64(g)+jxrInt32Bias)|(uint64(r)+jxrInt32Bias)|(uint64(b)+jxrInt32Bias))>>32 != 0 {
						return true, fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
					}
					d0[i], d1[i], d2[i] = jxrFloat16AssembleInt32(int32(r), scaled), jxrFloat16AssembleInt32(int32(g), scaled), jxrFloat16AssembleInt32(int32(b), scaled)
				}
			}
			if alpha != nil {
				da := pAlpha[dOff : dOff+n]
				i := 0
				for ; i < n && (xBase+i)&7 != 0; i++ {
					ax := xBase + i
					da[i] = jxrFloat16AssembleInt32(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)], aScaled)
				}
				for i+8 <= n {
					ax := xBase + i
					aIdx := aRowBase + (ax>>4)*aStride + (ax&12)<<2
					if jxrPackFloat16Gray8(aData[aIdx:], da[i:i+8], aScaled) {
						i += 8
						continue
					}
					for k := range 8 {
						ak := ax + k
						da[i+k] = jxrFloat16AssembleInt32(aData[aRowBase+(ak>>4)*aStride+(ak&12)<<2+(ak&3)], aScaled)
					}
					i += 8
				}
				for ; i < n; i++ {
					ax := xBase + i
					da[i] = jxrFloat16AssembleInt32(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)], aScaled)
				}
			}
		}
	}
	return true, ctx.Err()
}

// copyNative 按各原生分量采样网格转换已重建行，不进行色度插值、RGB转换或相位推断
// 入参: ctx Context, h 当前样本窗口, views 主平面样本视图, alpha 透明度视图, macroY 原块宏块行号
// 返回: error 输出数值、透明度布局或取消错误
func (output *jxrRegionRowOutput) copyNative(ctx context.Context, h *jxrHeader, views []jxrComponentView, alpha *jxrComponentView, macroY int) error {
	source, target := output.source, output.target
	s := &source.primary
	count := source.container.format.channels
	if source.container.format.alpha {
		count++
	}
	first := 0
	if output.alphaOnly {
		first = source.container.format.channels
	}
	for index := first; index < count; index++ {
		sx, sy := 1, 1
		if index > 0 && index < source.container.format.channels {
			sx = 2
			if source.container.format.color == 1 {
				sy = 2
			}
		}
		isAlpha := index == source.container.format.channels
		plane := &s.primary
		color := h.color
		if isAlpha {
			if alpha == nil || s.alpha == nil {
				return fmt.Errorf("%w: JPEG XR native row alpha plane", ErrInvalid)
			}
			plane, color = s.alpha, 0
		}
		if h.depth == 4 || h.depth == 7 || h.color == 8 && !isAlpha {
			return fmt.Errorf("%w: JPEG XR non-integer output", ErrUnsupported)
		}
		outCount, err := jxrOutputCount(h, plane, isAlpha)
		if err != nil {
			return err
		}
		if max(plane.channels, outCount) > 3 {
			return fmt.Errorf("%w: JPEG XR color output storage", ErrInvalid)
		}
		destination := index
		if output.alphaOnly {
			destination = len(target.info.Components) - 1
		}
		info, out := target.info.Components[destination], &target.planes[destination]
		for y := range 16 / sy {
			if err := ctx.Err(); err != nil {
				return err
			}
			visibleY := macroY*16/sy + y - int(s.header.top)/sy
			if visibleY < 0 || visibleY >= int(s.header.height)/sy {
				continue
			}
			for x := range int(s.header.width) / sx {
				if x&1023 == 1023 {
					if err := ctx.Err(); err != nil {
						return err
					}
				}
				var values [3]int64
				valueIndex := index
				if isAlpha {
					values[0] = alpha.at(x+int(h.left), y+int(h.top))
					valueIndex = 0
				} else {
					values[index] = views[index].at(x+int(h.left)/sx, y+int(h.top)/sy)
				}
				if err := jxrIntegerOutputChecked(h, plane, values[:], color, outCount); err != nil {
					return err
				}
				px, py := jxrRasterPosition(x+output.origin.X/sx, visibleY+output.origin.Y/sy, output.width/sx, output.height/sy, output.transform)
				px, py = px-output.region.Min.X/int(info.XStep), py-output.region.Min.Y/int(info.YStep)
				if image.Pt(px, py).In(out.bounds) {
					out.storeBits(py*out.bounds.Dx()+px, uint32(values[valueIndex]))
				}
			}
		}
	}
	return ctx.Err()
}
