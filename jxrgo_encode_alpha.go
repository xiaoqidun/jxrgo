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
	"encoding/binary"
	"fmt"
	"image"
	"io"
	"math"
)

// jxrAlphaRowStorage 保存单遍行源的透明度码值，使用有界内存或调用方提供的暂存
type jxrAlphaRowStorage struct {
	storage     io.ReadWriteSeeker
	data        []byte
	buffer      []byte
	length      uint64
	position    uint64
	sampleBytes int
}

// jxrSeparateInput 保存独立透明度的真实样本、两个编码计划及共同常驻容量，不保存完整压缩结果
type jxrSeparateInput struct {
	primary Raster
	alpha   *Raster
	layout  [2]jxrStream
	output  [2]jxrStreamOutput
	working uint64
}

// jxrSeparateOutput 明确双流目录布局和前缀预算，将样本装载方式与压缩包提交分离
type jxrSeparateOutput struct {
	info         Info
	layout       [2]jxrStream
	maximum      uint64
	prefixMemory uint64
	maxPixels    uint64
}

// jxrSeparateTileInput 保存有界双流提供器的独占元数据、编码计划和共用工作额度，不保存整幅样本
type jxrSeparateTileInput struct {
	file   jxrSeparateOutput
	info   [2]Info
	output [2]jxrStreamOutput
}

// encodeJXRSeparateAlpha 将颜色与透明度写入独立码流并返回独占JXR文件字节，单次精确拼接消除多余整包拷贝
// 入参: ctx Context, raster 原生图像, options 文件编码选项
// 返回: []byte 完整JXR文件, error 参数、精度、资源或取消错误
func encodeJXRSeparateAlpha(ctx context.Context, raster *Raster, options EncodeOptions) ([]byte, error) {
	return encodeJXRSeparateAlphaCore(ctx, nil, raster, options)
}

// encodeJXRSeparateAlphaTo 将颜色与透明度写入独立码流并流式拼装写出到目标输出流，消除容器封装整包拷贝
// 入参: ctx Context, w 目标输出流, raster 原生图像, options 文件编码选项
// 返回: error 参数、精度、资源、取消或写入错误
func encodeJXRSeparateAlphaTo(ctx context.Context, w io.Writer, raster *Raster, options EncodeOptions) error {
	_, err := encodeJXRSeparateAlphaCore(ctx, w, raster, options)
	return err
}

// encodeJXRSeparateAlphaCore 共用独立透明度流式容器写出与精确切片拼装
// 入参: ctx Context, w 非空时流式直写否则返回切片, raster 原生图像, options 文件编码选项
// 返回: []byte w为空时的独占JXR文件切片, error 参数、精度、资源、取消或写入错误
func encodeJXRSeparateAlphaCore(ctx context.Context, w io.Writer, raster *Raster, options EncodeOptions) ([]byte, error) {
	if err := checkJXREncodeOptions(options); err != nil {
		return nil, err
	}
	options = jxrResolveEncodeOptions(options)
	limits := options.Limits.normalized()
	inputWork, err := jxrRasterWork(raster, limits.MaxMemoryBytes)
	if err != nil {
		return nil, err
	}
	if !raster.info.Alpha || raster.info.Channels < 1 || len(raster.info.Components) != raster.info.Channels+1 {
		return nil, fmt.Errorf("%w: separate alpha source components", ErrInvalid)
	}
	identifier, format, err := jxrRasterIdentifier(raster.info, [16]byte{})
	if err != nil {
		return nil, err
	}
	primary := *raster
	primary.info.Alpha, primary.info.Premultiplied, primary.info.PixelFormat = false, false, ""
	primary.info.Components = primary.info.Components[:raster.info.Channels:raster.info.Channels]
	primaryWork, err := jxrRasterWork(&primary, limits.MaxMemoryBytes)
	if err != nil {
		return nil, err
	}
	if inputWork >= limits.MaxMemoryBytes {
		return nil, &LimitError{Resource: "separate alpha input memory", Limit: limits.MaxMemoryBytes, Required: jxrSaturatedAdd(inputWork, 1)}
	}
	alpha, err := newJXRAlphaRaster(ctx, raster, limits.MaxMemoryBytes-inputWork, limits.MaxPixels)
	if err != nil {
		return nil, err
	}
	alphaWork, err := jxrRasterWork(alpha, limits.MaxMemoryBytes-inputWork)
	if err != nil {
		return nil, err
	}
	additional := inputWork - primaryWork + alphaWork
	alphaOptions, alphaOptionsWork, err := jxrSeparateAlphaOptions(ctx, options, limits.MaxMemoryBytes-inputWork-alphaWork)
	if err != nil {
		return nil, err
	}
	if inputWork+alphaWork+alphaOptionsWork >= limits.MaxMemoryBytes {
		return nil, &LimitError{Resource: "separate alpha options memory", Limit: limits.MaxMemoryBytes, Required: jxrSaturatedAdd(inputWork+alphaWork+alphaOptionsWork, 1)}
	}
	mainOptions := options
	mainOptions.Format, mainOptions.SeparateAlpha, mainOptions.Alpha = FormatCodestream, false, nil
	mainOptions.Limits = limits
	mainOptions.Limits.MaxMemoryBytes -= additional + alphaOptionsWork
	main, mainOutput, err := makeJXREncodingPlan(ctx, &primary, &mainOptions)
	if err != nil {
		return nil, jxrPlanLimitError(err, mainOutput.stream.maxMemory, primaryWork)
	}
	if main.headerWork() >= mainOutput.stream.maxMemory {
		return nil, &LimitError{Resource: "separate alpha primary plan memory", Limit: mainOutput.stream.maxMemory, Required: jxrSaturatedAdd(main.headerWork(), 1)}
	}
	mainOutput.stream.maxMemory -= main.headerWork()
	mainEnc, mainHdr, _, _, _, err := encodeJXRNativePackets(ctx, &primary, main, mainOutput)
	if err != nil {
		return nil, err
	}
	defer mainEnc.close()
	mainSize := uint64(len(mainHdr)) + mainEnc.payloadBytes
	mainHeld := uint64(cap(mainHdr)) + mainEnc.payloadBytes
	settingsWork, err := mainOutput.stream.tileWork(ctx, limits.MaxMemoryBytes)
	if err != nil {
		return nil, err
	}
	retained := inputWork + alphaOptionsWork
	for _, amount := range []uint64{mainHeld, main.headerWork(), settingsWork} {
		if amount >= limits.MaxMemoryBytes-retained {
			return nil, &LimitError{Resource: "separate alpha retained primary memory", Limit: limits.MaxMemoryBytes, Required: jxrSaturatedAdd(retained, jxrSaturatedAdd(amount, 1))}
		}
		retained += amount
	}
	alphaOptions.Orientation, alphaOptions.Window = Orientation(main.header.transform), jxrHeaderWindow(&main.header)
	alphaOptions.Limits = limits
	alphaOptions.Limits.MaxMemoryBytes -= retained
	secondary, alphaOutput, err := makeJXREncodingPlan(ctx, alpha, &alphaOptions)
	if err != nil {
		return nil, jxrPlanLimitError(err, alphaOutput.stream.maxMemory, alphaWork)
	}
	prepareJXRSeparateAlphaPrimary(&secondary, &alphaOutput.stream)
	if secondary.headerWork() >= alphaOutput.stream.maxMemory {
		return nil, &LimitError{Resource: "separate alpha secondary plan memory", Limit: alphaOutput.stream.maxMemory, Required: jxrSaturatedAdd(secondary.headerWork(), 1)}
	}
	alphaOutput.stream.maxMemory -= secondary.headerWork()
	alphaEnc, alphaHdr, _, _, _, err := encodeJXRNativePackets(ctx, alpha, secondary, alphaOutput)
	if err != nil {
		return nil, err
	}
	defer alphaEnc.close()
	alphaSize := uint64(len(alphaHdr)) + alphaEnc.payloadBytes
	alphaHeld := uint64(cap(alphaHdr)) + alphaEnc.payloadBytes
	alphaSettings, err := alphaOutput.stream.tileWork(ctx, limits.MaxMemoryBytes)
	if err != nil {
		return nil, err
	}
	for _, amount := range []uint64{alphaWork, alphaHeld, secondary.headerWork(), alphaSettings, 32768} {
		if amount >= limits.MaxMemoryBytes-retained {
			return nil, &LimitError{Resource: "separate alpha container working memory", Limit: limits.MaxMemoryBytes, Required: jxrSaturatedAdd(retained, jxrSaturatedAdd(amount, 1))}
		}
		retained += amount
	}
	nextRetained, required, ok := jxrContainerMetadataRetained(retained, limits.MaxMemoryBytes, raster.info, &options)
	if !ok || nextRetained >= limits.MaxMemoryBytes {
		return nil, &LimitError{Resource: "separate alpha container metadata memory", Limit: limits.MaxMemoryBytes, Required: max(required, jxrSaturatedAdd(nextRetained, 1))}
	}
	retained = nextRetained
	c := jxrContainer{width: main.header.width, height: main.header.height, format: format, pixelFormat: identifier, transform: uint32(main.header.transform), profiles: main.profiles, imageBands: uint32(main.primary.bands), alphaBands: uint32(secondary.primary.bands)}
	c.setInfoMetadata(jxrWithContainerMetadata(raster.info, &options))
	prefixMem := limits.MaxMemoryBytes - retained
	exifNode, gpsNode, err := checkJXRContainerMetadataLayout(ctx, &c, limits.MaxPixels, prefixMem, true)
	if err != nil {
		return nil, err
	}
	channels := format.channels
	if format.alpha {
		channels++
	}
	if err := mainEnc.stream.checkProfileList(main.profiles, format.alpha, channels); err != nil {
		return nil, err
	}
	pw := newJXRBitWriter(ctx, mainOutput.stream.maxBytes, prefixMem)
	if pw.err != nil {
		return nil, pw.err
	}
	var offsets jxrContainerOffsets
	writeJXRContainerBytes(&pw, &c, true, true, &offsets, exifNode, gpsNode)
	if pw.err != nil {
		return nil, pw.err
	}
	prefix := pw.data
	maxOut := min(mainOutput.stream.maxBytes, uint64(math.MaxUint32))
	if mainSize > maxOut || uint64(len(prefix)) > maxOut-mainSize {
		return nil, &LimitError{Resource: "max output bytes", Limit: maxOut, Required: jxrSaturatedAdd(uint64(len(prefix)), mainSize), Detail: "separate alpha main stream size"}
	}
	pos := uint64(len(prefix)) + mainSize
	padMain := false
	if pos&1 != 0 {
		if pos >= maxOut {
			return nil, &LimitError{Resource: "max output bytes", Limit: maxOut, Required: jxrSaturatedAdd(pos, 1), Detail: "separate alpha alignment"}
		}
		pos++
		padMain = true
	}
	alphaOffset := pos
	if alphaSize > maxOut-pos {
		return nil, &LimitError{Resource: "max output bytes", Limit: maxOut, Required: jxrSaturatedAdd(pos, alphaSize), Detail: "separate alpha file size"}
	}
	totalBytes := pos + alphaSize
	binary.LittleEndian.PutUint32(prefix[offsets.imageSize:], uint32(mainSize))
	binary.LittleEndian.PutUint32(prefix[offsets.alphaOffset:], uint32(alphaOffset))
	binary.LittleEndian.PutUint32(prefix[offsets.alphaSize:], uint32(alphaSize))
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if w != nil {
		if err := writeEncoderOutput(ctx, w, prefix); err != nil {
			return nil, err
		}
		if err := writeEncoderOutput(ctx, w, mainHdr); err != nil {
			return nil, err
		}
		if err := mainEnc.writePayloadTo(ctx, w); err != nil {
			return nil, err
		}
		if padMain {
			if err := writeEncoderOutput(ctx, w, []byte{0}); err != nil {
				return nil, err
			}
		}
		if err := writeEncoderOutput(ctx, w, alphaHdr); err != nil {
			return nil, err
		}
		return nil, alphaEnc.writePayloadTo(ctx, w)
	}
	if totalBytes > prefixMem || totalBytes > uint64(^uint(0)>>1) {
		return nil, &LimitError{Resource: "max memory bytes", Limit: prefixMem, Required: totalBytes, Detail: "separate alpha file memory"}
	}
	out := make([]byte, 0, int(totalBytes))
	out = append(out, prefix...)
	out = append(out, mainHdr...)
	out = mainEnc.appendPayload(out)
	if padMain {
		out = append(out, 0)
	}
	out = append(out, alphaHdr...)
	out = alphaEnc.appendPayload(out)
	return out, ctx.Err()
}

// newJXRAlphaRaster 创建标准单平面独立透明度光栅，十位格式采用RGB输出及单分量内部主平面
// 入参: ctx Context, raster 原始图像, maxMemory 新图像字节上限, maxPixels 像素上限
// 返回: *Raster 单平面独立透明度光栅, error 参数、资源或取消错误
func newJXRAlphaRaster(ctx context.Context, raster *Raster, maxMemory, maxPixels uint64) (*Raster, error) {
	component, err := raster.component(raster.info.Channels)
	if err != nil {
		return nil, err
	}
	info := jxrAlphaRasterInfo(raster.Bounds(), component.Info())
	output, err := newRasterContext(ctx, info, Limits{MaxMemoryBytes: maxMemory, MaxPixels: maxPixels})
	if err != nil {
		return nil, err
	}
	if err := copyJXRComponentRect(ctx, &output.planes[0], component, component.info.Bounds.Min.X, component.info.Bounds.Min.Y, info.Bounds.Dx(), info.Bounds.Dy()); err != nil {
		return nil, err
	}
	if info.Channels > 1 {
		srcPlane := &output.planes[0]
		width, height := info.Bounds.Dx(), info.Bounds.Dy()
		for index := 1; index < info.Channels; index++ {
			dstPlane := &output.planes[index]
			for y := range height {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
				copy(dstPlane.values[y*width:(y+1)*width], srcPlane.values[y*width:(y+1)*width])
			}
		}
	}
	return output, ctx.Err()
}

// jxrAlphaRasterInfo 共用单平面独立透明度的原生描述，十位输出采用标准RGB格式
// 入参: bounds 显示方向原生范围, component 透明度原生分量描述
// 返回: Info 独立透明度码流的原生描述，不包含或伪造样本存储
func jxrAlphaRasterInfo(bounds image.Rectangle, component ComponentInfo) Info {
	info := Info{Bounds: bounds, Channels: 1, ColorSpace: ColorGray, Components: []ComponentInfo{component}}
	if component.Precision == 10 {
		info.Channels, info.ColorSpace = 3, ColorRGB
		info.Components = []ComponentInfo{component, component, component}
	}
	return info
}

// jxrHeaderWindow 从已规划图像头提取当前有效窗口边距，用于同步独立透明度与主图的宏块网格
// 入参: h 已规划的图像头
// 返回: *WindowMargins 有效窗口边距副本
func jxrHeaderWindow(h *jxrHeader) *WindowMargins {
	return &WindowMargins{Top: uint8(h.top), Left: uint8(h.left), Bottom: uint8(h.bottom), Right: uint8(h.right)}
}

// jxrSeparateAlphaOptions 在预算内快照独立透明度单平面编码选项，同步展开质量预设，默认逐组继承主平面首分量及完整宏块索引
// 入参: ctx Context, o 原始文件编码选项, maximum 原配置与独占副本的共同容量上限
// 返回: EncodeOptions 独立透明度单平面选项, uint64 原配置与副本的保守常驻容量, error 资源或取消错误
func jxrSeparateAlphaOptions(ctx context.Context, o EncodeOptions, maximum uint64) (EncodeOptions, uint64, error) {
	alphaLossy := o.Lossy || o.Quality > 0 && o.Quality < 100
	p := PlaneOptions{Band: o.Band, Scaled: o.Scaled, Shift: o.Shift, Float: o.Float}
	var q *Quantization
	first := true
	if o.Alpha != nil {
		p = *o.Alpha
		if p.Quality > 0 && p.Quality < 100 {
			if p.Quantization == nil {
				p.Quantization = jxrQualityQuantization(p.Quality)
			}
			alphaLossy = true
		} else if p.Quality == 100 {
			alphaLossy = false
		}
		p.Quality = 0
		q, first = p.Quantization, false
	} else {
		q = o.Quantization
		if q == nil && o.Quality > 0 && o.Quality < 100 {
			q = jxrQualityQuantization(o.Quality)
		}
	}
	if !first && q != nil {
		if err := checkJXRAlphaQuantChannels(ctx, q); err != nil {
			return EncodeOptions{}, 0, err
		}
	}
	retained, err := jxrQuantizationWork(ctx, q, maximum)
	if err != nil {
		return EncodeOptions{}, 0, err
	}
	quantization, owned, err := snapshotJXRQuantization(ctx, q, maximum-retained, first)
	if err != nil {
		return EncodeOptions{}, 0, err
	}
	if p.Float != nil {
		value := *p.Float
		p.Float = &value
	}
	var window *WindowMargins
	if o.Window != nil {
		value := *o.Window
		window = &value
	}
	return EncodeOptions{Format: FormatCodestream, Layout: o.Layout, Overlap: o.Overlap, Orientation: o.Orientation, TileSize: o.TileSize,
		HardTiles: o.HardTiles, Lossy: alphaLossy, LegacyHighpassPrediction: o.LegacyHighpassPrediction, Workers: o.Workers,
		Band: p.Band, Trim: o.Trim, Scaled: p.Scaled, Shift: p.Shift, Float: p.Float, Quantization: quantization, Window: window, MaxOutputBytes: o.MaxOutputBytes}, retained + owned, ctx.Err()
}

// checkJXRAlphaQuantChannels 校验显式透明度量化配置的所有向量分量数不超过单通道
// 入参: ctx Context, q 透明度量化配置
// 返回: error 分量数错误或取消错误
func checkJXRAlphaQuantChannels(ctx context.Context, q *Quantization) error {
	if len(q.DC) > 1 || len(q.Lowpass) > 1 || len(q.Highpass) > 1 {
		return fmt.Errorf("%w: encode alpha quantization component count", ErrInvalid)
	}
	for index, tile := range q.Tiles {
		if index&1023 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		if len(tile.DC) > 1 {
			return fmt.Errorf("%w: encode alpha tile quantization component count", ErrInvalid)
		}
		for _, groups := range [2][][]uint8{tile.Lowpass, tile.Highpass} {
			for _, values := range groups {
				if len(values) > 1 {
					return fmt.Errorf("%w: encode alpha tile quantization component count", ErrInvalid)
				}
			}
		}
	}
	return ctx.Err()
}

// prepareJXRSeparateAlphaPrimary 将十位独立透明度码流的内部主平面收缩为单分量灰度并保留单通道量化配置
// 入参: layout 已建立的独立透明度单平面布局, output 含独占逐块量化表的输出计划
func prepareJXRSeparateAlphaPrimary(layout *jxrStream, output *jxrStreamOutput) {
	if layout.header.depth != 9 {
		return
	}
	layout.primary.color, layout.primary.channels = 0, 1
	if len(layout.primary.dcQuant) > 1 {
		layout.primary.dcQuant = layout.primary.dcQuant[:1:1]
	}
	if len(layout.primary.lpQuant) > 1 {
		layout.primary.lpQuant = layout.primary.lpQuant[:1:1]
	}
	if len(layout.primary.hpQuant) > 1 {
		layout.primary.hpQuant = layout.primary.hpQuant[:1:1]
	}
	for index := range output.tiles {
		q := &output.tiles[index].quant[0]
		if len(q.dc) > 1 {
			q.dc = q.dc[:1:1]
		}
		for g := range q.lp {
			if len(q.lp[g]) > 1 {
				q.lp[g] = q.lp[g][:1:1]
			}
		}
		for g := range q.hp {
			if len(q.hp[g]) > 1 {
				q.hp[g] = q.hp[g][:1:1]
			}
		}
	}
}

// makeJXRAlphaRowStorage 预留完整透明度缓存或固定大小I/O缓冲，不分配整幅颜色图像
// 入参: info 已规范化的原生描述, scratch 可选暂存, maximum 可用工作额度
// 返回: jxrAlphaRowStorage 透明度暂存, uint64 常驻额度, error 参数或资源错误
func makeJXRAlphaRowStorage(info Info, scratch io.ReadWriteSeeker, maximum uint64) (jxrAlphaRowStorage, uint64, error) {
	var result jxrAlphaRowStorage
	if !info.Alpha || info.Channels < 1 || len(info.Components) != info.Channels+1 {
		return result, 0, fmt.Errorf("%w: row alpha source components", ErrInvalid)
	}
	component := info.Components[info.Channels]
	if component.XStep != 1 || component.YStep != 1 {
		return result, 0, fmt.Errorf("%w: row alpha sample grid", ErrInvalid)
	}
	result.sampleBytes = 2
	if component.Precision == 32 {
		result.sampleBytes = 4
	}
	pixels := uint64(info.Bounds.Dx()) * uint64(info.Bounds.Dy())
	if pixels > uint64(^uint64(0)>>1)/uint64(result.sampleBytes) {
		return result, 0, &LimitError{Resource: "row alpha scratch extent", Limit: uint64(^uint64(0) >> 1), Required: jxrSaturatedMul(pixels, uint64(result.sampleBytes))}
	}
	result.length, result.storage = pixels*uint64(result.sampleBytes), scratch
	capacity := result.length
	if scratch != nil {
		capacity = min(capacity, 32768)
	}
	if maximum < 512 || capacity >= maximum-512 || capacity > uint64(^uint(0)>>1) {
		return result, 0, &LimitError{Resource: "row alpha scratch memory", Limit: maximum, Required: jxrSaturatedAdd(512, jxrSaturatedAdd(capacity, 1))}
	}
	if scratch == nil {
		result.data = make([]byte, int(capacity))
	} else {
		result.buffer = make([]byte, int(capacity))
	}
	return result, 512 + capacity, nil
}

// encodeJXRSeparateRows 复用主图行缓存，首遍暂存透明度，次遍不再读取原始行源
// 入参: ctx Context, w 文件输出, info 完整描述, source 共用行缓存, alpha 透明度暂存, options 文件选项
// 返回: error 参数、资源、源、暂存、取消或输出错误
func encodeJXRSeparateRows(ctx context.Context, w io.WriteSeeker, info Info, source *jxrRowInput, alpha *jxrAlphaRowStorage, options EncodeOptions) error {
	if info.ImageType&ImageTypePreview != 0 {
		return fmt.Errorf("%w: JPEG XR preview requires corresponding image", ErrInvalid)
	}
	info, retained, err := prepareJXRTileInfo(ctx, info, options)
	if err != nil {
		return err
	}
	_, _, err = encodeJXRSeparateRowsPreparedAt(ctx, w, info, retained, source, alpha, options, 8)
	return err
}

// encodeJXRSeparateRowsPreparedAt 复用已准备的描述与常驻额度，在指定目录起点单遍流式写入独立透明度图像
// 入参: ctx Context, w 文件输出, info 已准备原生描述, retained 常驻元数据额度, source 共用行缓存, alpha 透明度暂存, options 文件选项, directory 目录起点
// 返回: uint64 图像结束位置, uint64 当前目录链接位置, error 参数、资源、源、暂存、取消或输出错误
func encodeJXRSeparateRowsPreparedAt(ctx context.Context, w io.WriteSeeker, info Info, retained uint64, source *jxrRowInput, alpha *jxrAlphaRowStorage, options EncodeOptions, directory uint64) (uint64, uint64, error) {
	input, err := makeJXRSeparateTileInput(ctx, info, options, retained)
	if err != nil {
		return 0, 0, err
	}
	if alpha.storage != nil {
		if sameInterfaceTarget(w, alpha.storage) {
			return 0, 0, fmt.Errorf("%w: row alpha scratch aliases output", ErrInvalid)
		}
		if err := seekJXRImageOutput(ctx, alpha.storage, 0); err != nil {
			return 0, 0, err
		}
	}
	read := source.read
	source.read = func(ctx context.Context, y int, target *Raster) error {
		if err := read(ctx, y, target); err != nil {
			return err
		}
		return alpha.transfer(ctx, &source.row.planes[info.Channels], true)
	}
	return writeJXRSeparatePacketsAt(ctx, w, input.file, directory, func(index int, maximum uint64) error {
		if index == 1 {
			if source.next != source.height || alpha.position != alpha.length {
				return fmt.Errorf("%w: incomplete row alpha scratch", ErrInvalid)
			}
			if alpha.storage != nil {
				if err := seekJXRImageOutput(ctx, alpha.storage, 0); err != nil {
					return err
				}
			}
			alpha.position, source.next = 0, 0
			source.read = func(ctx context.Context, y int, target *Raster) error {
				return alpha.transfer(ctx, &target.planes[info.Channels], false)
			}
		}
		selected := input.output[index]
		selected.maxBytes, selected.rowOrder = maximum, true
		return encodeJXRProjectedTilesTo(ctx, w, input.file.info, input.info[index], &input.file.layout[index], selected, source.load, index == 1)
	})
}

// readJXRAlphaRowStorage 填满当前暂存片段，校验读取计数并限制无进展读取
// 入参: ctx Context, source 透明度暂存, target 本次完整片段
// 返回: error 读取协议、底层、截断或取消错误
func readJXRAlphaRowStorage(ctx context.Context, source io.Reader, target []byte) error {
	empty := 0
	for len(target) != 0 {
		if err := ctx.Err(); err != nil {
			return err
		}
		n, err := source.Read(target)
		if n < 0 || n > len(target) {
			return fmt.Errorf("%w: row alpha scratch read count", ErrInvalid)
		}
		target = target[n:]
		if len(target) == 0 {
			if err != nil && err != io.EOF {
				return err
			}
			return ctx.Err()
		}
		if err != nil {
			if err == io.EOF {
				return io.ErrUnexpectedEOF
			}
			return err
		}
		if n == 0 {
			empty++
			if empty == 100 {
				return io.ErrNoProgress
			}
		} else {
			empty = 0
		}
	}
	return ctx.Err()
}

// makeJXRSeparateInput 在共用预算内建立主图视图和标准单平面独立透明度副本
// 入参: ctx Context, raster 原生图像, options 已校验文件选项
// 返回: jxrSeparateInput 常驻输入和编码计划, error 参数、能力、资源或取消错误
func makeJXRSeparateInput(ctx context.Context, raster *Raster, options EncodeOptions) (jxrSeparateInput, error) {
	options = jxrResolveEncodeOptions(options)
	var result jxrSeparateInput
	limits := options.Limits.normalized()
	inputWork, err := jxrRasterWork(raster, limits.MaxMemoryBytes)
	if err != nil {
		return result, err
	}
	if !raster.info.Alpha || raster.info.Channels < 1 || len(raster.info.Components) != raster.info.Channels+1 {
		return result, fmt.Errorf("%w: separate alpha source components", ErrInvalid)
	}
	if _, _, err := jxrRasterIdentifier(raster.info, [16]byte{}); err != nil {
		return result, err
	}
	if inputWork >= limits.MaxMemoryBytes || 32768 >= limits.MaxMemoryBytes-inputWork {
		return result, &LimitError{Resource: "separate alpha input memory", Limit: limits.MaxMemoryBytes, Required: jxrSaturatedAdd(inputWork, 32769)}
	}
	working, required, ok := jxrContainerMetadataRetained(inputWork+32768, limits.MaxMemoryBytes, raster.info, &options)
	if !ok || working >= limits.MaxMemoryBytes {
		return result, &LimitError{Resource: "separate alpha metadata memory", Limit: limits.MaxMemoryBytes, Required: max(required, jxrSaturatedAdd(working, 1))}
	}
	result.working = working
	result.primary = *raster
	result.primary.info.Alpha, result.primary.info.Premultiplied, result.primary.info.PixelFormat = false, false, ""
	result.primary.info.Components = result.primary.info.Components[:raster.info.Channels:raster.info.Channels]
	result.alpha, err = newJXRAlphaRaster(ctx, raster, limits.MaxMemoryBytes-result.working, limits.MaxPixels)
	if err != nil {
		return result, err
	}
	alphaWork, err := jxrRasterWork(result.alpha, limits.MaxMemoryBytes-result.working)
	if err != nil {
		return result, err
	}
	if alphaWork >= limits.MaxMemoryBytes-result.working {
		return result, &LimitError{Resource: "separate alpha copy memory", Limit: limits.MaxMemoryBytes, Required: jxrSaturatedAdd(result.working, jxrSaturatedAdd(alphaWork, 1))}
	}
	result.working += alphaWork
	mainOptions := options
	mainOptions.Format, mainOptions.SeparateAlpha, mainOptions.Alpha = FormatCodestream, false, nil
	alphaOptions, alphaOptionsWork, err := jxrSeparateAlphaOptions(ctx, options, limits.MaxMemoryBytes-result.working)
	if err != nil {
		return result, err
	}
	result.working += alphaOptionsWork
	if result.working >= limits.MaxMemoryBytes {
		return result, &LimitError{Resource: "separate alpha metadata memory", Limit: limits.MaxMemoryBytes, Required: jxrSaturatedAdd(result.working, 1)}
	}
	for index, source := range [2]*Raster{&result.primary, result.alpha} {
		selected := mainOptions
		if index == 1 {
			selected = alphaOptions
			selected.Orientation, selected.Window = Orientation(result.layout[0].header.transform), jxrHeaderWindow(&result.layout[0].header)
		}
		sourceWork, err := jxrRasterWork(source, limits.MaxMemoryBytes)
		if err != nil {
			return result, err
		}
		selected.Limits = limits
		selected.Limits.MaxMemoryBytes -= result.working - sourceWork
		layout, output, err := makeJXREncodingPlan(ctx, source, &selected)
		if err != nil {
			return result, jxrPlanLimitError(err, output.stream.maxMemory, sourceWork)
		}
		if index == 1 {
			prepareJXRSeparateAlphaPrimary(&layout, &output.stream)
		}
		settingsWork, err := output.stream.tileWork(ctx, limits.MaxMemoryBytes-result.working)
		if err != nil {
			return result, err
		}
		for _, amount := range [2]uint64{layout.headerWork(), settingsWork} {
			if amount >= limits.MaxMemoryBytes-result.working {
				return result, &LimitError{Resource: "separate alpha plan memory", Limit: limits.MaxMemoryBytes, Required: jxrSaturatedAdd(result.working, jxrSaturatedAdd(amount, 1))}
			}
			result.working += amount
		}
		result.layout[index], result.output[index] = layout, output.stream
	}
	for index, source := range [2]*Raster{&result.primary, result.alpha} {
		sourceWork, err := jxrRasterWork(source, limits.MaxMemoryBytes)
		if err != nil {
			return result, err
		}
		result.output[index].maxMemory = limits.MaxMemoryBytes - result.working + sourceWork
	}
	return result, ctx.Err()
}

// writeJXRSeparateFileAt 在指定目录位置写出真实双码流，将目录地址回填为全文件坐标且不重复非首图文件头
// 入参: ctx Context, w 当前可定位输出, raster 原生图像, options 当前图像已合并的选项, directory 当前目录位置，首图为八
// 返回: uint64 图像结束位置, uint64 当前目录链接位置, error 参数、资源、取消、定位或写入错误
func writeJXRSeparateFileAt(ctx context.Context, w io.WriteSeeker, raster *Raster, options EncodeOptions, directory uint64) (uint64, uint64, error) {
	if directory < 8 || directory&1 != 0 || directory > math.MaxUint32 {
		return 0, 0, fmt.Errorf("%w: incremental separate alpha directory position", ErrInvalid)
	}
	input, err := makeJXRSeparateInput(ctx, raster, options)
	if err != nil {
		return 0, 0, err
	}
	limits := options.Limits.normalized()
	file := jxrSeparateOutput{info: jxrWithContainerMetadata(raster.info, &options), layout: input.layout, maximum: input.output[0].maxBytes, prefixMemory: limits.MaxMemoryBytes - input.working, maxPixels: limits.MaxPixels}
	return writeJXRSeparatePacketsAt(ctx, w, file, directory, func(index int, maximum uint64) error {
		source := &input.primary
		if index == 1 {
			source = input.alpha
		}
		selected := input.output[index]
		selected.maxBytes = maximum
		return encodeJXRCodestreamTo(ctx, w, source, input.layout[index], selected)
	})
}

// writeJXRSeparatePacketsAt 共用双流文件前缀、偶数边界及三个字段的全文件回填，具体样本源由编码器提供
// 入参: ctx Context, w 当前可定位输出, file 双流布局和资源, directory 当前目录位置, encode 按序提交主图或透明度包的编码器
// 返回: uint64 图像结束位置, uint64 当前目录链接位置, error 元数据、资源、取消或I/O错误
func writeJXRSeparatePacketsAt(ctx context.Context, w io.WriteSeeker, file jxrSeparateOutput, directory uint64, encode func(int, uint64) error) (uint64, uint64, error) {
	if directory < 8 || directory&1 != 0 || directory > math.MaxUint32 || encode == nil {
		return 0, 0, fmt.Errorf("%w: incremental separate alpha directory position", ErrInvalid)
	}
	delta := directory - 8
	localMaximum := min(file.maximum, uint64(math.MaxUint32)-delta)
	maximum := delta + localMaximum
	header, offsets, err := makeJXRFilePrefixParts(ctx, file.info, &file.layout[0], &file.layout[1], file.maxPixels, localMaximum, file.prefixMemory)
	if err != nil {
		return 0, 0, err
	}
	link, err := relocateJXRImageDirectory(header, directory)
	if err != nil {
		return 0, 0, err
	}
	position, err := w.Seek(0, io.SeekCurrent)
	if err != nil {
		return 0, 0, err
	}
	wanted := int64(directory)
	if directory == 8 {
		wanted = 0
	}
	if position != wanted {
		return 0, 0, fmt.Errorf("%w: incremental separate alpha output position", ErrInvalid)
	}
	start := delta + uint64(len(header))
	if start >= maximum {
		return 0, 0, &LimitError{Resource: "incremental separate alpha file capacity", Limit: maximum, Required: jxrSaturatedAdd(start, 1)}
	}
	if directory != 8 {
		header = header[8:]
	}
	if err := writeEncoderOutput(ctx, w, header); err != nil {
		return 0, 0, err
	}
	header = nil
	var starts, sizes [2]uint64
	for index := range 2 {
		if start >= maximum {
			return 0, 0, &LimitError{Resource: "incremental separate alpha stream capacity", Limit: maximum, Required: jxrSaturatedAdd(start, 1)}
		}
		starts[index] = start
		if err := encode(index, maximum-start); err != nil {
			return 0, 0, err
		}
		if err := ctx.Err(); err != nil {
			return 0, 0, err
		}
		end, err := w.Seek(0, io.SeekCurrent)
		if err != nil {
			return 0, 0, err
		}
		if end < 0 || uint64(end) < start || uint64(end) > maximum {
			return 0, 0, fmt.Errorf("%w: incremental separate alpha output extent", ErrInvalid)
		}
		sizes[index] = uint64(end) - start
		start = uint64(end)
		if index == 0 && start&1 != 0 {
			if start == maximum {
				return 0, 0, &LimitError{Resource: "incremental separate alpha alignment", Limit: maximum, Required: jxrSaturatedAdd(start, 1)}
			}
			if err := writeEncoderOutput(ctx, w, []byte{0}); err != nil {
				return 0, 0, err
			}
			start++
		}
	}
	if err := patchJXRSeparateAlphaFields(ctx, w, delta, offsets, sizes[0], starts[1], sizes[1], start); err != nil {
		return 0, 0, err
	}
	return start, link, nil
}

// patchJXRSeparateAlphaFields 回填独立透明度双码流容器中的主图长度、透明偏移与透明长度并恢复输出位置
// 入参: ctx 已规范化Context, w 可定位输出, delta 目录相对首图基准的增量, offsets 字段局部偏移, mainSize 主流字节数, alphaStart 透明流绝对起点, alphaSize 透明流字节数, endPos 回填后恢复的流末尾
// 返回: error 定位、写入或取消错误
func patchJXRSeparateAlphaFields(ctx context.Context, w io.WriteSeeker, delta uint64, offsets jxrContainerOffsets, mainSize, alphaStart, alphaSize, endPos uint64) error {
	values := [3]uint64{mainSize, alphaStart, alphaSize}
	for index, at := range [3]uint64{offsets.imageSize, offsets.alphaOffset, offsets.alphaSize} {
		if err := seekJXRImageOutput(ctx, w, delta+at); err != nil {
			return err
		}
		var field [4]byte
		binary.LittleEndian.PutUint32(field[:], uint32(values[index]))
		if err := writeEncoderOutput(ctx, w, field[:]); err != nil {
			return err
		}
	}
	if err := seekJXRImageOutput(ctx, w, endPos); err != nil {
		return err
	}
	return ctx.Err()
}

// makeJXRSeparateTileInput 在常驻元数据预算后建立两个仅布局计划，浮点参数已由逐块入口显式校验
// 入参: ctx Context, info 已复制原生元数据, options 已校验文件选项, retained 原始元数据及ICC容量
// 返回: jxrSeparateTileInput 两个真实码流的布局, error 参数、能力、资源或取消错误
func makeJXRSeparateTileInput(ctx context.Context, info Info, options EncodeOptions, retained uint64) (jxrSeparateTileInput, error) {
	options = jxrResolveEncodeOptions(options)
	var result jxrSeparateTileInput
	if !info.Alpha || info.Channels < 1 || len(info.Components) != info.Channels+1 {
		return result, fmt.Errorf("%w: separate tile alpha source components", ErrInvalid)
	}
	limits := options.Limits.normalized()
	if retained >= limits.MaxMemoryBytes || 34816 >= limits.MaxMemoryBytes-retained {
		return result, &LimitError{Resource: "separate tile alpha metadata memory", Limit: limits.MaxMemoryBytes, Required: jxrSaturatedAdd(retained, 34817)}
	}
	working := retained + 34816
	result.info[0] = info
	result.info[0].Alpha, result.info[0].Premultiplied, result.info[0].PixelFormat = false, false, ""
	result.info[0].Components = result.info[0].Components[:info.Channels:info.Channels]
	result.info[1] = jxrAlphaRasterInfo(info.Bounds, info.Components[info.Channels])
	mainOptions := options
	mainOptions.Format, mainOptions.SeparateAlpha, mainOptions.Alpha = FormatCodestream, false, nil
	alphaOptions, alphaOptionsWork, err := jxrSeparateAlphaOptions(ctx, options, limits.MaxMemoryBytes-working)
	if err != nil {
		return result, err
	}
	working += alphaOptionsWork
	if working >= limits.MaxMemoryBytes {
		return result, &LimitError{Resource: "separate tile alpha metadata memory", Limit: limits.MaxMemoryBytes, Required: jxrSaturatedAdd(working, 1)}
	}
	for index := range 2 {
		selected := mainOptions
		if index == 1 {
			selected = alphaOptions
			selected.Orientation, selected.Window = Orientation(result.file.layout[0].header.transform), jxrHeaderWindow(&result.file.layout[0].header)
		}
		selected.Limits = limits
		selected.Limits.MaxMemoryBytes -= working
		metadata := Raster{info: result.info[index]}
		layout, output, err := makeJXREncodingPlanRetained(ctx, &metadata, &selected, 0)
		if err != nil {
			return result, jxrPlanLimitError(err, limits.MaxMemoryBytes, working)
		}
		if index == 1 {
			prepareJXRSeparateAlphaPrimary(&layout, &output.stream)
		}
		settingsWork, err := output.stream.tileWork(ctx, limits.MaxMemoryBytes-working)
		if err != nil {
			return result, err
		}
		for _, amount := range [2]uint64{layout.headerWork(), settingsWork} {
			if amount >= limits.MaxMemoryBytes-working {
				return result, &LimitError{Resource: "separate tile alpha plan memory", Limit: limits.MaxMemoryBytes, Required: jxrSaturatedAdd(working, jxrSaturatedAdd(amount, 1))}
			}
			working += amount
		}
		result.file.layout[index], result.output[index] = layout, output.stream
	}
	for index := range result.output {
		result.output[index].maxMemory = limits.MaxMemoryBytes - working
	}
	result.file.info, result.file.maximum, result.file.maxPixels = info, result.output[0].maxBytes, limits.MaxPixels
	result.file.prefixMemory = limits.MaxMemoryBytes - working
	return result, ctx.Err()
}

// encodeJXRSeparateTileFileTo 将有界提供器分两遍读取为独立主图和透明度，复用双流目录提交而不分配完整原图
// 入参: ctx Context, w 起点为零的输出, info 独占原生元数据, options 已校验选项, retained 常驻描述容量, read 稳定逐块提供器
// 返回: error 元数据、布局、资源、提供器、取消或I/O错误
func encodeJXRSeparateTileFileTo(ctx context.Context, w io.WriteSeeker, info Info, options EncodeOptions, retained uint64, read RasterTileReader) error {
	input, err := makeJXRSeparateTileInput(ctx, info, options, retained)
	if err != nil {
		return err
	}
	_, _, err = writeJXRSeparateTileAt(ctx, w, &input, 8, read)
	return err
}

// writeJXRSeparateTileAt 复用已校验且独占的双流逐块计划，在任意合法目录位置提交两个真实码流
// 入参: ctx Context, w 当前可定位输出, input 双流元数据与计划, directory 当前目录位置, read 稳定提供器
// 返回: uint64 图像结束位置, uint64 当前链接位置, error 资源、提供器、取消或I/O错误
func writeJXRSeparateTileAt(ctx context.Context, w io.WriteSeeker, input *jxrSeparateTileInput, directory uint64, read RasterTileReader) (uint64, uint64, error) {
	return writeJXRSeparatePacketsAt(ctx, w, input.file, directory, func(index int, maximum uint64) error {
		selected := input.output[index]
		selected.maxBytes = maximum
		return encodeJXRProjectedTilesTo(ctx, w, input.file.info, input.info[index], &input.file.layout[index], selected, read, index == 1)
	})
}

// encodeJXRProjectedTilesTo 保留有界原始块供回调写入，再只复制当前码流需要的颜色或透明度
// 入参: ctx Context, w 当前码流输出, original 回调原生描述, coded 当前码流原生描述, source 完整头部, options 除全局元数据外的额度, read 稳定提供器, alpha 是否只提取透明度
// 返回: error 原生网格、容量、样本、提供器、取消或I/O错误
func encodeJXRProjectedTilesTo(ctx context.Context, w io.WriteSeeker, original, coded Info, source *jxrStream, options jxrStreamOutput, read RasterTileReader, alpha bool) error {
	tiles := (len(source.header.columns) - 1) * (len(source.header.rows) - 1)
	var largest jxrHardTileInput
	for tile := range tiles {
		if err := ctx.Err(); err != nil {
			return err
		}
		plan, err := planJXRHardTile(original, source, tile)
		if err != nil {
			return err
		}
		if plan.rawWork > largest.rawWork {
			largest = plan
		}
	}
	if largest.rawWork >= options.maxMemory || jxrHardTileReserve >= options.maxMemory-largest.rawWork {
		return &LimitError{Resource: "separate tile alpha source working memory", Limit: options.maxMemory, Required: jxrSaturatedAdd(largest.rawWork, jxrSaturatedAdd(jxrHardTileReserve, 1))}
	}
	options.maxMemory -= largest.rawWork + jxrHardTileReserve
	var raw *Raster
	return encodeJXRHardTileSourceTo(ctx, w, coded, source, options, false, func(loadCtx context.Context, plan jxrHardTileInput, maximum uint64, local *Raster) (*Raster, error) {
		var err error
		if raw == nil {
			raw, err = resizeJXRHardTile(loadCtx, original, largest, largest.rawWork, nil)
			if err != nil {
				return nil, err
			}
		}
		originalPlan := plan
		originalPlan.rawWork = largest.rawWork
		raw, err = resizeJXRHardTile(loadCtx, original, originalPlan, largest.rawWork, raw)
		if err != nil {
			return nil, err
		}
		for _, plane := range raw.planes {
			clear(plane.values)
			clear(plane.words)
		}
		view := *raw
		if err := loadCtx.Err(); err != nil {
			return nil, err
		}
		if err := read(loadCtx, plan.region, &view); err != nil {
			return nil, err
		}
		if err := loadCtx.Err(); err != nil {
			return nil, err
		}
		local, err = resizeJXRHardTile(loadCtx, coded, plan, maximum, local)
		if err != nil {
			return nil, err
		}
		for _, plane := range local.planes {
			clear(plane.values)
			clear(plane.words)
		}
		for index := range local.info.Components {
			from := index
			if alpha {
				from = original.Channels
			}
			src, dst := &raw.planes[from], &local.planes[index]
			if src.words != nil {
				copy(dst.words, src.words)
			} else {
				copy(dst.values, src.values)
			}
		}
		return local, loadCtx.Err()
	})
}

// transfer 按原生位模式保存或恢复一条透明度行带，不改变精度、预乘状态或浮点特殊值
// 入参: ctx Context, plane 临时透明度行带, save 是否写入暂存
// 返回: error 容量、暂存或取消错误
func (s *jxrAlphaRowStorage) transfer(ctx context.Context, plane *imageComponents, save bool) error {
	count := plane.bounds.Dx() * plane.bounds.Dy()
	if s.position > s.length || uint64(count) > (s.length-s.position)/uint64(s.sampleBytes) {
		return fmt.Errorf("%w: row alpha scratch capacity", ErrInvalid)
	}
	for at := 0; at < count; {
		if err := ctx.Err(); err != nil {
			return err
		}
		part := min(count-at, 32768/s.sampleBytes)
		size := part * s.sampleBytes
		var data []byte
		if s.storage == nil {
			data = s.data[s.position : s.position+uint64(size)]
		} else {
			data = s.buffer[:size]
			if !save {
				if err := readJXRAlphaRowStorage(ctx, s.storage, data); err != nil {
					return err
				}
			}
		}
		for index := range part {
			value := data[index*s.sampleBytes:]
			if save {
				bits := plane.sampleBits(at + index)
				if s.sampleBytes == 2 {
					binary.LittleEndian.PutUint16(value, uint16(bits))
				} else {
					binary.LittleEndian.PutUint32(value, bits)
				}
			} else {
				bits := uint32(0)
				if s.sampleBytes == 2 {
					bits = uint32(binary.LittleEndian.Uint16(value))
				} else {
					bits = binary.LittleEndian.Uint32(value)
				}
				plane.storeBits(at+index, bits)
			}
		}
		if s.storage != nil && save {
			if err := writeEncoderOutput(ctx, s.storage, data); err != nil {
				return err
			}
		}
		s.position += uint64(size)
		at += part
	}
	return ctx.Err()
}
