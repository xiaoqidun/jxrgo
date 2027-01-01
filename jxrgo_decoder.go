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
	"bytes"
	"context"
	"fmt"
	"image"
	"io"
	"math"
	"sync"
)

// Decoder 持有图像索引并串行执行解码，不关闭调用方输入流
// NewDecoder独立复制输入，NewDecoderBytes与NewDecoderAt借用调用方须保持稳定的输入
// 创建后不得复制，关闭后不再保留输入，可重复解码为独立图像
type Decoder struct {
	mu                       sync.Mutex
	data                     []byte
	borrowed                 bool
	source                   jxrRasterSource
	limits                   Limits
	info                     Info
	closed                   bool
	singleImage              bool
	legacyHighpassPrediction bool
	keepOrientation          bool
	warning                  func(Diagnostic)
	diagnostics              []Diagnostic
	decodeBand               Band
	workers                  int
	fileInput                *jxrReaderAt
	inputExtra               uint64
	dirOffsets               []uint64
	dirScanned               bool
}

// decoderInput 在每次读取前后检查取消状态，不中断调用方已阻塞的Read
type decoderInput struct {
	ctx    context.Context
	source io.Reader
}

// jxrRasterSource 保存已校验容器与各独立码流，不重写不一致的透明度标志
type jxrRasterSource struct {
	container jxrContainer
	primary   jxrStream
	alpha     *jxrStream
	format    Format
}

// init 向标准image包注册JPEG XR解码器
func init() {
	image.RegisterFormat("jxr", "II\xbc\x01", Decode, DecodeConfig)
	image.RegisterFormat("jxr", "WMPHOTO\x00", Decode, DecodeConfig)
}

// NewDecoder 读取有界输入并检查容器文件或独立码流的头部，不重建像素
// 返回前预留常驻输入、索引和一份Info副本的总容量，不计调用方继续持有的既往返回值
// 入参: ctx Context，nil采用Background, r 输入流, opts 解码选项，nil采用默认上限
// 返回: *Decoder 解码器, error 输入、结构、能力、资源或取消错误
func NewDecoder(ctx context.Context, r io.Reader, opts *DecodeOptions) (*Decoder, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	decoder, err := newDecoder(ctx, r, opts)
	if err != nil {
		return nil, wrapJXRError("NewDecoder", err)
	}
	return decoder, nil
}

// newDecoder 执行NewDecoder的核心读取与头部解析逻辑，由公开入口统一归一化错误
// 入参: ctx 已规范化Context, r 输入流, opts 解码选项
// 返回: *Decoder 解码器, error 输入、结构、能力、资源或取消错误
func newDecoder(ctx context.Context, r io.Reader, opts *DecodeOptions) (*Decoder, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if r == nil {
		return nil, fmt.Errorf("%w: nil input", ErrInvalid)
	}
	resolved, warning, err := parseJXRDecodeOptions(opts)
	if err != nil {
		return nil, err
	}
	return newDecoderStreamResolved(ctx, r, resolved, warning)
}

// newDecoderStreamResolved 从流式输入独立复制数据并构建解码器，对已知长度字节读取器执行单次精确分配以避免扩容拷贝
// 入参: ctx 已规范化Context, r 输入流, resolved 已规范化解码选项, warning 并发安全警告回调
// 返回: *Decoder 解码器, error 输入、结构、能力、资源或取消错误
func newDecoderStreamResolved(ctx context.Context, r io.Reader, resolved DecodeOptions, warning func(Diagnostic)) (*Decoder, error) {
	var data []byte
	var err error
	if src, ok := jxrInspectSliceReader(r); ok {
		data, err = copyDecoderSlice(ctx, src, resolved.Limits)
	} else {
		data, err = readDecoderInput(&decoderInput{ctx: ctx, source: r}, resolved.Limits)
	}
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if uint64(cap(data)) > resolved.Limits.MaxMemoryBytes {
		return nil, &LimitError{Resource: "max memory bytes", Limit: resolved.Limits.MaxMemoryBytes, Required: uint64(cap(data)), Detail: "decoder retained input memory"}
	}
	parser := jxrParser{ctx: ctx, limit: resolved.Limits.MaxMemoryBytes - uint64(cap(data)), legacyHighpassPrediction: resolved.LegacyHighpassPrediction, warning: warning}
	source, err := parser.rasterSource(data, resolved.Limits.MaxPixels)
	if err != nil {
		return nil, err
	}
	if resolved.KeepOrientation {
		source.container.transform = 0
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	info, err := parser.info(&source)
	if err != nil {
		return nil, err
	}
	extra := uint64(cap(source.container.exif)) + uint64(cap(source.container.gps))
	decoder := &Decoder{data: data, source: source, limits: resolved.Limits, info: info, inputExtra: extra, legacyHighpassPrediction: resolved.LegacyHighpassPrediction, keepOrientation: resolved.KeepOrientation, warning: warning, diagnostics: parser.diagnostics}
	decoder.setWorkers(resolved.Workers)
	decoder.setDecodeBand(resolved.Band)
	if err := decoder.checkInfoCopy(); err != nil {
		return nil, err
	}
	parser.emitWarnings()
	return decoder, nil
}

// jxrInspectSliceReader 识别*bytes.Reader与*bytes.Buffer并在不改变原读取器游标的前提下零拷贝返回未读字节切片
// 入参: r 输入流
// 返回: []byte 未读字节切片, bool 是否支持零拷贝底层切片访问
func jxrInspectSliceReader(r io.Reader) ([]byte, bool) {
	switch v := r.(type) {
	case *bytes.Reader:
		if v == nil {
			return nil, false
		}
		return jxrBytesReaderRemainingSlice(v), true
	case *bytes.Buffer:
		if v == nil {
			return nil, false
		}
		return v.Bytes(), true
	default:
		return nil, false
	}
}

// jxrInspectRandomReader 探测同时实现io.ReaderAt与io.Seeker的随机输入，在不改动游标的前提下返回起始偏移与剩余长度
// 入参: r 输入流
// 返回: io.ReaderAt 随机读取接口, uint64 起始字节偏移, int64 剩余长度, bool 是否满足随机读窗条件
func jxrInspectRandomReader(r io.Reader) (io.ReaderAt, uint64, int64, bool) {
	ra, okRA := r.(io.ReaderAt)
	sk, okSk := r.(io.Seeker)
	if !okRA || !okSk {
		return nil, 0, 0, false
	}
	cur, err := sk.Seek(0, io.SeekCurrent)
	if err != nil || cur < 0 {
		return nil, 0, 0, false
	}
	end, err := sk.Seek(0, io.SeekEnd)
	if err != nil || end < cur {
		_, _ = sk.Seek(cur, io.SeekStart)
		return nil, 0, 0, false
	}
	if _, err := sk.Seek(cur, io.SeekStart); err != nil {
		return nil, 0, 0, false
	}
	return ra, uint64(cur), end - cur, true
}

// copyDecoderSlice 在输入及内存预算内一次性精确复制只读切片，消除流式读取的多次扩容拷贝
// 入参: ctx 已规范化Context, src 原始未读字节切片, limits 输入与内存上限
// 返回: []byte 独立字节副本, error 超限或取消错误
func copyDecoderSlice(ctx context.Context, src []byte, limits Limits) ([]byte, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	n := uint64(len(src))
	limit := min(limits.MaxInputBytes, uint64(^uint(0)>>1)-1)
	if n > limit {
		return nil, &LimitError{Resource: "max input bytes", Limit: limit, Required: n, Detail: "input byte budget"}
	}
	if n > limits.MaxMemoryBytes {
		return nil, &LimitError{Resource: "max memory bytes", Limit: limits.MaxMemoryBytes, Required: n, Detail: "input copy memory"}
	}
	if n == 0 {
		return nil, nil
	}
	dst := make([]byte, len(src))
	copy(dst, src)
	return dst, nil
}

// parseJXRDecodeOptions 校验并规范化公开解码选项，未提供时填充默认上限与全频带配置
// 入参: opts 调用方可选解码选项
// 返回: DecodeOptions 已规范化选项副本, func(Diagnostic) 并发安全警告回调, error 参数错误
func parseJXRDecodeOptions(opts *DecodeOptions) (DecodeOptions, func(Diagnostic), error) {
	if opts == nil {
		return DecodeOptions{Limits: DefaultLimits(), Band: BandAll}, nil, nil
	}
	if opts.Workers < 0 {
		return DecodeOptions{}, nil, fmt.Errorf("%w: negative decode workers", ErrInvalid)
	}
	if opts.Band > BandDC {
		return DecodeOptions{}, nil, fmt.Errorf("%w: decode band", ErrInvalid)
	}
	resolved := *opts
	resolved.Limits = opts.Limits.normalized()
	return resolved, syncJXRWarning(opts.Warning), nil
}

// syncJXRWarning 包装可恢复诊断回调以支持多子解码器并发上报
// 入参: warning 原始警告回调
// 返回: func(Diagnostic) 并发安全的警告回调
func syncJXRWarning(warning func(Diagnostic)) func(Diagnostic) {
	if warning == nil {
		return nil
	}
	var mu sync.Mutex
	return func(diag Diagnostic) {
		mu.Lock()
		defer mu.Unlock()
		warning(diag)
	}
}

// readDecoderInput 在增长缓冲区前检查新旧容量及读取缓冲的总内存，不无限等待无进展输入
// 入参: source 输入流, limits 输入及内存上限
// 返回: []byte 独立输入数据, error 读取、资源或无进展错误
func readDecoderInput(source io.Reader, limits Limits) ([]byte, error) {
	limit := min(limits.MaxInputBytes, uint64(^uint(0)>>1)-1)
	bufferSize := min(uint64(32<<10), limit+1, limits.MaxMemoryBytes/2)
	if bufferSize == 0 {
		return nil, &LimitError{Resource: "max memory bytes", Limit: limits.MaxMemoryBytes, Required: 2, Detail: "input buffer memory"}
	}
	buffer, bufPool := getJXRByteBuf(int(bufferSize))
	defer putJXRByteBuf(bufPool)
	var data []byte
	idle := 0
	for {
		remaining := limit - uint64(len(data))
		requested := buffer[:min(uint64(len(buffer)), remaining+1)]
		n, err := source.Read(requested)
		if n < 0 || n > len(requested) {
			return nil, fmt.Errorf("%w: input read count", ErrInvalid)
		}
		if err != nil && err != io.EOF {
			return nil, err
		}
		if uint64(n) > remaining {
			return nil, &LimitError{Resource: "max input bytes", Limit: limit, Required: uint64(len(data)) + uint64(n), Detail: "input byte budget"}
		}
		if n != 0 {
			idle = 0
			required := uint64(len(data) + n)
			if required > uint64(cap(data)) {
				capacity := max(required, min(limit, max(uint64(512), uint64(cap(data))*2)))
				available := limits.MaxMemoryBytes - bufferSize - uint64(cap(data))
				if capacity > available {
					capacity = required
				}
				if capacity > available {
					return nil, &LimitError{Resource: "max memory bytes", Limit: limits.MaxMemoryBytes, Required: jxrSaturatedAdd(jxrSaturatedAdd(bufferSize, uint64(cap(data))), required), Detail: "input growth memory"}
				}
				next := make([]byte, len(data), int(capacity))
				copy(next, data)
				data = next
			}
			data = append(data, buffer[:n]...)
		} else {
			idle++
		}
		if err == io.EOF {
			return data, nil
		}
		if idle >= 100 {
			return nil, io.ErrNoProgress
		}
	}
}

// jxrRasterSampleComponents 从扩展样本视图取得可见像素，色度在输出格式要求时按示例滤波器上采样
// 入参: views 主平面分量视图, h 图像头, p 主平面参数, x, y 可见坐标, values 颜色转换前的样本目标
// 返回: error 分量或目标容量错误
func jxrRasterSampleComponents(views []jxrComponentView, h *jxrHeader, p *jxrPlane, x, y int, values []int64) error {
	switch p.color {
	case 0:
		if p.channels == 1 && len(views) == 1 && len(values) >= 1 {
			values[0] = views[0].at(x+int(h.left), y+int(h.top))
			return nil
		}
	case 3:
		if p.channels == 3 && len(views) == 3 && len(values) >= 3 {
			sx, sy := x+int(h.left), y+int(h.top)
			values[0] = views[0].at(sx, sy)
			values[1] = views[1].at(sx, sy)
			values[2] = views[2].at(sx, sy)
			return nil
		}
	case 4:
		if p.channels == 4 && len(views) == 4 && len(values) >= 4 {
			sx, sy := x+int(h.left), y+int(h.top)
			values[0] = views[0].at(sx, sy)
			values[1] = views[1].at(sx, sy)
			values[2] = views[2].at(sx, sy)
			values[3] = views[3].at(sx, sy)
			return nil
		}
	}
	if err := checkJXRPlaneComponents(p); err != nil {
		return err
	}
	if len(views) != p.channels || len(values) < p.channels {
		return fmt.Errorf("%w: JPEG XR sample component storage", ErrInvalid)
	}
	x, y = x+int(h.left), y+int(h.top)
	upsample := (p.color == 1 || p.color == 2) && (h.color == 3 || h.color == 7)
	if !upsample {
		for i := range views {
			values[i] = views[i].at(x, y)
		}
		return nil
	}
	values[0] = views[0].at(x, y)
	for i := 1; i < len(views); i++ {
		values[i] = sampleJXRChroma(&views[i], p, x, y)
	}
	return nil
}

// jxrHalfValue 按IEEE半精度位模式取得精确数值，保留符号零、非规格化数和非有限数
// 入参: bits 半精度位模式
// 返回: float64 对应数值
func jxrHalfValue(bits uint16) float64 {
	sign := uint64(bits>>15) << 63
	exponent, fraction := bits>>10&31, bits&1023
	if exponent == 31 {
		return math.Float64frombits(sign | 0x7ff0000000000000 | uint64(fraction)<<42)
	}
	value := math.Ldexp(float64(fraction), -24)
	if exponent != 0 {
		value = math.Ldexp(float64(1024+fraction), int(exponent)-25)
	}
	if sign != 0 {
		value = -value
	}
	return value
}

// jxrRasterPosition 按方向枚举映射坐标，文件容器中的从属方向不参与变换
// 入参: x, y 可见源坐标, width, height 源尺寸, transform 容器方向
// 返回: int 目标横坐标, int 目标纵坐标
func jxrRasterPosition(x, y, width, height int, transform uint8) (int, int) {
	if transform&4 != 0 {
		x, y, width, height = height-1-y, x, height, width
	}
	if transform&2 != 0 {
		x = width - 1 - x
	}
	if transform&1 != 0 {
		y = height - 1 - y
	}
	return x, y
}

// Decode 解码为标准图像，八位无符号灰度、RGB及非预乘RGBA直出紧凑八位图像，高位深、浮点、CMYK及色彩管理图像输出十六位NRGBA64
// 入参: r 输入流
// 返回: image.Image 标准图像, error 输入、解码或颜色解释错误
func Decode(r io.Reader) (image.Image, error) {
	img, err := decodeContextImage(context.Background(), r, nil)
	if err != nil {
		return nil, wrapJXRError("Decode", err)
	}
	return img, nil
}

// DecodeContext 在资源上限内解码为标准sRGB图像，不关闭调用方输入流
// 八位无符号灰度、RGB与非预乘RGBA直出*image.Gray、*image.RGBA或*image.NRGBA；高位深、浮点、预乘、CMYK、ICC、CICP及HDR按十六位*image.NRGBA64输出
// 入参: ctx Context，nil采用Background, r 输入流, opts 解码选项，nil采用默认上限
// 返回: image.Image 标准图像, error 输入、颜色、资源或取消错误
func DecodeContext(ctx context.Context, r io.Reader, opts *DecodeOptions) (image.Image, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	img, err := decodeContextImage(ctx, r, opts)
	if err != nil {
		return nil, wrapJXRError("DecodeContext", err)
	}
	return img, nil
}

// decodeContextImage 执行标准sRGB图像解码及显示映射，优先复用底层只读切片零拷贝或固定4KiB随机读窗
// 入参: ctx 已规范化Context, r 输入流, opts 解码选项
// 返回: image.Image 标准图像, error 输入、颜色、资源或取消错误
func decodeContextImage(ctx context.Context, r io.Reader, opts *DecodeOptions) (image.Image, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if r == nil {
		return nil, fmt.Errorf("%w: nil input", ErrInvalid)
	}
	resolved, warning, err := parseJXRDecodeOptions(opts)
	if err != nil {
		return nil, err
	}
	var d *Decoder
	if slice, ok := jxrInspectSliceReader(r); ok {
		d, err = newDecoderBytesResolved(ctx, slice, resolved, warning)
	} else if ra, base, size, ok := jxrInspectRandomReader(r); ok {
		d, err = newDecoderAtResolved(ctx, ra, base, size, resolved, warning)
	} else {
		d, err = newDecoderStreamResolved(ctx, r, resolved, warning)
	}
	if err != nil {
		return nil, err
	}
	defer d.Close()
	return d.decodeDisplayImage(ctx)
}

// DecodeConfig 读取方向变换后的标准显示尺寸与颜色模型，不重建像素
// 入参: r 输入流
// 返回: image.Config 标准显示配置, error 输入或头部错误
func DecodeConfig(r io.Reader) (image.Config, error) {
	cfg, err := decodeConfigContext(context.Background(), r, nil)
	if err != nil {
		return image.Config{}, wrapJXRError("DecodeConfig", err)
	}
	return cfg, nil
}

// DecodeConfigContext 在资源上限内校验头部并返回与DecodeContext一致的显示配置，不校验ICC或多通道显示转换支持
// 入参: ctx Context，nil采用Background, r 输入流, opts 解码选项，nil采用默认上限
// 返回: image.Config 标准显示配置, error 输入、头部、资源或取消错误
func DecodeConfigContext(ctx context.Context, r io.Reader, opts *DecodeOptions) (image.Config, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	cfg, err := decodeConfigContext(ctx, r, opts)
	if err != nil {
		return image.Config{}, wrapJXRError("DecodeConfigContext", err)
	}
	return cfg, nil
}

// decodeConfigContext 以轻量头模式执行头部校验与显示配置提取，优先走零拷贝切片或4KiB读窗并跳过EXIF/XMP/ICC等无关元数据
// 入参: ctx 已规范化Context, r 输入流, opts 解码选项
// 返回: image.Config 标准显示配置, error 输入、头部、资源或取消错误
func decodeConfigContext(ctx context.Context, r io.Reader, opts *DecodeOptions) (image.Config, error) {
	if err := ctx.Err(); err != nil {
		return image.Config{}, err
	}
	if r == nil {
		return image.Config{}, fmt.Errorf("%w: nil input", ErrInvalid)
	}
	resolved, warning, err := parseJXRDecodeOptions(opts)
	if err != nil {
		return image.Config{}, err
	}
	if slice, ok := jxrInspectSliceReader(r); ok {
		return decodeConfigBytesResolved(ctx, slice, resolved, warning)
	}
	if ra, base, size, ok := jxrInspectRandomReader(r); ok {
		return decodeConfigAtResolved(ctx, ra, base, size, resolved, warning)
	}
	data, err := readDecoderInput(&decoderInput{ctx: ctx, source: r}, resolved.Limits)
	if err != nil {
		return image.Config{}, err
	}
	if err := ctx.Err(); err != nil {
		return image.Config{}, err
	}
	if uint64(cap(data)) > resolved.Limits.MaxMemoryBytes {
		return image.Config{}, &LimitError{Resource: "max memory bytes", Limit: resolved.Limits.MaxMemoryBytes, Required: uint64(cap(data)), Detail: "decoder retained input memory"}
	}
	parser := jxrParser{ctx: ctx, limit: resolved.Limits.MaxMemoryBytes - uint64(cap(data)), legacyHighpassPrediction: resolved.LegacyHighpassPrediction, configOnly: true, warning: warning}
	source, err := parser.rasterSource(data, resolved.Limits.MaxPixels)
	if err != nil {
		return image.Config{}, err
	}
	if resolved.KeepOrientation {
		source.container.transform = 0
	}
	if err := ctx.Err(); err != nil {
		return image.Config{}, err
	}
	parser.emitWarnings()
	return source.config(), nil
}

// displayLinear 将线性颜色分量转换为sRGB显示值，不修改原始分量
// 入参: value 线性分量
// 返回: float64 显示分量
func displayLinear(value float64) float64 {
	if value <= 0.0031308 {
		return value * 12.92
	}
	return 1.055*math.Pow(value, 1/2.4) - 0.055
}

// displayWord 将显示分量转换为十六位值，非数值采用零，扩展范围在显示阶段裁剪
// 入参: value 显示分量
// 返回: uint16 十六位值
func displayWord(value float64) uint16 {
	return uint16(math.Floor(colorClamp(value)*65535 + 0.5))
}

// emitWarnings 向当前解码器绑定的警告回调按序发送非标准恢复诊断
func (d *Decoder) emitWarnings() {
	if d.warning == nil {
		return
	}
	for _, diag := range d.diagnostics {
		d.warning(diag)
	}
}

// setWorkers 将规范化后的并发上限同步至解码器及其内部图像源
// 入参: requested 调用方请求的并发上限
func (d *Decoder) setWorkers(requested int) {
	workers := normalizeJXRWorkers(requested)
	d.workers = workers
	d.source.setWorkers(workers)
}

// setDecodeBand 将频带截断上限同步至解码器及其主图与独立透明度码流
// 入参: band 目标频带截断上限
func (d *Decoder) setDecodeBand(band Band) {
	d.decodeBand = band
	d.source.primary.decodeBand = band
	if d.source.alpha != nil {
		d.source.alpha.decodeBand = band
	}
}

// Info 返回方向变换后的图像信息副本，关闭后或接收者为nil时返回零值
// 构造时已检查常驻存储与单份副本的预算，调用方持有的既往副本不计入后续操作预算
// 返回: Info 图像信息
func (d *Decoder) Info() Info {
	if d == nil {
		return Info{}
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	return cloneInfo(d.info)
}

// checkInfoCopy 检查常驻输入、头部及单份公开元数据副本的总活动容量，不分配副本
// 返回: error 容量不足时返回资源错误
func (d *Decoder) checkInfoCopy() error {
	retained := d.inputWork() + d.retainedHeaderWork()
	work := uint64(len(d.info.Components))*128 + uint64(len(d.info.ICCProfile)) + uint64(len(d.info.EXIF)) + uint64(len(d.info.GPS)) + uint64(len(d.info.XMP)) + uint64(len(d.info.IPTC)) + jxrDescriptionWork(d.info.Description)
	if d.info.ColorEncoding != nil {
		work += 4
	}
	if retained > d.limits.MaxMemoryBytes || work > d.limits.MaxMemoryBytes-retained {
		return &LimitError{Resource: "max memory bytes", Limit: d.limits.MaxMemoryBytes, Required: jxrSaturatedAdd(retained, work), Detail: "JPEG XR metadata copy memory"}
	}
	return nil
}

// Decode 在工作预算内重建原生分量，不进行ICC转换、解除预乘或显示范围裁剪
// 各解码阶段响应取消且取消后可重新解码，按工作内存预算自动选择整帧或行流重建
// 入参: ctx Context，nil采用Background
// 返回: *Raster 原生分量图像, error 数据、能力、资源、关闭或取消错误
func (d *Decoder) Decode(ctx context.Context) (*Raster, error) {
	if d == nil {
		return nil, ErrClosed
	}
	if ctx == nil {
		ctx = context.Background()
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	raster, err := d.decodeLocked(ctx, 0)
	if err != nil {
		return nil, wrapJXRError("Decoder.Decode", err)
	}
	return raster, nil
}

// decodeReserved 在工作预算内预留额外输出容量后重建首图，不修改解码器自身上限
// 入参: ctx 已规范化Context, extra 额外预留字节数
// 返回: *Raster 原生分量图像, error 数据、能力、资源、关闭或取消错误
func (d *Decoder) decodeReserved(ctx context.Context, extra uint64) (*Raster, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.decodeLocked(ctx, extra)
}

// decodeLocked 在调用方持有解码器锁时重建首图，供显式图像选择与显示路径共用相同资源规则
// 入参: ctx 已规范化Context, extra 额外预留字节数
// 返回: *Raster 原生图像, error 结构、资源、取消或关闭错误
func (d *Decoder) decodeLocked(ctx context.Context, extra uint64) (*Raster, error) {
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
		return d.decodeUncompressedLocked(ctx, d.info.Bounds, extra)
	}
	if extra >= d.limits.MaxMemoryBytes {
		return nil, &LimitError{Resource: "max memory bytes", Limit: d.limits.MaxMemoryBytes, Required: jxrSaturatedAdd(extra, 1), Detail: "decoding memory budget"}
	}
	memoryLimit := d.limits.MaxMemoryBytes - extra
	stride := d.info.Channels
	if d.info.Alpha {
		stride++
	}
	width := d.source.sampleBytes()
	pixels := uint64(d.info.Bounds.Dx()) * uint64(d.info.Bounds.Dy())
	retained := d.inputWork() + uint64(len(d.info.ICCProfile)) + uint64(len(d.info.EXIF)) + uint64(len(d.info.GPS)) + uint64(len(d.info.XMP)) + uint64(len(d.info.IPTC)) + jxrDescriptionWork(d.source.container.description) + jxrDescriptionWork(d.info.Description)*2 + uint64(cap(d.source.container.profiles))*4
	if d.info.ColorEncoding != nil {
		retained += 4
	}
	full, ok := jxrWorkTotal(^uint64(0), retained, d.source.decodeWork())
	if !ok {
		full = ^uint64(0)
	}
	plan, output, err := d.planDecodeRows(ctx, full, extra)
	if err != nil {
		return nil, err
	}
	if output != 0 {
		return d.decodeRows(ctx, plan, output)
	}
	if retained > memoryLimit || d.source.decodeWork() > memoryLimit-retained {
		return nil, &LimitError{Resource: "max memory bytes", Limit: d.limits.MaxMemoryBytes, Required: jxrSaturatedAdd(extra, jxrSaturatedAdd(retained, d.source.decodeWork())), Detail: "decoding memory budget"}
	}
	units := (uint64(stride)*width + 7) / 8
	if pixels > ^uint64(0)/units {
		return nil, &LimitError{Resource: "max pixels", Limit: ^uint64(0) / units, Required: pixels, Detail: "output capacity"}
	}
	raster, err := d.source.decodeContext(ctx, pixels*units, memoryLimit-retained)
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	raster.info = cloneInfo(d.info)
	return raster, nil
}

// Close 释放内部输入及索引，可重复调用，接收者为nil时直接返回nil，不影响已返回的图像
// 返回: error 错误信息
func (d *Decoder) Close() error {
	if d == nil {
		return nil
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	d.data, d.borrowed, d.source, d.info, d.closed = nil, false, jxrRasterSource{}, Info{}, true
	d.fileInput, d.inputExtra, d.diagnostics = nil, 0, nil
	d.dirOffsets, d.dirScanned = nil, false
	return nil
}

// Read 读取前后响应取消，保留非EOF底层错误及原始读取计数
// 入参: data 目标缓冲区
// 返回: int 已读字节数, error 读取或取消错误
func (r *decoderInput) Read(data []byte) (int, error) {
	if err := r.ctx.Err(); err != nil {
		return 0, err
	}
	n, err := r.source.Read(data)
	if err == nil || err == io.EOF {
		if canceled := r.ctx.Err(); canceled != nil {
			return n, canceled
		}
	}
	return n, err
}

// setWorkers 将并发上限同步至主码流及可选独立透明度码流
// 入参: workers 已规范化的并发上限
func (source *jxrRasterSource) setWorkers(workers int) {
	source.primary.workers = workers
	if source.alpha != nil {
		source.alpha.workers = workers
	}
}

// rasterSource 在共享预算内检查容器尺寸、像素格式、频带及透明度布局
// 入参: data 完整JPEG XR文件, maxPixels 输出像素预算
// 返回: jxrRasterSource 已绑定图像源, error 数据、能力或资源错误
func (parser *jxrParser) rasterSource(data []byte, maxPixels uint64) (jxrRasterSource, error) {
	var source jxrRasterSource
	var err error
	if len(data) >= 8 && string(data[:8]) == "WMPHOTO\x00" {
		return parser.codedSource(data, maxPixels)
	}
	source.format = FormatJXR
	source.container, err = parser.container(data, maxPixels)
	if err != nil {
		return source, err
	}
	return parser.containerSource(&source.container, maxPixels)
}

// containerSource 校验容器及独立码流绑定，共用主流和独立透明度的解析预算
// 入参: container 图像容器, maxPixels 输出像素预算
// 返回: jxrRasterSource 已绑定图像源, error 数据、能力或资源错误
func (parser *jxrParser) containerSource(container *jxrContainer, maxPixels uint64) (jxrRasterSource, error) {
	source := jxrRasterSource{container: *container, format: FormatJXR}
	var err error
	c := &source.container
	if c.uncompressed {
		return parser.bindUncompressedSource(source)
	}
	source.primary, err = parser.streamView(c.image, c.imageInput, parser.imageOffset, maxPixels)
	if err != nil {
		return source, err
	}
	return parser.bindContainerSource(source, maxPixels)
}

// bindUncompressedSource 校验无压缩容器的像素格式、尺寸对齐、主区与独立透明度字节长度
// 入参: source 含已解析无压缩容器目录的图像源
// 返回: jxrRasterSource 已校验无压缩图像源, error 格式、尺寸、长度或能力错误
func (parser *jxrParser) bindUncompressedSource(source jxrRasterSource) (jxrRasterSource, error) {
	c := &source.container
	if c.format.channels > 8 {
		return source, fmt.Errorf("%w: JPEG XR raster color format", ErrUnsupported)
	}
	layout, err := jxrMakeUncompressedLayout(c.pixelFormat[15], c.format, c.width, c.height, c.separateAlpha())
	if err != nil {
		return source, err
	}
	actualMain := uint64(len(c.image))
	if c.imageInput != nil {
		actualMain = c.imageInput.size
	}
	if c.imageRemainder && actualMain < layout.mainBytes || !c.imageRemainder && actualMain != layout.mainBytes {
		return source, fmt.Errorf("%w: JPEG XR uncompressed image byte count", ErrInvalid)
	}
	if c.separateAlpha() {
		actualAlpha := uint64(len(c.alpha))
		if c.alphaInput != nil {
			actualAlpha = c.alphaInput.size
		}
		if actualAlpha != layout.alphaBytes {
			return source, fmt.Errorf("%w: JPEG XR uncompressed alpha byte count", ErrInvalid)
		}
	}
	source.primary.header = jxrHeader{width: c.width, height: c.height, color: c.format.color, depth: c.format.depth, alpha: c.format.alpha && !c.separateAlpha(), premultiply: c.format.premultiply, transform: uint8(c.transform)}
	source.primary.primary = jxrPlane{color: c.format.color, channels: c.format.channels, chromaX: 7, chromaY: 7}
	return source, nil
}

// bindContainerSource 校验已经定位的主码流与容器的对应关系，独立透明度仍按原语法读取
// 入参: source 含已解析主码流的容器, maxPixels 输出像素预算
// 返回: jxrRasterSource 已绑定图像源, error 数据、能力或资源错误
func (parser *jxrParser) bindContainerSource(source jxrRasterSource, maxPixels uint64) (jxrRasterSource, error) {
	c := &source.container
	s := &source.primary
	h := &s.header
	depth := c.format.depth
	if c.format.name == "BlackWhite" && h.depth == 15 {
		depth = 15
	}
	channels := s.primary.channels
	switch h.color {
	case 0:
		channels = 1
	case 1, 2, 3, 7, 8:
		channels = 3
	case 4, 5:
		channels = 4
	}
	if h.width != uint64(c.width) || h.height != uint64(c.height) || h.color != c.format.color || h.depth != depth || channels != c.format.channels ||
		c.missingBandTags&jxrMissingImageBandTag == 0 && s.primary.bands != uint8(c.imageBands) {
		return source, fmt.Errorf("%w: JPEG XR container and primary stream", ErrInvalid)
	}
	c.format.depth = depth
	c.imageBands = uint32(s.primary.bands)
	if !c.separateAlpha() {
		if c.format.alpha != h.alpha || c.format.alpha != (s.alpha != nil) || h.premultiply && !c.format.premultiply {
			return source, fmt.Errorf("%w: JPEG XR interleaved alpha layout", ErrInvalid)
		}
	} else {
		if h.alpha || !c.format.alpha {
			return source, fmt.Errorf("%w: JPEG XR separate primary alpha layout", ErrInvalid)
		}
		alpha, err := parser.streamView(c.alpha, c.alphaInput, parser.alphaOffset, maxPixels)
		if err != nil {
			return source, err
		}
		alphaPlane := alpha.separateAlphaPlane()
		if alpha.header.alpha != (alpha.alpha != nil) || alpha.primary.color != 0 || alpha.primary.channels != 1 || alphaPlane.color != 0 || alphaPlane.channels != 1 ||
			alpha.header.width != h.width || alpha.header.height != h.height ||
			alpha.header.depth != h.depth || c.missingBandTags&jxrMissingAlphaBandTag == 0 && alphaPlane.bands != uint8(c.alphaBands) ||
			alpha.header.premultiply && !c.format.premultiply {
			return source, fmt.Errorf("%w: JPEG XR separate alpha stream", ErrInvalid)
		}
		c.alphaBands = uint32(alphaPlane.bands)
		source.alpha = &alpha
	}
	if c.format.channels > 8 {
		return source, fmt.Errorf("%w: JPEG XR raster color format", ErrUnsupported)
	}
	if len(c.profiles) != 0 {
		profileChannels := c.format.channels
		if c.format.alpha {
			profileChannels++
		}
		if err := s.checkProfileList(c.profiles, c.format.alpha, profileChannels); err != nil {
			return source, err
		}
	}
	return source, nil
}

// reconstructContext 执行主平面及透明度的两级重建，不分配整幅中间样本图像
// 入参: ctx Context
// 返回: []jxrComponentView 主平面视图, *jxrComponentView 透明度视图, error 数值、数据或取消错误
func (c *jxrCoefficientImage) reconstructContext(ctx context.Context) ([]jxrComponentView, *jxrComponentView, error) {
	primary, err := c.primary.reconstructContext(ctx, &c.header)
	if err != nil {
		return nil, nil, err
	}
	if c.alpha == nil {
		return primary, nil, nil
	}
	alpha, err := c.alpha.reconstructContext(ctx, &c.header)
	if err != nil {
		return nil, nil, err
	}
	return primary, &alpha[0], nil
}

// reconstructContext 按标准顺序执行两级逆变换及重叠滤波，各阶段响应取消
// 入参: ctx Context, h 当前图像头
// 返回: []jxrComponentView 原地重建样本视图, error 数值、数据或取消错误
func (c *jxrCoefficients) reconstructContext(ctx context.Context, h *jxrHeader) ([]jxrComponentView, error) {
	if _, err := c.inverseFirstContext(ctx, h); err != nil {
		return nil, err
	}
	if h.overlap == 2 {
		if err := c.filterGrid(ctx, h, false, false); err != nil {
			return nil, err
		}
	}
	views, err := c.inverseSecondContext(ctx, h)
	if err != nil {
		return nil, err
	}
	if h.overlap != 0 {
		if err := c.filterGrid(ctx, h, true, false); err != nil {
			return nil, err
		}
	}
	return views, nil
}

// decodeWork 计算各独立码流的重建工作及原生输出容量，溢出时返回最大值
// 返回: uint64 不包含输入及调用方保留图像的工作字节数
func (source *jxrRasterSource) decodeWork() uint64 {
	count, width := source.sampleCount(), source.sampleBytes()
	if width == 0 || count > ^uint64(0)/width {
		return ^uint64(0)
	}
	channels := max(3, source.primary.primary.channels, source.container.format.channels)
	if channels > rasterMaxComponents || channels < 1 {
		return ^uint64(0)
	}
	auxiliary := uint64(channels)*12 + 256
	if source.container.format.color == 1 || source.container.format.color == 2 {
		auxiliary = 0
	}
	if count*width > ^uint64(0)-auxiliary {
		return ^uint64(0)
	}
	work := count*width + auxiliary
	for _, stream := range [2]*jxrStream{&source.primary, source.alpha} {
		if stream != nil {
			amount := stream.coefficientWork()
			if amount > ^uint64(0)-work {
				return ^uint64(0)
			}
			work += amount
		}
	}
	return work
}

// decodeContext 从已校验索引重建像素，复用头部及分块索引并响应取消
// 入参: ctx Context, maxPixels 剩余RGBA64等价输出容量, maxWork 重建及原生输出的工作字节上限
// 返回: *Raster 原生分量图像, error 重建、数据、资源或取消错误
func (source *jxrRasterSource) decodeContext(ctx context.Context, maxPixels, maxWork uint64) (*Raster, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	c := &source.container
	stride := c.format.channels
	if c.format.alpha {
		stride++
	}
	count := uint64(c.width) * uint64(c.height)
	bytesPerSample := source.sampleBytes()
	units := (uint64(stride)*bytesPerSample + 7) / 8
	if count > maxPixels/units {
		return nil, &LimitError{Resource: "max pixels", Limit: maxPixels / units, Required: count, Detail: "JPEG XR output storage"}
	}
	if count > uint64(^uint(0)>>1)/(bytesPerSample*uint64(stride)) {
		return nil, &LimitError{Resource: "max memory bytes", Limit: uint64(^uint(0) >> 1), Required: jxrSaturatedMul(count, bytesPerSample*uint64(stride)), Detail: "JPEG XR output storage"}
	}
	budgetLimit := min(maxWork, uint64(^uint(0)>>1))
	decodeWork := source.decodeWork()
	if decodeWork > budgetLimit {
		return nil, &LimitError{Resource: "max memory bytes", Limit: budgetLimit, Required: decodeWork, Detail: "JPEG XR combined decoding storage"}
	}
	slack := budgetLimit - decodeWork
	state, err := source.primary.coefficientsContext(ctx, c.image, jxrSaturatedAdd(slack, source.primary.coefficientWork()))
	if err != nil {
		return nil, err
	}
	defer state.release()
	views, alphaView, err := state.reconstructContext(ctx)
	if err != nil {
		return nil, err
	}
	alphaHeader, alphaPlane := &state.header, state.alpha
	if source.alpha != nil {
		alphaState, err := source.alpha.coefficientsContext(ctx, c.alpha, jxrSaturatedAdd(slack, source.alpha.coefficientWork()))
		if err != nil {
			return nil, err
		}
		defer alphaState.release()
		alphaPrimary, interleaved, err := alphaState.reconstructContext(ctx)
		if err != nil {
			return nil, err
		}
		alphaHeader = &alphaState.header
		if alphaState.alpha != nil {
			alphaPlane, alphaView = alphaState.alpha, interleaved
		} else {
			alphaPlane, alphaView = &alphaState.primary, &alphaPrimary[0]
		}
	}
	if c.format.color == 1 || c.format.color == 2 {
		return source.decodeSubsampled(ctx, state, views, alphaView, alphaHeader, alphaPlane, maxPixels)
	}
	width, height := int(c.width), int(c.height)
	if c.transform&4 != 0 {
		width, height = height, width
	}
	bounds := image.Rect(0, 0, width, height)
	pixels, err := newImageComponents(bounds, c.format.channels, c.format.alpha, bytesPerSample, maxPixels)
	if err != nil {
		return nil, err
	}
	if done, err := source.decodeUnsignedFast(ctx, state, views, alphaView, alphaHeader, alphaPlane, pixels); err != nil {
		return nil, err
	} else if done {
		return &Raster{native: pixels, info: source.info()}, nil
	}
	if done, err := source.decodeFloat32Fast(ctx, state, views, alphaView, alphaHeader, alphaPlane, pixels); err != nil {
		return nil, err
	} else if done {
		return &Raster{native: pixels, info: source.info()}, nil
	}
	if done, err := source.decodeFloat16Fast(ctx, state, views, alphaView, alphaHeader, alphaPlane, pixels); err != nil {
		return nil, err
	} else if done {
		return &Raster{native: pixels, info: source.info()}, nil
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	channels := max(3, state.primary.plane.channels, c.format.channels)
	h, p := &state.header, &state.primary.plane
	if err := checkJXRPlaneComponents(p); err != nil {
		return nil, err
	}
	if len(views) != p.channels {
		return nil, fmt.Errorf("%w: JPEG XR sample component storage", ErrInvalid)
	}
	upsample := (p.color == 1 || p.color == 2) && (h.color == 3 || h.color == 7)
	left, top := int(h.left), int(h.top)
	srcW, srcH := int(c.width), int(c.height)
	transform := uint8(c.transform)
	if upsample && pixels.words == nil && pixels.alpha == (alphaView != nil) {
		if uLayout, ok := checkJXRUpsampledFast(h, p, c.format.number, c.format.channels, views, left, top, srcW, srcH); ok {
			var aSpec jxrUnsignedFastSpec
			var aLayout jxrUnsignedViewLayout
			aLeft, aTop := 0, 0
			fastOK := len(pixels.values) >= width*height*stride
			if fastOK && alphaView != nil {
				if alphaPlane == nil {
					fastOK = false
				} else {
					aLeft, aTop = int(alphaHeader.left), int(alphaHeader.top)
					var aSpecOK, aViewOK bool
					aSpec, aSpecOK = makeJXRUnsignedFastSpec(alphaHeader, &alphaPlane.plane, c.format.number, 1, true)
					aLayout, aViewOK = checkJXRUnsignedViews([]jxrComponentView{*alphaView}, 1, aLeft, aTop, srcW, srcH)
					fastOK = aSpecOK && aViewOK
				}
			}
			if fastOK {
				dstVals := pixels.values
				runUpsampled := func(runCtx context.Context, startY, endY int) error {
					for y := startY; y < endY; y++ {
						if err := runCtx.Err(); err != nil {
							return err
						}
						at0, step := y*width, 1
						if transform != 0 {
							at0, step = jxrUnsignedSteppedTransform(y, srcW, srcH, width, transform)
						}
						iAt0, iStep := at0*stride, step*stride
						for start := 0; start < srcW; start += 1024 {
							if start > 0 {
								if err := runCtx.Err(); err != nil {
									return err
								}
							}
							seg := min(1024, srcW-start)
							at := iAt0 + start*iStep
							if err := jxrWriteUpsampledInterleavedRow(&uLayout, y+top, left+start, seg, at, iStep, dstVals); err != nil {
								return err
							}
							if alphaView != nil {
								if err := jxrWriteUnsignedSteppedRow(&aSpec, aLayout, y+aTop, aLeft+start, seg, at+3, iStep, dstVals, nil, nil, nil); err != nil {
									return err
								}
							}
						}
					}
					return runCtx.Err()
				}
				if source.primary.workers > 1 && srcH >= 32 && srcW*srcH >= 16384 {
					workers, chunkRows, tasks := jxrMacroChunkPlan(srcH, 16, source.primary.workers)
					err = runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
						startY := task * chunkRows
						return runUpsampled(runCtx, startY, min(startY+chunkRows, srcH))
					})
				} else {
					err = runUpsampled(ctx, 0, srcH)
				}
				if err != nil {
					return nil, err
				}
				return &Raster{native: pixels, info: source.info()}, nil
			}
		}
	}
	runGeneric := func(runCtx context.Context, startY, endY int) error {
		var valStorage [8]int64
		var codeStorage [8]uint32
		values, components := valStorage[:], codeStorage[:]
		var pixelPool *jxrPixelScratch
		if channels > len(values) {
			values, components, pixelPool = getJXRPixelScratch(channels)
			defer putJXRPixelScratch(pixelPool)
		} else {
			values, components = values[:channels], components[:channels]
		}
		for y := startY; y < endY; y++ {
			if err := runCtx.Err(); err != nil {
				return err
			}
			sy := y + top
			for x := range srcW {
				if x&1023 == 0 {
					if err := runCtx.Err(); err != nil {
						return err
					}
				}
				sx := x + left
				if !upsample {
					for i := range views {
						values[i] = views[i].at(sx, sy)
					}
				} else {
					values[0] = views[0].at(sx, sy)
					for i := 1; i < len(views); i++ {
						values[i] = sampleJXRChroma(&views[i], p, sx, sy)
					}
				}
				n, err := jxrRasterBitsComponents(h, p, c.format.number, values, false, components)
				if err != nil {
					return err
				}
				if n != c.format.channels {
					return fmt.Errorf("%w: JPEG XR output component count", ErrInvalid)
				}
				alpha := uint32(0)
				if alphaView != nil {
					sample := [1]int64{alphaView.at(x+int(alphaHeader.left), y+int(alphaHeader.top))}
					var codes [1]uint32
					_, err := jxrRasterBitsComponents(alphaHeader, &alphaPlane.plane, c.format.number, sample[:], true, codes[:])
					if err != nil {
						return err
					}
					alpha = codes[0]
				}
				px, py := jxrRasterPosition(x, y, srcW, srcH, transform)
				at := (py*width + px) * stride
				for i := range n {
					pixels.storeBits(at+i, components[i])
				}
				if pixels.alpha {
					pixels.storeBits(at+n, alpha)
				}
			}
		}
		return runCtx.Err()
	}
	if source.primary.workers > 1 && srcH >= 32 && srcW*srcH >= 16384 {
		workers, chunkRows, tasks := jxrMacroChunkPlan(srcH, 16, source.primary.workers)
		err = runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
			startY := task * chunkRows
			return runGeneric(runCtx, startY, min(startY+chunkRows, srcH))
		})
	} else {
		err = runGeneric(ctx, 0, srcH)
	}
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return &Raster{native: pixels, info: source.info()}, nil
}

// decodeUnsignedFast 对无旋转无子采样的常规八位与十六位无符号整数格式直接重建像素存储
// 入参: ctx Context, state 主码流重建状态, views 主平面样本视图, alphaView 透明度样本视图, alphaHeader 透明度图像头, alphaPlane 透明度平面, pixels 目标像素存储
// 返回: bool 是否已由快路径完成, error 数值范围或取消错误
func (source *jxrRasterSource) decodeUnsignedFast(ctx context.Context, state *jxrCoefficientImage, views []jxrComponentView, alphaView *jxrComponentView, alphaHeader *jxrHeader, alphaPlane *jxrCoefficients, pixels *imageComponents) (bool, error) {
	c := &source.container
	h, p := &state.header, &state.primary.plane
	if c.format.number != jxrUnsigned || c.transform != 0 || pixels.words != nil {
		return false, nil
	}
	if h.depth != 1 && (h.depth != 2 || p.shift != 0) {
		return false, nil
	}
	switch h.color {
	case 0:
		if p.color != 0 || p.channels != 1 || c.format.channels != 1 {
			return false, nil
		}
	case 3, 7:
		if p.color != 3 || p.channels != 3 || c.format.channels != 3 {
			return false, nil
		}
	case 4, 5:
		if p.color != 4 || p.channels != 4 || c.format.channels != 4 {
			return false, nil
		}
	default:
		return false, nil
	}
	w, ht := int(c.width), int(c.height)
	left, top := int(h.left), int(h.top)
	if w <= 0 || ht <= 0 || left < 0 || top < 0 || len(views) != p.channels || len(views[0].data) == 0 {
		return false, nil
	}
	vStride, vCols := views[0].stride, views[0].columns
	if left+w > views[0].width || top+ht > views[0].height {
		return false, nil
	}
	for i := range views {
		v := &views[i]
		if len(v.data) != len(views[0].data) || &v.data[0] != &views[0].data[0] || v.xShift != 4 || v.yShift != 4 || v.micro != 4 || v.stride != vStride || v.columns != vCols || v.offset != i*256 {
			return false, nil
		}
	}
	data := views[0].data
	maxIdx := ((top+ht-1)>>4*vCols+(left+w-1)>>4)*vStride + (p.channels-1)*256 + 255
	if maxIdx >= len(data) {
		return false, nil
	}
	stride := c.format.channels
	if pixels.alpha {
		stride++
	}
	if len(pixels.values) < w*ht*stride || pixels.alpha != (alphaView != nil) {
		return false, nil
	}
	var aData []int32
	var aStride, aCols, aOffset, aLeft, aTop int
	var aOff, aRound, aHigh int64
	var aScale uint8
	if alphaView != nil {
		if alphaPlane == nil || alphaPlane.plane.color != 0 || alphaPlane.plane.channels != 1 {
			return false, nil
		}
		if alphaHeader.depth != 1 && (alphaHeader.depth != 2 || alphaPlane.plane.shift != 0) {
			return false, nil
		}
		aLeft, aTop = int(alphaHeader.left), int(alphaHeader.top)
		if len(alphaView.data) == 0 || alphaView.xShift != 4 || alphaView.yShift != 4 || alphaView.micro != 4 || aLeft < 0 || aTop < 0 || aLeft+w > alphaView.width || aTop+ht > alphaView.height {
			return false, nil
		}
		aData, aStride, aCols, aOffset = alphaView.data, alphaView.stride, alphaView.columns, alphaView.offset
		aMaxIdx := ((aTop+ht-1)>>4*aCols+(aLeft+w-1)>>4)*aStride + aOffset + 255
		if aMaxIdx >= len(aData) {
			return false, nil
		}
		_ = aData[aMaxIdx]
		aOff, _, aRound, aHigh, aScale = jxrUnsignedFastParams(alphaHeader.depth, alphaPlane.plane.scaled)
	}
	off, halfOff, round, high, scale := jxrUnsignedFastParams(h.depth, p.scaled)
	offRound32, posOff32, negOff32, high32 := int32(off+round), int32(halfOff+round), int32(round-halfOff), int32(high)
	aOffRound32, aHigh32 := int32(aOff+aRound), int32(aHigh)
	ch := c.format.channels
	dst := pixels.values
	_ = data[maxIdx]
	runRows := func(runCtx context.Context, startY, endY int) error {
		for y := startY; y < endY; y++ {
			if err := runCtx.Err(); err != nil {
				return err
			}
			sy := y + top
			rowBase := (sy>>4)*vCols*vStride + (sy&12)<<4 + (sy&3)<<2
			aRowBase := 0
			if alphaView != nil {
				ay := y + aTop
				aRowBase = (ay>>4)*aCols*aStride + aOffset + (ay&12)<<4 + (ay&3)<<2
			}
			outRow := dst[y*w*stride : (y+1)*w*stride]
			for start := 0; start < w; start += 1024 {
				if start > 0 {
					if err := runCtx.Err(); err != nil {
						return err
					}
				}
				end := min(start+1024, w)
				n := end - start
				out := outRow[start*stride : end*stride]
				_ = out[n*stride-1]
				xBase := start + left
				axBase := start + aLeft
				fusedAlpha := alphaView != nil && (left&7) == (aLeft&7) && (h.color == 0 || h.color == 7)
				switch h.color {
				case 0:
					i := 0
					for ; i < n && (xBase+i)&3 != 0; i++ {
						sx := xBase + i
						y0 := int64(data[rowBase+(sx>>4)*vStride+(sx&12)<<2+(sx&3)]) + off
						if (uint64(y0)+jxrInt32Bias)>>32 != 0 {
							return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
						}
						o := i * stride
						out[o] = uint16(min(high, max(0, (y0+round)>>scale)))
						if fusedAlpha {
							ax := axBase + i
							ay0 := int64(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)]) + aOff
							if (uint64(ay0)+jxrInt32Bias)>>32 != 0 {
								return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
							}
							out[o+1] = uint16(min(aHigh, max(0, (ay0+aRound)>>aScale)))
						}
					}
					for i+4 <= n {
						sx := xBase + i
						idx := rowBase + (sx>>4)*vStride + (sx&12)<<2
						if stride == 1 {
							if jxrUseAVX2 && sx&7 == 0 && i+8 <= n {
								if jxrPackGrayPlanar8(data[idx:], out[i:i+8], offRound32, high32, scale) {
									i += 8
									continue
								}
							}
							if jxrPackGrayPlanar4(data[idx:idx+4], out[i:i+4], offRound32, high32, scale) {
								i += 4
								continue
							}
						} else if fusedAlpha && stride == 2 && sx&7 == 0 && i+8 <= n {
							ax := axBase + i
							aIdx := aRowBase + (ax>>4)*aStride + (ax&12)<<2
							if jxrPackGrayAInterleaved8(data[idx:], aData[aIdx:], out[i*2:i*2+16], offRound32, aOffRound32, high32, aHigh32, scale, aScale) {
								i += 8
								continue
							}
						}
						s := data[idx : idx+4]
						o := i * stride
						a0, a1, a2, a3 := s[0], s[1], s[2], s[3]
						if ((uint32(a0) + jxrSafePixelInt32Limit) | (uint32(a1) + jxrSafePixelInt32Limit) | (uint32(a2) + jxrSafePixelInt32Limit) | (uint32(a3) + jxrSafePixelInt32Limit)) < jxrSafePixelInt32Limit<<1 {
							out[o] = uint16(min(high32, max(0, (a0+offRound32)>>scale)))
							out[o+stride] = uint16(min(high32, max(0, (a1+offRound32)>>scale)))
							out[o+stride*2] = uint16(min(high32, max(0, (a2+offRound32)>>scale)))
							out[o+stride*3] = uint16(min(high32, max(0, (a3+offRound32)>>scale)))
						} else {
							y0, y1, y2, y3 := int64(a0)+off, int64(a1)+off, int64(a2)+off, int64(a3)+off
							if ((uint64(y0)+jxrInt32Bias)|(uint64(y1)+jxrInt32Bias)|(uint64(y2)+jxrInt32Bias)|(uint64(y3)+jxrInt32Bias))>>32 != 0 {
								return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
							}
							out[o] = uint16(min(high, max(0, (y0+round)>>scale)))
							out[o+stride] = uint16(min(high, max(0, (y1+round)>>scale)))
							out[o+stride*2] = uint16(min(high, max(0, (y2+round)>>scale)))
							out[o+stride*3] = uint16(min(high, max(0, (y3+round)>>scale)))
						}
						if fusedAlpha {
							ax := axBase + i
							aIdx := aRowBase + (ax>>4)*aStride + (ax&12)<<2
							as := aData[aIdx : aIdx+4]
							for k := range 4 {
								ay0 := int64(as[k]) + aOff
								if (uint64(ay0)+jxrInt32Bias)>>32 != 0 {
									return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
								}
								out[o+k*stride+1] = uint16(min(aHigh, max(0, (ay0+aRound)>>aScale)))
							}
						}
						i += 4
					}
					for ; i < n; i++ {
						sx := xBase + i
						y0 := int64(data[rowBase+(sx>>4)*vStride+(sx&12)<<2+(sx&3)]) + off
						if (uint64(y0)+jxrInt32Bias)>>32 != 0 {
							return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
						}
						o := i * stride
						out[o] = uint16(min(high, max(0, (y0+round)>>scale)))
						if fusedAlpha {
							ax := axBase + i
							ay0 := int64(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)]) + aOff
							if (uint64(ay0)+jxrInt32Bias)>>32 != 0 {
								return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
							}
							out[o+1] = uint16(min(aHigh, max(0, (ay0+aRound)>>aScale)))
						}
					}
				case 7:
					i := 0
					for ; i < n && (xBase+i)&3 != 0; i++ {
						sx := xBase + i
						idx := rowBase + (sx>>4)*vStride + (sx&12)<<2 + (sx & 3)
						v0, v1, v2 := int64(data[idx]), int64(data[idx+256]), int64(data[idx+512])
						t := -v1
						g := v0 - (t >> 1)
						r := t + g - ((v2 + 1) >> 1)
						b := v2 + r
						r0, g0, b0 := r+off, g+off, b+off
						ov := (uint64(t) + jxrInt32Bias) | (uint64(g) + jxrInt32Bias) | (uint64(r) + jxrInt32Bias) | (uint64(b) + jxrInt32Bias) | (uint64(r0) + jxrInt32Bias) | (uint64(g0) + jxrInt32Bias) | (uint64(b0) + jxrInt32Bias)
						if ov>>32 != 0 {
							return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
						}
						o := i * stride
						out[o] = uint16(min(high, max(0, (r0+round)>>scale)))
						out[o+1] = uint16(min(high, max(0, (g0+round)>>scale)))
						out[o+2] = uint16(min(high, max(0, (b0+round)>>scale)))
						if fusedAlpha {
							ax := axBase + i
							ay0 := int64(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)]) + aOff
							if (uint64(ay0)+jxrInt32Bias)>>32 != 0 {
								return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
							}
							out[o+3] = uint16(min(aHigh, max(0, (ay0+aRound)>>aScale)))
						}
					}
					for i+4 <= n {
						sx := xBase + i
						idx := rowBase + (sx>>4)*vStride + (sx&12)<<2
						if sx&7 == 0 && i+8 <= n {
							if stride == 3 {
								if jxrPackRGBInterleaved8(data[idx:], out[i*3:i*3+24], offRound32, high32, scale) {
									i += 8
									continue
								}
							} else if fusedAlpha && stride == 4 {
								ax := axBase + i
								aIdx := aRowBase + (ax>>4)*aStride + (ax&12)<<2
								if jxrPackRGBAInterleaved8(data[idx:], aData[aIdx:], out[i*4:i*4+32], offRound32, aOffRound32, high32, aHigh32, scale, aScale) {
									i += 8
									continue
								}
							}
						}
						s0, s1, s2 := data[idx:idx+4], data[idx+256:idx+260], data[idx+512:idx+516]
						o := i * stride
						acc := (uint32(s0[0]) + jxrSafePixelInt32Limit) | (uint32(s0[1]) + jxrSafePixelInt32Limit) | (uint32(s0[2]) + jxrSafePixelInt32Limit) | (uint32(s0[3]) + jxrSafePixelInt32Limit) |
							(uint32(s1[0]) + jxrSafePixelInt32Limit) | (uint32(s1[1]) + jxrSafePixelInt32Limit) | (uint32(s1[2]) + jxrSafePixelInt32Limit) | (uint32(s1[3]) + jxrSafePixelInt32Limit) |
							(uint32(s2[0]) + jxrSafePixelInt32Limit) | (uint32(s2[1]) + jxrSafePixelInt32Limit) | (uint32(s2[2]) + jxrSafePixelInt32Limit) | (uint32(s2[3]) + jxrSafePixelInt32Limit)
						if acc < jxrSafePixelInt32Limit<<1 {
							for k := range 4 {
								v0, v1, v2 := s0[k], s1[k], s2[k]
								t := -v1
								g := v0 - (t >> 1)
								r := t + g - ((v2 + 1) >> 1)
								b := v2 + r
								out[o] = uint16(min(high32, max(0, (r+offRound32)>>scale)))
								out[o+1] = uint16(min(high32, max(0, (g+offRound32)>>scale)))
								out[o+2] = uint16(min(high32, max(0, (b+offRound32)>>scale)))
								o += stride
							}
						} else {
							var ov uint64
							for k := range 4 {
								v0, v1, v2 := int64(s0[k]), int64(s1[k]), int64(s2[k])
								t := -v1
								g := v0 - (t >> 1)
								r := t + g - ((v2 + 1) >> 1)
								b := v2 + r
								r0, g0, b0 := r+off, g+off, b+off
								ov |= (uint64(t) + jxrInt32Bias) | (uint64(g) + jxrInt32Bias) | (uint64(r) + jxrInt32Bias) | (uint64(b) + jxrInt32Bias) | (uint64(r0) + jxrInt32Bias) | (uint64(g0) + jxrInt32Bias) | (uint64(b0) + jxrInt32Bias)
								out[o] = uint16(min(high, max(0, (r0+round)>>scale)))
								out[o+1] = uint16(min(high, max(0, (g0+round)>>scale)))
								out[o+2] = uint16(min(high, max(0, (b0+round)>>scale)))
								o += stride
							}
							if ov>>32 != 0 {
								return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
							}
						}
						if fusedAlpha {
							ax := axBase + i
							aIdx := aRowBase + (ax>>4)*aStride + (ax&12)<<2
							as := aData[aIdx : aIdx+4]
							ao := i*stride + 3
							for k := range 4 {
								ay0 := int64(as[k]) + aOff
								if (uint64(ay0)+jxrInt32Bias)>>32 != 0 {
									return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
								}
								out[ao+k*stride] = uint16(min(aHigh, max(0, (ay0+aRound)>>aScale)))
							}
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
						r0, g0, b0 := r+off, g+off, b+off
						ov := (uint64(t) + jxrInt32Bias) | (uint64(g) + jxrInt32Bias) | (uint64(r) + jxrInt32Bias) | (uint64(b) + jxrInt32Bias) | (uint64(r0) + jxrInt32Bias) | (uint64(g0) + jxrInt32Bias) | (uint64(b0) + jxrInt32Bias)
						if ov>>32 != 0 {
							return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
						}
						o := i * stride
						out[o] = uint16(min(high, max(0, (r0+round)>>scale)))
						out[o+1] = uint16(min(high, max(0, (g0+round)>>scale)))
						out[o+2] = uint16(min(high, max(0, (b0+round)>>scale)))
						if fusedAlpha {
							ax := axBase + i
							ay0 := int64(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)]) + aOff
							if (uint64(ay0)+jxrInt32Bias)>>32 != 0 {
								return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
							}
							out[o+3] = uint16(min(aHigh, max(0, (ay0+aRound)>>aScale)))
						}
					}
				case 3:
					i := 0
					for ; i < n && (xBase+i)&3 != 0; i++ {
						sx := xBase + i
						idx := rowBase + (sx>>4)*vStride + (sx&12)<<2 + (sx & 3)
						y0, u0, w0 := int64(data[idx])+off, int64(data[idx+256])+off, int64(data[idx+512])+off
						if ((uint64(y0)+jxrInt32Bias)|(uint64(u0)+jxrInt32Bias)|(uint64(w0)+jxrInt32Bias))>>32 != 0 {
							return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
						}
						o := i * stride
						out[o] = uint16(min(high, max(0, (y0+round)>>scale)))
						out[o+1] = uint16(min(high, max(0, (u0+round)>>scale)))
						out[o+2] = uint16(min(high, max(0, (w0+round)>>scale)))
					}
					for ; i+4 <= n; i += 4 {
						sx := xBase + i
						idx := rowBase + (sx>>4)*vStride + (sx&12)<<2
						s0, s1, s2 := data[idx:idx+4], data[idx+256:idx+260], data[idx+512:idx+516]
						o := i * stride
						acc := (uint32(s0[0]) + jxrSafePixelInt32Limit) | (uint32(s0[1]) + jxrSafePixelInt32Limit) | (uint32(s0[2]) + jxrSafePixelInt32Limit) | (uint32(s0[3]) + jxrSafePixelInt32Limit) |
							(uint32(s1[0]) + jxrSafePixelInt32Limit) | (uint32(s1[1]) + jxrSafePixelInt32Limit) | (uint32(s1[2]) + jxrSafePixelInt32Limit) | (uint32(s1[3]) + jxrSafePixelInt32Limit) |
							(uint32(s2[0]) + jxrSafePixelInt32Limit) | (uint32(s2[1]) + jxrSafePixelInt32Limit) | (uint32(s2[2]) + jxrSafePixelInt32Limit) | (uint32(s2[3]) + jxrSafePixelInt32Limit)
						if acc < jxrSafePixelInt32Limit<<1 {
							for k := range 4 {
								out[o] = uint16(min(high32, max(0, (s0[k]+offRound32)>>scale)))
								out[o+1] = uint16(min(high32, max(0, (s1[k]+offRound32)>>scale)))
								out[o+2] = uint16(min(high32, max(0, (s2[k]+offRound32)>>scale)))
								o += stride
							}
							continue
						}
						var ov uint64
						for k := range 4 {
							y0, u0, w0 := int64(s0[k])+off, int64(s1[k])+off, int64(s2[k])+off
							ov |= (uint64(y0) + jxrInt32Bias) | (uint64(u0) + jxrInt32Bias) | (uint64(w0) + jxrInt32Bias)
							out[o] = uint16(min(high, max(0, (y0+round)>>scale)))
							out[o+1] = uint16(min(high, max(0, (u0+round)>>scale)))
							out[o+2] = uint16(min(high, max(0, (w0+round)>>scale)))
							o += stride
						}
						if ov>>32 != 0 {
							return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
						}
					}
					for ; i < n; i++ {
						sx := xBase + i
						idx := rowBase + (sx>>4)*vStride + (sx&12)<<2 + (sx & 3)
						y0, u0, w0 := int64(data[idx])+off, int64(data[idx+256])+off, int64(data[idx+512])+off
						if ((uint64(y0)+jxrInt32Bias)|(uint64(u0)+jxrInt32Bias)|(uint64(w0)+jxrInt32Bias))>>32 != 0 {
							return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
						}
						o := i * stride
						out[o] = uint16(min(high, max(0, (y0+round)>>scale)))
						out[o+1] = uint16(min(high, max(0, (u0+round)>>scale)))
						out[o+2] = uint16(min(high, max(0, (w0+round)>>scale)))
					}
				case 4:
					i := 0
					for ; i < n && (xBase+i)&3 != 0; i++ {
						sx := xBase + i
						idx := rowBase + (sx>>4)*vStride + (sx&12)<<2 + (sx & 3)
						cv, mv, yv, kv, ok := jxrFastUnsignedCMYK4(int64(data[idx]), int64(data[idx+256]), int64(data[idx+512]), int64(data[idx+768]), halfOff, round, high, scale)
						if !ok {
							return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
						}
						o := i * stride
						out[o], out[o+1], out[o+2], out[o+3] = cv, mv, yv, kv
					}
					for i+4 <= n {
						sx := xBase + i
						idx := rowBase + (sx>>4)*vStride + (sx&12)<<2
						if stride == 4 && sx&7 == 0 && i+8 <= n {
							if jxrPackCMYKInterleaved8(data[idx:], out[i*4:i*4+32], int32(halfOff), int32(round), high32, scale) {
								i += 8
								continue
							}
						}
						s0, s1, s2, s3 := data[idx:idx+4], data[idx+256:idx+260], data[idx+512:idx+516], data[idx+768:idx+772]
						o := i * stride
						acc := (uint32(s0[0]) + jxrSafePixelInt32Limit) | (uint32(s0[1]) + jxrSafePixelInt32Limit) | (uint32(s0[2]) + jxrSafePixelInt32Limit) | (uint32(s0[3]) + jxrSafePixelInt32Limit) |
							(uint32(s1[0]) + jxrSafePixelInt32Limit) | (uint32(s1[1]) + jxrSafePixelInt32Limit) | (uint32(s1[2]) + jxrSafePixelInt32Limit) | (uint32(s1[3]) + jxrSafePixelInt32Limit) |
							(uint32(s2[0]) + jxrSafePixelInt32Limit) | (uint32(s2[1]) + jxrSafePixelInt32Limit) | (uint32(s2[2]) + jxrSafePixelInt32Limit) | (uint32(s2[3]) + jxrSafePixelInt32Limit) |
							(uint32(s3[0]) + jxrSafePixelInt32Limit) | (uint32(s3[1]) + jxrSafePixelInt32Limit) | (uint32(s3[2]) + jxrSafePixelInt32Limit) | (uint32(s3[3]) + jxrSafePixelInt32Limit)
						if acc < jxrSafePixelInt32Limit<<1 {
							for k := range 4 {
								v0, v1, v2, v3 := s0[k], s1[k], s2[k], s3[k]
								kv := v3 + (v0 >> 1)
								mv := kv - v0 - (v1 >> 1)
								cv := v1 + mv + (v2 >> 1)
								yv := cv - v2
								out[o] = uint16(min(high32, max(0, (cv+posOff32)>>scale)))
								out[o+1] = uint16(min(high32, max(0, (mv+posOff32)>>scale)))
								out[o+2] = uint16(min(high32, max(0, (yv+posOff32)>>scale)))
								out[o+3] = uint16(min(high32, max(0, (kv+negOff32)>>scale)))
								o += stride
							}
							i += 4
							continue
						}
						for k := range 4 {
							cv, mv, yv, kv, ok := jxrFastUnsignedCMYK4(int64(s0[k]), int64(s1[k]), int64(s2[k]), int64(s3[k]), halfOff, round, high, scale)
							if !ok {
								return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
							}
							out[o], out[o+1], out[o+2], out[o+3] = cv, mv, yv, kv
							o += stride
						}
						i += 4
					}
					for ; i < n; i++ {
						sx := xBase + i
						idx := rowBase + (sx>>4)*vStride + (sx&12)<<2 + (sx & 3)
						cv, mv, yv, kv, ok := jxrFastUnsignedCMYK4(int64(data[idx]), int64(data[idx+256]), int64(data[idx+512]), int64(data[idx+768]), halfOff, round, high, scale)
						if !ok {
							return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
						}
						o := i * stride
						out[o], out[o+1], out[o+2], out[o+3] = cv, mv, yv, kv
					}
				case 5:
					i := 0
					for ; i < n && (xBase+i)&3 != 0; i++ {
						sx := xBase + i
						idx := rowBase + (sx>>4)*vStride + (sx&12)<<2 + (sx & 3)
						cv, mv, yv, kv, ok := jxrFastUnsignedCMYKDirect4(int64(data[idx]), int64(data[idx+256]), int64(data[idx+512]), int64(data[idx+768]), off, round, high, scale)
						if !ok {
							return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
						}
						o := i * stride
						out[o], out[o+1], out[o+2], out[o+3] = cv, mv, yv, kv
					}
					for i+4 <= n {
						sx := xBase + i
						idx := rowBase + (sx>>4)*vStride + (sx&12)<<2
						if stride == 4 && sx&7 == 0 && i+8 <= n {
							if jxrPackCMYKDirectInterleaved8(data[idx:], out[i*4:i*4+32], offRound32, high32, scale) {
								i += 8
								continue
							}
						}
						s0, s1, s2, s3 := data[idx:idx+4], data[idx+256:idx+260], data[idx+512:idx+516], data[idx+768:idx+772]
						o := i * stride
						acc := (uint32(s0[0]) + jxrSafePixelInt32Limit) | (uint32(s0[1]) + jxrSafePixelInt32Limit) | (uint32(s0[2]) + jxrSafePixelInt32Limit) | (uint32(s0[3]) + jxrSafePixelInt32Limit) |
							(uint32(s1[0]) + jxrSafePixelInt32Limit) | (uint32(s1[1]) + jxrSafePixelInt32Limit) | (uint32(s1[2]) + jxrSafePixelInt32Limit) | (uint32(s1[3]) + jxrSafePixelInt32Limit) |
							(uint32(s2[0]) + jxrSafePixelInt32Limit) | (uint32(s2[1]) + jxrSafePixelInt32Limit) | (uint32(s2[2]) + jxrSafePixelInt32Limit) | (uint32(s2[3]) + jxrSafePixelInt32Limit) |
							(uint32(s3[0]) + jxrSafePixelInt32Limit) | (uint32(s3[1]) + jxrSafePixelInt32Limit) | (uint32(s3[2]) + jxrSafePixelInt32Limit) | (uint32(s3[3]) + jxrSafePixelInt32Limit)
						if acc < jxrSafePixelInt32Limit<<1 {
							for k := range 4 {
								out[o] = uint16(min(high32, max(0, (s1[k]+offRound32)>>scale)))
								out[o+1] = uint16(min(high32, max(0, (s2[k]+offRound32)>>scale)))
								out[o+2] = uint16(min(high32, max(0, (s3[k]+offRound32)>>scale)))
								out[o+3] = uint16(min(high32, max(0, (s0[k]+offRound32)>>scale)))
								o += stride
							}
							i += 4
							continue
						}
						for k := range 4 {
							cv, mv, yv, kv, ok := jxrFastUnsignedCMYKDirect4(int64(s0[k]), int64(s1[k]), int64(s2[k]), int64(s3[k]), off, round, high, scale)
							if !ok {
								return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
							}
							out[o], out[o+1], out[o+2], out[o+3] = cv, mv, yv, kv
							o += stride
						}
						i += 4
					}
					for ; i < n; i++ {
						sx := xBase + i
						idx := rowBase + (sx>>4)*vStride + (sx&12)<<2 + (sx & 3)
						cv, mv, yv, kv, ok := jxrFastUnsignedCMYKDirect4(int64(data[idx]), int64(data[idx+256]), int64(data[idx+512]), int64(data[idx+768]), off, round, high, scale)
						if !ok {
							return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
						}
						o := i * stride
						out[o], out[o+1], out[o+2], out[o+3] = cv, mv, yv, kv
					}
				}
				if alphaView != nil && !fusedAlpha {
					axBase := start + aLeft
					i := 0
					for ; i < n && (axBase+i)&3 != 0; i++ {
						ax := axBase + i
						y0 := int64(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)]) + aOff
						if (uint64(y0)+jxrInt32Bias)>>32 != 0 {
							return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
						}
						out[i*stride+ch] = uint16(min(aHigh, max(0, (y0+aRound)>>aScale)))
					}
					for ; i+4 <= n; i += 4 {
						ax := axBase + i
						idx := aRowBase + (ax>>4)*aStride + (ax&12)<<2
						s := aData[idx : idx+4]
						o := i*stride + ch
						a0, a1, a2, a3 := s[0], s[1], s[2], s[3]
						if ((uint32(a0) + jxrSafePixelInt32Limit) | (uint32(a1) + jxrSafePixelInt32Limit) | (uint32(a2) + jxrSafePixelInt32Limit) | (uint32(a3) + jxrSafePixelInt32Limit)) < jxrSafePixelInt32Limit<<1 {
							out[o] = uint16(min(aHigh32, max(0, (a0+aOffRound32)>>aScale)))
							out[o+stride] = uint16(min(aHigh32, max(0, (a1+aOffRound32)>>aScale)))
							out[o+stride*2] = uint16(min(aHigh32, max(0, (a2+aOffRound32)>>aScale)))
							out[o+stride*3] = uint16(min(aHigh32, max(0, (a3+aOffRound32)>>aScale)))
							continue
						}
						y0, y1, y2, y3 := int64(a0)+aOff, int64(a1)+aOff, int64(a2)+aOff, int64(a3)+aOff
						if ((uint64(y0)+jxrInt32Bias)|(uint64(y1)+jxrInt32Bias)|(uint64(y2)+jxrInt32Bias)|(uint64(y3)+jxrInt32Bias))>>32 != 0 {
							return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
						}
						out[o] = uint16(min(aHigh, max(0, (y0+aRound)>>aScale)))
						out[o+stride] = uint16(min(aHigh, max(0, (y1+aRound)>>aScale)))
						out[o+stride*2] = uint16(min(aHigh, max(0, (y2+aRound)>>aScale)))
						out[o+stride*3] = uint16(min(aHigh, max(0, (y3+aRound)>>aScale)))
					}
					for ; i < n; i++ {
						ax := axBase + i
						y0 := int64(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)]) + aOff
						if (uint64(y0)+jxrInt32Bias)>>32 != 0 {
							return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
						}
						out[i*stride+ch] = uint16(min(aHigh, max(0, (y0+aRound)>>aScale)))
					}
				}
			}
		}
		return runCtx.Err()
	}
	var err error
	if source.primary.workers > 1 && ht >= 32 && w*ht >= 16384 {
		workers, chunkRows, tasks := jxrMacroChunkPlan(ht, 16, source.primary.workers)
		err = runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
			startY := task * chunkRows
			return runRows(runCtx, startY, min(startY+chunkRows, ht))
		})
	} else {
		err = runRows(ctx, 0, ht)
	}
	if err != nil {
		return true, err
	}
	if err := ctx.Err(); err != nil {
		return true, err
	}
	return true, nil
}

// decodeFloat32Fast 对无旋转无子采样的三十二位浮点灰度及RGB格式直接重建单精度位模式，跳过逐像素通用调度
// 入参: ctx Context, state 主码流重建状态, views 主平面样本视图, alphaView 透明度样本视图, alphaHeader 透明度图像头, alphaPlane 透明度平面, pixels 目标像素存储
// 返回: bool 是否已由快路径完成, error 数值范围或取消错误
func (source *jxrRasterSource) decodeFloat32Fast(ctx context.Context, state *jxrCoefficientImage, views []jxrComponentView, alphaView *jxrComponentView, alphaHeader *jxrHeader, alphaPlane *jxrCoefficients, pixels *imageComponents) (bool, error) {
	c := &source.container
	h, p := &state.header, &state.primary.plane
	if c.format.number != jxrFloat || c.transform != 0 || h.depth != 7 || p.mantissa > 23 || pixels.words == nil {
		return false, nil
	}
	if !((h.color == 0 && p.color == 0 && p.channels == 1 && c.format.channels == 1) || (h.color == 7 && p.color == 3 && p.channels == 3 && c.format.channels == 3)) {
		return false, nil
	}
	w, ht := int(c.width), int(c.height)
	left, top := int(h.left), int(h.top)
	if w <= 0 || ht <= 0 || left < 0 || top < 0 || len(views) != p.channels || len(views[0].data) == 0 {
		return false, nil
	}
	vStride, vCols := views[0].stride, views[0].columns
	if left+w > views[0].width || top+ht > views[0].height {
		return false, nil
	}
	for i := range views {
		v := &views[i]
		if len(v.data) != len(views[0].data) || &v.data[0] != &views[0].data[0] || v.xShift != 4 || v.yShift != 4 || v.micro != 4 || v.stride != vStride || v.columns != vCols || v.offset != i*256 {
			return false, nil
		}
	}
	data := views[0].data
	maxIdx := ((top+ht-1)>>4*vCols+(left+w-1)>>4)*vStride + (p.channels-1)*256 + 255
	if maxIdx >= len(data) {
		return false, nil
	}
	stride := c.format.channels
	if pixels.alpha {
		stride++
	}
	if len(pixels.words) < w*ht*stride || pixels.alpha != (alphaView != nil) {
		return false, nil
	}
	var aData []int32
	var aStride, aCols, aOffset, aLeft, aTop int
	var aMantissa, aBias uint8
	var aScaled bool
	if alphaView != nil {
		if alphaPlane == nil || alphaHeader.depth != 7 || alphaPlane.plane.color != 0 || alphaPlane.plane.channels != 1 || alphaPlane.plane.mantissa > 23 {
			return false, nil
		}
		aLeft, aTop = int(alphaHeader.left), int(alphaHeader.top)
		if len(alphaView.data) == 0 || alphaView.xShift != 4 || alphaView.yShift != 4 || alphaView.micro != 4 || aLeft < 0 || aTop < 0 || aLeft+w > alphaView.width || aTop+ht > alphaView.height {
			return false, nil
		}
		aData, aStride, aCols, aOffset = alphaView.data, alphaView.stride, alphaView.columns, alphaView.offset
		aMaxIdx := ((aTop+ht-1)>>4*aCols+(aLeft+w-1)>>4)*aStride + aOffset + 255
		if aMaxIdx >= len(aData) {
			return false, nil
		}
		_ = aData[aMaxIdx]
		aMantissa, aBias, aScaled = alphaPlane.plane.mantissa, alphaPlane.plane.exponent, alphaPlane.plane.scaled
	}
	mantissa, bias, scaled := p.mantissa, p.exponent, p.scaled
	f32Params := makeJXRFloat32PackParams(mantissa, bias, scaled, aMantissa, aBias, aScaled)
	ch := c.format.channels
	dst := pixels.words
	_ = data[maxIdx]
	runRows := func(runCtx context.Context, startY, endY int) error {
		for y := startY; y < endY; y++ {
			if err := runCtx.Err(); err != nil {
				return err
			}
			sy := y + top
			rowBase := (sy>>4)*vCols*vStride + (sy&12)<<4 + (sy&3)<<2
			aRowBase := 0
			if alphaView != nil {
				ay := y + aTop
				aRowBase = (ay>>4)*aCols*aStride + aOffset + (ay&12)<<4 + (ay&3)<<2
			}
			outRow := dst[y*w*stride : (y+1)*w*stride]
			for start := 0; start < w; start += 1024 {
				if start > 0 {
					if err := runCtx.Err(); err != nil {
						return err
					}
				}
				end := min(start+1024, w)
				n := end - start
				out := outRow[start*stride : end*stride]
				_ = out[n*stride-1]
				xBase := start + left
				axBase := start + aLeft
				fusedAlpha := alphaView != nil && (left&7) == (aLeft&7)
				if h.color == 0 {
					i := 0
					for ; i < n && (xBase+i)&3 != 0; i++ {
						sx := xBase + i
						v := int64(data[rowBase+(sx>>4)*vStride+(sx&12)<<2+(sx&3)])
						if scaled {
							v = (v + 3) >> 3
						}
						if v == -1<<31 {
							return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
						}
						o := i * stride
						out[o] = jxrFloat32BitsFast(v, mantissa, bias)
						if fusedAlpha {
							ax := axBase + i
							av := int64(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)])
							if aScaled {
								av = (av + 3) >> 3
							}
							if av == -1<<31 {
								return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
							}
							out[o+1] = jxrFloat32BitsFast(av, aMantissa, aBias)
						}
					}
					for i+4 <= n {
						sx := xBase + i
						idx := rowBase + (sx>>4)*vStride + (sx&12)<<2
						if sx&7 == 0 && i+8 <= n {
							if stride == 1 {
								if jxrPackFloat32Gray8(data[idx:], out[i:i+8], &f32Params) {
									i += 8
									continue
								}
							} else if fusedAlpha && stride == 2 {
								ax := axBase + i
								aIdx := aRowBase + (ax>>4)*aStride + (ax&12)<<2
								if jxrPackFloat32GrayA8(data[idx:], aData[aIdx:], out[i*2:i*2+16], &f32Params) {
									i += 8
									continue
								}
							}
						}
						s := data[idx : idx+4]
						o := i * stride
						for k := range 4 {
							v := int64(s[k])
							if scaled {
								v = (v + 3) >> 3
							}
							if v == -1<<31 {
								return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
							}
							out[o] = jxrFloat32BitsFast(v, mantissa, bias)
							o += stride
						}
						if fusedAlpha {
							ax := axBase + i
							aIdx := aRowBase + (ax>>4)*aStride + (ax&12)<<2
							as := aData[aIdx : aIdx+4]
							ao := i*stride + 1
							for k := range 4 {
								av := int64(as[k])
								if aScaled {
									av = (av + 3) >> 3
								}
								if av == -1<<31 {
									return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
								}
								out[ao] = jxrFloat32BitsFast(av, aMantissa, aBias)
								ao += stride
							}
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
							return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
						}
						o := i * stride
						out[o] = jxrFloat32BitsFast(v, mantissa, bias)
						if fusedAlpha {
							ax := axBase + i
							av := int64(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)])
							if aScaled {
								av = (av + 3) >> 3
							}
							if av == -1<<31 {
								return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
							}
							out[o+1] = jxrFloat32BitsFast(av, aMantissa, aBias)
						}
					}
				} else {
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
							return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
						}
						if scaled {
							r, g, b = (r+3)>>3, (g+3)>>3, (b+3)>>3
						}
						if r == -1<<31 || g == -1<<31 || b == -1<<31 {
							return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
						}
						o := i * stride
						out[o] = jxrFloat32BitsFast(r, mantissa, bias)
						out[o+1] = jxrFloat32BitsFast(g, mantissa, bias)
						out[o+2] = jxrFloat32BitsFast(b, mantissa, bias)
						if fusedAlpha {
							ax := axBase + i
							av := int64(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)])
							if aScaled {
								av = (av + 3) >> 3
							}
							if av == -1<<31 {
								return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
							}
							out[o+3] = jxrFloat32BitsFast(av, aMantissa, aBias)
						}
					}
					for i+4 <= n {
						sx := xBase + i
						idx := rowBase + (sx>>4)*vStride + (sx&12)<<2
						if sx&7 == 0 && i+8 <= n {
							if stride == 3 {
								if jxrPackFloat32RGB8(data[idx:], out[i*3:i*3+24], &f32Params) {
									i += 8
									continue
								}
							} else if fusedAlpha && stride == 4 {
								ax := axBase + i
								aIdx := aRowBase + (ax>>4)*aStride + (ax&12)<<2
								if jxrPackFloat32RGBA8(data[idx:], aData[aIdx:], out[i*4:i*4+32], &f32Params) {
									i += 8
									continue
								}
							}
						}
						s0, s1, s2 := data[idx:idx+4], data[idx+256:idx+260], data[idx+512:idx+516]
						o := i * stride
						for k := range 4 {
							v0, v1, v2 := int64(s0[k]), int64(s1[k]), int64(s2[k])
							t := -v1
							g := v0 - (t >> 1)
							r := t + g - ((v2 + 1) >> 1)
							b := v2 + r
							if ((uint64(t)+jxrInt32Bias)|(uint64(g)+jxrInt32Bias)|(uint64(r)+jxrInt32Bias)|(uint64(b)+jxrInt32Bias))>>32 != 0 {
								return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
							}
							if scaled {
								r, g, b = (r+3)>>3, (g+3)>>3, (b+3)>>3
							}
							if r == -1<<31 || g == -1<<31 || b == -1<<31 {
								return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
							}
							out[o] = jxrFloat32BitsFast(r, mantissa, bias)
							out[o+1] = jxrFloat32BitsFast(g, mantissa, bias)
							out[o+2] = jxrFloat32BitsFast(b, mantissa, bias)
							o += stride
						}
						if fusedAlpha {
							ax := axBase + i
							aIdx := aRowBase + (ax>>4)*aStride + (ax&12)<<2
							as := aData[aIdx : aIdx+4]
							ao := i*stride + 3
							for k := range 4 {
								av := int64(as[k])
								if aScaled {
									av = (av + 3) >> 3
								}
								if av == -1<<31 {
									return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
								}
								out[ao] = jxrFloat32BitsFast(av, aMantissa, aBias)
								ao += stride
							}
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
							return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
						}
						if scaled {
							r, g, b = (r+3)>>3, (g+3)>>3, (b+3)>>3
						}
						if r == -1<<31 || g == -1<<31 || b == -1<<31 {
							return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
						}
						o := i * stride
						out[o] = jxrFloat32BitsFast(r, mantissa, bias)
						out[o+1] = jxrFloat32BitsFast(g, mantissa, bias)
						out[o+2] = jxrFloat32BitsFast(b, mantissa, bias)
						if fusedAlpha {
							ax := axBase + i
							av := int64(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)])
							if aScaled {
								av = (av + 3) >> 3
							}
							if av == -1<<31 {
								return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
							}
							out[o+3] = jxrFloat32BitsFast(av, aMantissa, aBias)
						}
					}
				}
				if alphaView != nil && !fusedAlpha {
					for i := range n {
						ax := axBase + i
						v := int64(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)])
						if aScaled {
							v = (v + 3) >> 3
						}
						if v == -1<<31 {
							return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
						}
						out[i*stride+ch] = jxrFloat32BitsFast(v, aMantissa, aBias)
					}
				}
			}
		}
		return runCtx.Err()
	}
	var err error
	if source.primary.workers > 1 && ht >= 32 && w*ht >= 16384 {
		workers, chunkRows, tasks := jxrMacroChunkPlan(ht, 16, source.primary.workers)
		err = runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
			startY := task * chunkRows
			return runRows(runCtx, startY, min(startY+chunkRows, ht))
		})
	} else {
		err = runRows(ctx, 0, ht)
	}
	if err != nil {
		return true, err
	}
	return true, ctx.Err()
}

// decodeFloat16Fast 对无旋转无子采样的半精度浮点灰度及RGB格式执行向量化逆变换、位组装及透明度单趟融合写出
// 入参: ctx Context, state 主码流重建状态, views 主平面样本视图, alphaView 透明度样本视图, alphaHeader 透明度图像头, alphaPlane 透明度平面, pixels 目标像素存储
// 返回: bool 是否已由快路径完成, error 数值范围或取消错误
func (source *jxrRasterSource) decodeFloat16Fast(ctx context.Context, state *jxrCoefficientImage, views []jxrComponentView, alphaView *jxrComponentView, alphaHeader *jxrHeader, alphaPlane *jxrCoefficients, pixels *imageComponents) (bool, error) {
	c := &source.container
	h, p := &state.header, &state.primary.plane
	if c.format.number != jxrHalf || c.transform != 0 || h.depth != 4 || pixels.words != nil || pixels.values == nil {
		return false, nil
	}
	if !((h.color == 0 && p.color == 0 && p.channels == 1 && c.format.channels == 1) || (h.color == 7 && p.color == 3 && p.channels == 3 && c.format.channels == 3)) {
		return false, nil
	}
	w, ht := int(c.width), int(c.height)
	left, top := int(h.left), int(h.top)
	if w <= 0 || ht <= 0 || left < 0 || top < 0 || len(views) != p.channels || len(views[0].data) == 0 {
		return false, nil
	}
	vStride, vCols := views[0].stride, views[0].columns
	if left+w > views[0].width || top+ht > views[0].height {
		return false, nil
	}
	for i := range views {
		v := &views[i]
		if len(v.data) != len(views[0].data) || &v.data[0] != &views[0].data[0] || v.xShift != 4 || v.yShift != 4 || v.micro != 4 || v.stride != vStride || v.columns != vCols || v.offset != i*256 {
			return false, nil
		}
	}
	data := views[0].data
	maxIdx := ((top+ht-1)>>4*vCols+(left+w-1)>>4)*vStride + (p.channels-1)*256 + 255
	if maxIdx >= len(data) {
		return false, nil
	}
	stride := c.format.channels
	if pixels.alpha {
		stride++
	}
	if len(pixels.values) < w*ht*stride || pixels.alpha != (alphaView != nil) {
		return false, nil
	}
	var aData []int32
	var aStride, aCols, aOffset, aLeft, aTop int
	var aScaled bool
	if alphaView != nil {
		if alphaPlane == nil || alphaHeader.depth != 4 || alphaPlane.plane.color != 0 || alphaPlane.plane.channels != 1 {
			return false, nil
		}
		aLeft, aTop = int(alphaHeader.left), int(alphaHeader.top)
		if len(alphaView.data) == 0 || alphaView.xShift != 4 || alphaView.yShift != 4 || alphaView.micro != 4 || aLeft < 0 || aTop < 0 || aLeft+w > alphaView.width || aTop+ht > alphaView.height {
			return false, nil
		}
		aData, aStride, aCols, aOffset = alphaView.data, alphaView.stride, alphaView.columns, alphaView.offset
		aMaxIdx := ((aTop+ht-1)>>4*aCols+(aLeft+w-1)>>4)*aStride + aOffset + 255
		if aMaxIdx >= len(aData) {
			return false, nil
		}
		_ = aData[aMaxIdx]
		aScaled = alphaPlane.plane.scaled
	}
	scaled := p.scaled
	ch := c.format.channels
	dst := pixels.values
	_ = data[maxIdx]
	runRows := func(runCtx context.Context, startY, endY int) error {
		for y := startY; y < endY; y++ {
			if err := runCtx.Err(); err != nil {
				return err
			}
			sy := y + top
			rowBase := (sy>>4)*vCols*vStride + (sy&12)<<4 + (sy&3)<<2
			aRowBase := 0
			if alphaView != nil {
				ay := y + aTop
				aRowBase = (ay>>4)*aCols*aStride + aOffset + (ay&12)<<4 + (ay&3)<<2
			}
			outRow := dst[y*w*stride : (y+1)*w*stride]
			for start := 0; start < w; start += 1024 {
				if start > 0 {
					if err := runCtx.Err(); err != nil {
						return err
					}
				}
				end := min(start+1024, w)
				n := end - start
				out := outRow[start*stride : end*stride]
				_ = out[n*stride-1]
				xBase := start + left
				axBase := start + aLeft
				fusedAlpha := alphaView != nil && (left&7) == (aLeft&7)
				if h.color == 0 {
					i := 0
					for ; i < n && (xBase+i)&3 != 0; i++ {
						sx := xBase + i
						o := i * stride
						out[o] = jxrFloat16AssembleInt32(data[rowBase+(sx>>4)*vStride+(sx&12)<<2+(sx&3)], scaled)
						if fusedAlpha {
							ax := axBase + i
							out[o+1] = jxrFloat16AssembleInt32(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)], aScaled)
						}
					}
					for i+4 <= n {
						sx := xBase + i
						idx := rowBase + (sx>>4)*vStride + (sx&12)<<2
						if sx&7 == 0 && i+8 <= n {
							if stride == 1 {
								if jxrPackFloat16Gray8(data[idx:], out[i:i+8], scaled) {
									i += 8
									continue
								}
							} else if fusedAlpha && stride == 2 {
								ax := axBase + i
								aIdx := aRowBase + (ax>>4)*aStride + (ax&12)<<2
								if jxrPackFloat16GrayA8(data[idx:], aData[aIdx:], out[i*2:i*2+16], scaled, aScaled) {
									i += 8
									continue
								}
							}
						}
						s := data[idx : idx+4]
						o := i * stride
						for k := range 4 {
							out[o] = jxrFloat16AssembleInt32(s[k], scaled)
							o += stride
						}
						if fusedAlpha {
							ax := axBase + i
							aIdx := aRowBase + (ax>>4)*aStride + (ax&12)<<2
							as := aData[aIdx : aIdx+4]
							ao := i*stride + 1
							for k := range 4 {
								out[ao] = jxrFloat16AssembleInt32(as[k], aScaled)
								ao += stride
							}
						}
						i += 4
					}
					for ; i < n; i++ {
						sx := xBase + i
						o := i * stride
						out[o] = jxrFloat16AssembleInt32(data[rowBase+(sx>>4)*vStride+(sx&12)<<2+(sx&3)], scaled)
						if fusedAlpha {
							ax := axBase + i
							out[o+1] = jxrFloat16AssembleInt32(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)], aScaled)
						}
					}
				} else {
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
							return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
						}
						o := i * stride
						out[o] = jxrFloat16AssembleInt32(int32(r), scaled)
						out[o+1] = jxrFloat16AssembleInt32(int32(g), scaled)
						out[o+2] = jxrFloat16AssembleInt32(int32(b), scaled)
						if fusedAlpha {
							ax := axBase + i
							out[o+3] = jxrFloat16AssembleInt32(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)], aScaled)
						}
					}
					for i+4 <= n {
						sx := xBase + i
						idx := rowBase + (sx>>4)*vStride + (sx&12)<<2
						if sx&7 == 0 && i+8 <= n {
							if stride == 3 {
								if jxrPackFloat16RGB8(data[idx:], out[i*3:i*3+24], scaled) {
									i += 8
									continue
								}
							} else if fusedAlpha && stride == 4 {
								ax := axBase + i
								aIdx := aRowBase + (ax>>4)*aStride + (ax&12)<<2
								if jxrPackFloat16RGBA8(data[idx:], aData[aIdx:], out[i*4:i*4+32], scaled, aScaled) {
									i += 8
									continue
								}
							}
						}
						s0, s1, s2 := data[idx:idx+4], data[idx+256:idx+260], data[idx+512:idx+516]
						o := i * stride
						for k := range 4 {
							v0, v1, v2 := int64(s0[k]), int64(s1[k]), int64(s2[k])
							t := -v1
							g := v0 - (t >> 1)
							r := t + g - ((v2 + 1) >> 1)
							b := v2 + r
							if ((uint64(t)+jxrInt32Bias)|(uint64(g)+jxrInt32Bias)|(uint64(r)+jxrInt32Bias)|(uint64(b)+jxrInt32Bias))>>32 != 0 {
								return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
							}
							out[o] = jxrFloat16AssembleInt32(int32(r), scaled)
							out[o+1] = jxrFloat16AssembleInt32(int32(g), scaled)
							out[o+2] = jxrFloat16AssembleInt32(int32(b), scaled)
							o += stride
						}
						if fusedAlpha {
							ax := axBase + i
							aIdx := aRowBase + (ax>>4)*aStride + (ax&12)<<2
							as := aData[aIdx : aIdx+4]
							ao := i*stride + 3
							for k := range 4 {
								out[ao] = jxrFloat16AssembleInt32(as[k], aScaled)
								ao += stride
							}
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
							return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
						}
						o := i * stride
						out[o] = jxrFloat16AssembleInt32(int32(r), scaled)
						out[o+1] = jxrFloat16AssembleInt32(int32(g), scaled)
						out[o+2] = jxrFloat16AssembleInt32(int32(b), scaled)
						if fusedAlpha {
							ax := axBase + i
							out[o+3] = jxrFloat16AssembleInt32(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)], aScaled)
						}
					}
				}
				if alphaView != nil && !fusedAlpha {
					for i := range n {
						ax := axBase + i
						out[i*stride+ch] = jxrFloat16AssembleInt32(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)], aScaled)
					}
				}
			}
		}
		return runCtx.Err()
	}
	var err error
	if source.primary.workers > 1 && ht >= 32 && w*ht >= 16384 {
		workers, chunkRows, tasks := jxrMacroChunkPlan(ht, 16, source.primary.workers)
		err = runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
			startY := task * chunkRows
			return runRows(runCtx, startY, min(startY+chunkRows, ht))
		})
	} else {
		err = runRows(ctx, 0, ht)
	}
	if err != nil {
		return true, err
	}
	return true, ctx.Err()
}

// Config 返回方向变换后的标准显示尺寸与颜色模型，与DecodeDisplay及DecodeConfigContext一致
// 返回: image.Config 标准显示配置
func (d *Decoder) Config() image.Config {
	return image.Config{
		ColorModel: jxrConfigColorModel(d.info),
		Width:      d.info.Bounds.Dx(),
		Height:     d.info.Bounds.Dy(),
	}
}

// DecodeDisplay 在当前解码器资源上限内直接解码为标准sRGB显示图像
// 八位无符号灰度、RGB与非预乘RGBA直出*image.Gray、*image.RGBA或*image.NRGBA；其余按十六位*image.NRGBA64输出
// 入参: ctx Context，nil采用Background
// 返回: image.Image 标准显示图像, error 解码、颜色、资源或取消错误
func (d *Decoder) DecodeDisplay(ctx context.Context) (image.Image, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	img, err := d.decodeDisplayImage(ctx)
	if err != nil {
		return nil, wrapJXRError("DecodeDisplay", err)
	}
	return img, nil
}

// decodeDisplayImage 在已打开解码器上执行标准sRGB图像解码及显示映射
// 入参: ctx 已规范化Context
// 返回: image.Image 标准显示图像, error 解码、颜色、资源或取消错误
func (d *Decoder) decodeDisplayImage(ctx context.Context) (image.Image, error) {
	info := d.info
	bounds := info.Bounds
	count := uint64(bounds.Dx()) * uint64(bounds.Dy())
	maxInt := uint64(^uint(0) >> 1)
	target, bpp := jxrConfigDisplayTarget(info)
	if count > maxInt/bpp {
		return nil, &LimitError{Resource: "max memory bytes", Limit: maxInt, Required: jxrSaturatedMul(count, bpp), Detail: "display image memory"}
	}
	outBytes := count * bpp
	if outBytes >= d.limits.MaxMemoryBytes {
		return nil, &LimitError{Resource: "max memory bytes", Limit: d.limits.MaxMemoryBytes, Required: jxrSaturatedAdd(outBytes, 1), Detail: "display image memory"}
	}
	mapping, err := jxrManagedRasterDisplay(ctx, info, d.limits.MaxMemoryBytes-outBytes, 0, IntentRelative)
	if err != nil {
		return nil, err
	}
	if img, done, err := d.decodeDisplayDirect(ctx, mapping, target, outBytes); err != nil {
		return nil, err
	} else if done {
		return img, nil
	}
	raster, err := d.decodeReserved(ctx, outBytes)
	if err != nil {
		return nil, err
	}
	if target != jxrDisplayTargetNRGBA64 {
		return renderJXRDisplay8(ctx, raster, info, target)
	}
	return renderJXRDisplay(ctx, raster, info, mapping, ResampleNearest, nil)
}

// decodeUncompressedLocked 在持有锁时按指定显示区域解码无压缩容器图像，并严格计入常驻、输出及行缓冲预算
// 入参: ctx 已规范化Context, region 显示方向的目标区域, extra 调用方额外预留字节数
// 返回: *Raster 原生区域或整图, error 几何、数据、读取、资源或取消错误
func (d *Decoder) decodeUncompressedLocked(ctx context.Context, region image.Rectangle, extra uint64) (*Raster, error) {
	if extra >= d.limits.MaxMemoryBytes {
		return nil, &LimitError{Resource: "max memory bytes", Limit: d.limits.MaxMemoryBytes, Required: jxrSaturatedAdd(extra, 1), Detail: "uncompressed decoding memory budget"}
	}
	info, outputWork, err := jxrRegionInfo(d.info, region)
	if err != nil {
		return nil, err
	}
	c := &d.source.container
	layout, err := jxrMakeUncompressedLayout(c.pixelFormat[15], c.format, c.width, c.height, c.separateAlpha())
	if err != nil {
		return nil, err
	}
	rowWork := layout.rowBufferWork()
	retained := d.inputWork() + d.retainedHeaderWork()
	if _, ok := jxrWorkTotal(d.limits.MaxMemoryBytes, extra, retained, outputWork, rowWork); !ok {
		return nil, &LimitError{Resource: "max memory bytes", Limit: d.limits.MaxMemoryBytes, Required: jxrSaturatedAdd(jxrSaturatedAdd(extra, retained), jxrSaturatedAdd(outputWork, rowWork)), Detail: "uncompressed decoding memory budget"}
	}
	if rowWork > uint64(^uint(0)>>1) {
		return nil, &LimitError{Resource: "max memory bytes", Limit: uint64(^uint(0) >> 1), Required: rowWork, Detail: "uncompressed row buffer capacity"}
	}
	target, err := newRasterContext(ctx, info, Limits{MaxPixels: d.limits.MaxPixels, MaxMemoryBytes: outputWork})
	if err != nil {
		return nil, err
	}
	rowBuf, rowPool := getJXRByteBuf(int(layout.rowBytes))
	defer putJXRByteBuf(rowPool)
	var alphaBuf []byte
	var alphaPool *jxrByteBuf
	if !layout.planar && layout.separateAlpha {
		alphaBuf, alphaPool = getJXRByteBuf(int(layout.alphaRowBytes))
		defer putJXRByteBuf(alphaPool)
	}
	if err := d.decodeUncompressedInto(ctx, target, region, &layout, rowBuf, alphaBuf); err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return target, nil
}

// decodeUncompressedInto 逐行读取无压缩容器数据并解包至目标原生图像，支持随机输入与全部方向变换
// 入参: ctx Context, target 已按region初始化的目标原生图像, region 显示方向区域, layout 无压缩布局, rowBuf 主行缓冲, alphaBuf 可选独立透明度行缓冲
// 返回: error 范围、样本、读取或取消错误
func (d *Decoder) decodeUncompressedInto(ctx context.Context, target *Raster, region image.Rectangle, layout *jxrUncompressedLayout, rowBuf, alphaBuf []byte) error {
	c := &d.source.container
	codedW, codedH := int(c.width), int(c.height)
	dispW, dispH := d.info.Bounds.Dx(), d.info.Bounds.Dy()
	transform := uint8(c.transform)
	inverse := [8]uint8{0, 1, 2, 3, 7, 5, 6, 4}
	codedRect := jxrRegionPosition(region, dispW, dispH, inverse[transform])
	if layout.planar {
		step := int(layout.sampleBytes)
		for ci := range len(d.info.Components) {
			sx, sy, baseOffset, srcRowBytes, inAlpha := layout.planeSpec(ci)
			planeData, planeInput := c.image, c.imageInput
			if inAlpha {
				planeData, planeInput = c.alpha, c.alphaInput
			}
			cw, ch := codedW/sx, codedH/sy
			x0, x1 := codedRect.Min.X/sx, codedRect.Max.X/sx
			y0, y1 := codedRect.Min.Y/sy, codedRect.Max.Y/sy
			dComp := d.info.Components[ci]
			dx0, dy0 := region.Min.X/int(dComp.XStep), region.Min.Y/int(dComp.YStep)
			dstStride := target.planes[ci].bounds.Dx()
			buf := rowBuf[:int(srcRowBytes)]
			for cy := y0; cy < y1; cy++ {
				if err := ctx.Err(); err != nil {
					return err
				}
				if err := jxrReadUncompressedSpan(planeData, planeInput, ctx, baseOffset+uint64(cy)*srcRowBytes, buf); err != nil {
					return err
				}
				for cx := x0; cx < x1; cx++ {
					if cx&1023 == 0 {
						if err := ctx.Err(); err != nil {
							return err
						}
					}
					val, err := jxrUnpackUncompressedSample(buf[cx*step:], layout.sampleBytes, layout.tenBit)
					if err != nil {
						return err
					}
					px, py := jxrRasterPosition(cx, cy, cw, ch, transform)
					target.planes[ci].storeBits((py-dy0)*dstStride+(px-dx0), val)
				}
			}
		}
		return ctx.Err()
	}
	totalComp := layout.channels
	if layout.hasAlpha {
		totalComp++
	}
	var samples [9]uint32
	dstStride := region.Dx()
	for cy := codedRect.Min.Y; cy < codedRect.Max.Y; cy++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := jxrReadUncompressedSpan(c.image, c.imageInput, ctx, uint64(cy)*layout.rowBytes, rowBuf); err != nil {
			return err
		}
		if layout.separateAlpha {
			if err := jxrReadUncompressedSpan(c.alpha, c.alphaInput, ctx, uint64(cy)*layout.alphaRowBytes, alphaBuf); err != nil {
				return err
			}
		}
		for cx := codedRect.Min.X; cx < codedRect.Max.X; cx++ {
			if cx&1023 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			if err := jxrUnpackUncompressedPixel(layout, rowBuf, alphaBuf, cx, samples[:totalComp]); err != nil {
				return err
			}
			px, py := jxrRasterPosition(cx, cy, codedW, codedH, transform)
			at := (py-region.Min.Y)*dstStride + (px - region.Min.X)
			for ci := range totalComp {
				target.planes[ci].storeBits(at, samples[ci])
			}
		}
	}
	return ctx.Err()
}
