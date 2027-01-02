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
	"image/color"
	"math"
	"sync"
)

// jxrDisplayTargetNRGBA64等常量标识标准解码直出目标图像格式
const (
	jxrDisplayTargetNRGBA64 uint8 = iota
	jxrDisplayTargetGray8
	jxrDisplayTargetRGBA8
	jxrDisplayTargetNRGBA8
)

// jxrDirectModeNone等常量标识解码直出快路径使用的色彩转换管线模式
const (
	jxrDirectModeNone uint8 = iota
	jxrDirectModePremul
	jxrDirectModeICCFast8
	jxrDirectModeICCCLUT
	jxrDirectModeICCMatrix16
	jxrDirectModeCICP
)

// srgbLinearWordLUT 等变量保存线性与sRGB十六位及八位精确查表、八位反预乘表与单行复用池，确保与逐像素浮点路径逐位一致
var (
	jxrDisplayLinePool sync.Pool
	jxrUnpremul8To16   = func() [256][256]uint16 {
		var table [256][256]uint16
		for a := 1; a < 256; a++ {
			af := float64(a) / 255.0
			for c := range 256 {
				table[a][c] = displayWord((float64(c) / 255.0) / af)
			}
		}
		return table
	}()
	srgbLinearWordLUT = func() [4097]float64 {
		var table [4097]float64
		for i := range table {
			u := float64(i) / 4096.0
			v := u * u
			table[i] = (1.055*math.Pow(v, 1.0/2.4) - 0.055) * 65535.0
		}
		return table
	}()
	jxrByteToFloat64 = func() [256]float64 {
		var table [256]float64
		for i := range table {
			table[i] = float64(i) / 255.0
		}
		return table
	}()
	jxrSRGB8ToLinear = func() [256]float64 {
		var table [256]float64
		for i := range table {
			table[i] = jxrCICPInverseTransfer(float64(i)/255.0, 13, true)
		}
		return table
	}()
	jxrLinear8ToSRGB16 = func() [256]uint16 {
		var table [256]uint16
		for i := range table {
			table[i] = displayLinearWord(float64(i) / 255.0)
		}
		return table
	}()
)

// ColorTransform 将单个像素的原生颜色分量samples及原透明度alpha显式转换为非预乘sRGB三通道
// samples不含透明度且保持原生数值域与预乘状态，切片仅在本次调用内有效不得保留，无透明度时alpha为一
// 返回值仅在最终显示输出时裁剪并量化，非nil错误直接中止显示转换
type ColorTransform func(samples []float64, alpha float64) (red, green, blue float64, err error)

// DisplayOptions 指定原生分量取样、显式颜色变换、ICC意图及HDR峰值亮度，零值采用最近邻和内建基本显示策略
// Transform非nil时由调用方负责色彩和预乘；ApplyICC启用内建ICC颜色解释并按Intent选择渲染意图，Transform优先
// HDRPeakNits指定BT.2446方法A的HDR标称峰值亮度（零值对PQ默认10000、对HLG默认1000，不高于100 nit按相对100 nit物理裁剪，100至200 nit连续平滑过渡）
type DisplayOptions struct {
	Filter      ResampleFilter
	Transform   ColorTransform
	ApplyICC    bool
	Intent      RenderingIntent
	HDRPeakNits float64
}

// LinearOptions 指定线性浮点行读取的采样滤波、色彩管理、渲染意图、HLG峰值亮度及解预乘
// opts为nil时默认采用双线性滤波；ApplyICC启用内建ICC，ApplyCICP启用PTM CICP，ApplyICC优先于ApplyCICP
// HDRPeakNits指定HLG逆传递与BT.2100 OOTF的参考显示峰值亮度（零值默认1000 nit），Unpremultiply为真时解除预乘，输出未裁剪D65线性scRGB
type LinearOptions struct {
	Filter        ResampleFilter
	ApplyCICP     bool
	ApplyICC      bool
	Unpremultiply bool
	Intent        RenderingIntent
	HDRPeakNits   float64
}

// LinearReader 提供面向文档与HDR渲染引擎的按行线性scRGB浮点读取视图
// 每像素按顺序写入红、绿、蓝与透明度四个未裁剪float64值，保留负色域与大于一的高动态范围亮度
// 构造后完全不可变，当源Raster保持只读时支持多Goroutine安全并发调用ReadRow
type LinearReader struct {
	raster        *Raster
	info          Info
	components    []Component
	xTaps         [][]jxrAxisTap
	mapping       jxrDisplayMapping
	filter        ResampleFilter
	unpremultiply bool
	defaultLinear bool
	useNearest    bool
}

// RGBOptions 指定设备域非线性RGB行读取的采样滤波、CICP矩阵解码及解预乘
// opts为nil时默认采用双线性滤波；ApplyCICPMatrix为真时对YCC按PTM CICP矩阵与范围解码（无声明或矩阵未指定时回退默认BT.601）而不执行逆传递线性化或基色转换
// 忽略内嵌ICC与ColorHintUnspecified，保留负色域与大于一扩展范围供外部色彩管理管线使用
type RGBOptions struct {
	Filter          ResampleFilter
	ApplyCICPMatrix bool
	Unpremultiply   bool
}

// RGBReader 提供面向外部色彩管理管线的按行设备域RGB浮点读取视图
// 每像素按顺序写入红、绿、蓝与透明度四个未裁剪float64值，对YCC完成相位上采样与矩阵解码而不执行逆传递线性化
// 构造后完全不可变，当源Raster保持只读时支持多Goroutine安全并发调用ReadRow
type RGBReader struct {
	raster        *Raster
	info          Info
	components    []Component
	xTaps         [][]jxrAxisTap
	ycc           jxrYCCDecoder
	hasYCC        bool
	filter        ResampleFilter
	unpremultiply bool
	useNearest    bool
}

// ColorConverter 持有预解析的只读无锁ICC、CICP与HDR显示转换管线，供跨行带低内存逐行复用
// 构造后完全不可变，当源Raster保持只读时支持多Goroutine安全并发调用各逐行与跨行带转换方法
type ColorConverter struct {
	info      Info
	mapping   jxrDisplayMapping
	filter    ResampleFilter
	transform ColorTransform
}

// StripRegion 保存条带在完整显示网格中的矩形范围及其原生样本视图，供全方向无缝跨带转换定位上下或左右邻域
type StripRegion struct {
	Region image.Rectangle
	Raster *Raster
}

// jxrStripNeighbors 保存经显示几何解算后的上下或左右相邻条带指针，单次转换至多沿单轴存在邻带
type jxrStripNeighbors struct {
	top    *Raster
	bottom *Raster
	left   *Raster
	right  *Raster
}

// jxrAxisTap 保存单个显示列预计算的源样本索引与插值权重，供整幅图像逐行复用
type jxrAxisTap struct {
	x0 int
	x1 int
	fx float64
}

// jxrRowSampler 缓存单行重采样所需的垂直轴参数、预计算水平采样表与行底层切片，避免逐像素重算相位与边界
type jxrRowSampler struct {
	info          ComponentInfo
	xTaps         []jxrAxisTap
	vals0         []uint16
	vals1         []uint16
	words0        []uint32
	words1        []uint32
	stride        int
	srcW          int
	offsetX       float64
	fy            float64
	scaleDiv      float64
	nearest       bool
	direct        bool
	isFloat       bool
	unsignedPlain bool
	valid         bool
}

// jxrYCCFastRow 保存单行无符号YCC整行批处理所需的行切片、共享色度上采样参数与交织步长
type jxrYCCFastRow struct {
	yRow         []uint16
	cb0          []uint16
	cb1          []uint16
	cr0          []uint16
	cr1          []uint16
	aRow         []uint16
	taps         []jxrAxisTap
	step         int
	cbSrcW       int
	cbOffX       float64
	cbXStep      uint8
	fy           float64
	directChroma bool
	nearest      bool
}

// jxrCICPFastTable 保存八位无符号非HDR CICP灰度或RGB的预计算一维查表
type jxrCICPFastTable struct {
	grayWord   [256]uint16
	rgbWord    [3][256]uint16
	rgbLin     [3][256]float64
	directWord bool
}

// jxrDisplayStreamOutput 持有流式宏块行直出至标准显示图像所需的输出缓冲与缩放参数
type jxrDisplayStreamOutput struct {
	source     *jxrRasterSource
	mapping    *jxrDisplayMapping
	cicpLUT    *jxrCICPFastTable
	pix        []byte
	rowStride  int
	w          int
	ht         int
	aLeft      int
	inChannels int
	target     uint8
	directMode uint8
	precision  uint8
	hColor     uint8
	pColor     uint8
	scale8     bool
	off        int64
	round      int64
	high       int64
	scale      uint8
	aOff       int64
	aRound     int64
	aHigh      int64
	aScale     uint8
	spec       jxrUnsignedFastSpec
	aSpec      jxrUnsignedFastSpec
	hasAlpha   bool
	workers    int
}

// jxrCheckAlphaViewRing 校验全分辨率或三槽环形透明度单通道视图的边界与连续布局
// 入参: v 透明度视图, left, top 采样起点, width, height 采样尺寸
// 返回: jxrUnsignedViewLayout 视图基址与步长, uint8 环模式标志, [3]uint8 物理槽映射, bool 是否满足直访条件
func jxrCheckAlphaViewRing(v *jxrComponentView, left, top, width, height int) (jxrUnsignedViewLayout, uint8, [3]uint8, bool) {
	var layout jxrUnsignedViewLayout
	if v == nil || width <= 0 || height <= 0 || left < 0 || top < 0 || len(v.data) == 0 {
		return layout, 0, [3]uint8{}, false
	}
	if (v.ring != 0 && v.ring != 1) || v.xShift != 4 || v.yShift != 4 || v.micro != 4 || v.columns <= 0 || v.stride < 256 || v.offset < 0 {
		return layout, 0, [3]uint8{}, false
	}
	if left+width > v.width || top+height > v.height {
		return layout, 0, [3]uint8{}, false
	}
	maxRow := (top + height - 1) >> 4
	if v.ring != 0 {
		if maxRow >= 3 || v.ringRows[0] >= 3 || v.ringRows[1] >= 3 || v.ringRows[2] >= 3 {
			return layout, 0, [3]uint8{}, false
		}
		maxRow = max(int(v.ringRows[0]), max(int(v.ringRows[1]), int(v.ringRows[2])))
	}
	maxCol := (left + width - 1) >> 4
	if maxCol >= v.columns {
		return layout, 0, [3]uint8{}, false
	}
	maxIdx := (maxRow*v.columns+maxCol)*v.stride + v.offset + 255
	if maxIdx < 0 || maxIdx >= len(v.data) {
		return layout, 0, [3]uint8{}, false
	}
	return jxrUnsignedViewLayout{data: v.data, stride: v.stride, cols: v.columns, offset: v.offset}, v.ring, v.ringRows, true
}

// jxrSafeChromaScalar 判断已垂直插值的单个色度值是否处于三十二位安全融合范围内
// 入参: v 色度值
// 返回: bool 位于安全范围内时为真
func jxrSafeChromaScalar(v int64) bool {
	return uint64(v+int64(jxrSafePixelInt32Limit)) < uint64(jxrSafePixelInt32Limit)<<1
}

// jxrWriteUpsampledDirect8Span 使用六十四位精确算术对子采样RGB单行指定水平区间执行色度上采样与八位RGBA打包
// 入参: layout 上采样布局, lRowBase 亮度行基址, cRowBase0, cRowBase1 色度上下行基址, vW0, vW 垂直权重, singleRow 是否单行读取, wEven, wOdd 水平邻权重, sxStart 起始源列号, count 像素数, alignedAlpha 是否同步写入透明度, aData 透明度缓冲, aRowBase 透明度行基址, aStride 透明度宏块步长, aLeftStart 透明度起始源列号, aOff, aRound, aHigh, aScale 透明度缩放参数, dst 目标RGBA字节切片
// 返回: error 三十二位数值范围错误
func jxrWriteUpsampledDirect8Span(layout *jxrUpsampledViewLayout, lRowBase, cRowBase0, cRowBase1 int, vW0, vW int64, singleRow bool, wEven, wOdd int64, sxStart, count int, alignedAlpha bool, aData []int32, aRowBase, aStride, aLeftStart int, aOff, aRound, aHigh int64, aScale uint8, dst []byte) error {
	if count <= 0 {
		return nil
	}
	data, vStride, cWidth := layout.data, layout.stride, layout.cWidth
	off, round, high, scale := layout.off, layout.round, layout.high, layout.scale
	wEven0, wOdd0 := 8-wEven, 8-wOdd
	k := sxStart >> 1
	curU, curV := jxrLoadChromaSample(data, vStride, cRowBase0, cRowBase1, vW0, vW, singleRow, k)
	prevU, prevV := curU, curV
	if k > 0 && sxStart&1 == 0 {
		prevU, prevV = jxrLoadChromaSample(data, vStride, cRowBase0, cRowBase1, vW0, vW, singleRow, k-1)
	}
	nextU, nextV := curU, curV
	if (sxStart&1 != 0 || count > 1) && k+1 < cWidth {
		nextU, nextV = jxrLoadChromaSample(data, vStride, cRowBase0, cRowBase1, vW0, vW, singleRow, k+1)
	}
	x := 0
	if sxStart&1 != 0 {
		lIdx := lRowBase + (sxStart>>4)*vStride + (sxStart&12)<<2 + (sxStart & 3)
		u0 := (wOdd0*curU + wOdd*nextU + 4) >> 3
		v0 := (wOdd0*curV + wOdd*nextV + 4) >> 3
		r, g, b, ok := jxrFastUnsignedRGB3(int64(data[lIdx]), u0, v0, off, round, high, scale)
		if !ok {
			return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
		}
		ab := byte(0xff)
		if alignedAlpha {
			ax := aLeftStart
			av, aOK := jxrFastUnsignedGray1(int64(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)]), aOff, aRound, aHigh, aScale)
			if !aOK {
				return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
			}
			ab = byte(av)
		}
		dst[0], dst[1], dst[2], dst[3] = byte(r), byte(g), byte(b), ab
		prevU, prevV = curU, curV
		curU, curV = nextU, nextV
		k++
		x = 1
		if x+1 < count {
			if k+1 < cWidth {
				nextU, nextV = jxrLoadChromaSample(data, vStride, cRowBase0, cRowBase1, vW0, vW, singleRow, k+1)
			} else {
				nextU, nextV = curU, curV
			}
		}
	}
	for ; x+2 <= count; x += 2 {
		sx := sxStart + x
		lIdx := lRowBase + (sx>>4)*vStride + (sx&12)<<2 + (sx & 3)
		u0 := (wEven0*curU + wEven*prevU + 4) >> 3
		v0 := (wEven0*curV + wEven*prevV + 4) >> 3
		r0, g0, b0, ok0 := jxrFastUnsignedRGB3(int64(data[lIdx]), u0, v0, off, round, high, scale)
		u1 := (wOdd0*curU + wOdd*nextU + 4) >> 3
		v1 := (wOdd0*curV + wOdd*nextV + 4) >> 3
		r1, g1, b1, ok1 := jxrFastUnsignedRGB3(int64(data[lIdx+1]), u1, v1, off, round, high, scale)
		if !ok0 || !ok1 {
			return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
		}
		a0, a1 := byte(0xff), byte(0xff)
		if alignedAlpha {
			ax0, ax1 := aLeftStart+x, aLeftStart+x+1
			av0, aOK0 := jxrFastUnsignedGray1(int64(aData[aRowBase+(ax0>>4)*aStride+(ax0&12)<<2+(ax0&3)]), aOff, aRound, aHigh, aScale)
			av1, aOK1 := jxrFastUnsignedGray1(int64(aData[aRowBase+(ax1>>4)*aStride+(ax1&12)<<2+(ax1&3)]), aOff, aRound, aHigh, aScale)
			if !aOK0 || !aOK1 {
				return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
			}
			a0, a1 = byte(av0), byte(av1)
		}
		di := x * 4
		dst[di], dst[di+1], dst[di+2], dst[di+3] = byte(r0), byte(g0), byte(b0), a0
		dst[di+4], dst[di+5], dst[di+6], dst[di+7] = byte(r1), byte(g1), byte(b1), a1
		prevU, prevV = curU, curV
		curU, curV = nextU, nextV
		k++
		if x+3 < count {
			if k+1 < cWidth {
				nextU, nextV = jxrLoadChromaSample(data, vStride, cRowBase0, cRowBase1, vW0, vW, singleRow, k+1)
			} else {
				nextU, nextV = curU, curV
			}
		}
	}
	if x < count {
		sx := sxStart + x
		lIdx := lRowBase + (sx>>4)*vStride + (sx&12)<<2 + (sx & 3)
		u0 := (wEven0*curU + wEven*prevU + 4) >> 3
		v0 := (wEven0*curV + wEven*prevV + 4) >> 3
		r0, g0, b0, ok := jxrFastUnsignedRGB3(int64(data[lIdx]), u0, v0, off, round, high, scale)
		if !ok {
			return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
		}
		ab := byte(0xff)
		if alignedAlpha {
			ax := aLeftStart + x
			av, aOK := jxrFastUnsignedGray1(int64(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)]), aOff, aRound, aHigh, aScale)
			if !aOK {
				return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
			}
			ab = byte(av)
		}
		di := x * 4
		dst[di], dst[di+1], dst[di+2], dst[di+3] = byte(r0), byte(g0), byte(b0), ab
	}
	return nil
}

// jxrWriteUpsampledDirect64Span 使用六十四位精确算术对子采样RGB单行指定水平区间执行色度上采样与大端NRGBA64打包
// 入参: layout 上采样布局, lRowBase 亮度行基址, cRowBase0, cRowBase1 色度上下行基址, vW0, vW 垂直权重, singleRow 是否单行读取, wEven, wOdd 水平邻权重, sxStart 起始源列号, count 像素数, scale8 是否八位重复扩展, dst 目标NRGBA64字节切片
// 返回: error 三十二位数值范围错误
func jxrWriteUpsampledDirect64Span(layout *jxrUpsampledViewLayout, lRowBase, cRowBase0, cRowBase1 int, vW0, vW int64, singleRow bool, wEven, wOdd int64, sxStart, count int, scale8 bool, dst []byte) error {
	if count <= 0 {
		return nil
	}
	data, vStride, cWidth := layout.data, layout.stride, layout.cWidth
	off, round, high, scale := layout.off, layout.round, layout.high, layout.scale
	wEven0, wOdd0 := 8-wEven, 8-wOdd
	k := sxStart >> 1
	curU, curV := jxrLoadChromaSample(data, vStride, cRowBase0, cRowBase1, vW0, vW, singleRow, k)
	prevU, prevV := curU, curV
	if k > 0 && sxStart&1 == 0 {
		prevU, prevV = jxrLoadChromaSample(data, vStride, cRowBase0, cRowBase1, vW0, vW, singleRow, k-1)
	}
	nextU, nextV := curU, curV
	if (sxStart&1 != 0 || count > 1) && k+1 < cWidth {
		nextU, nextV = jxrLoadChromaSample(data, vStride, cRowBase0, cRowBase1, vW0, vW, singleRow, k+1)
	}
	x := 0
	if sxStart&1 != 0 {
		lIdx := lRowBase + (sxStart>>4)*vStride + (sxStart&12)<<2 + (sxStart & 3)
		u0 := (wOdd0*curU + wOdd*nextU + 4) >> 3
		v0 := (wOdd0*curV + wOdd*nextV + 4) >> 3
		r, g, b, ok := jxrFastUnsignedRGB3(int64(data[lIdx]), u0, v0, off, round, high, scale)
		if !ok {
			return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
		}
		rh, rl := jxrDirectExpand16(r, scale8)
		gh, gl := jxrDirectExpand16(g, scale8)
		bh, bl := jxrDirectExpand16(b, scale8)
		dst[0], dst[1], dst[2], dst[3], dst[4], dst[5], dst[6], dst[7] = rh, rl, gh, gl, bh, bl, 0xff, 0xff
		prevU, prevV = curU, curV
		curU, curV = nextU, nextV
		k++
		x = 1
		if x+1 < count {
			if k+1 < cWidth {
				nextU, nextV = jxrLoadChromaSample(data, vStride, cRowBase0, cRowBase1, vW0, vW, singleRow, k+1)
			} else {
				nextU, nextV = curU, curV
			}
		}
	}
	for ; x+2 <= count; x += 2 {
		sx := sxStart + x
		lIdx := lRowBase + (sx>>4)*vStride + (sx&12)<<2 + (sx & 3)
		u0 := (wEven0*curU + wEven*prevU + 4) >> 3
		v0 := (wEven0*curV + wEven*prevV + 4) >> 3
		r0, g0, b0, ok0 := jxrFastUnsignedRGB3(int64(data[lIdx]), u0, v0, off, round, high, scale)
		u1 := (wOdd0*curU + wOdd*nextU + 4) >> 3
		v1 := (wOdd0*curV + wOdd*nextV + 4) >> 3
		r1, g1, b1, ok1 := jxrFastUnsignedRGB3(int64(data[lIdx+1]), u1, v1, off, round, high, scale)
		if !ok0 || !ok1 {
			return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
		}
		di := x * 8
		rh0, rl0 := jxrDirectExpand16(r0, scale8)
		gh0, gl0 := jxrDirectExpand16(g0, scale8)
		bh0, bl0 := jxrDirectExpand16(b0, scale8)
		dst[di], dst[di+1], dst[di+2], dst[di+3], dst[di+4], dst[di+5], dst[di+6], dst[di+7] = rh0, rl0, gh0, gl0, bh0, bl0, 0xff, 0xff
		rh1, rl1 := jxrDirectExpand16(r1, scale8)
		gh1, gl1 := jxrDirectExpand16(g1, scale8)
		bh1, bl1 := jxrDirectExpand16(b1, scale8)
		dst[di+8], dst[di+9], dst[di+10], dst[di+11], dst[di+12], dst[di+13], dst[di+14], dst[di+15] = rh1, rl1, gh1, gl1, bh1, bl1, 0xff, 0xff
		prevU, prevV = curU, curV
		curU, curV = nextU, nextV
		k++
		if x+3 < count {
			if k+1 < cWidth {
				nextU, nextV = jxrLoadChromaSample(data, vStride, cRowBase0, cRowBase1, vW0, vW, singleRow, k+1)
			} else {
				nextU, nextV = curU, curV
			}
		}
	}
	if x < count {
		sx := sxStart + x
		lIdx := lRowBase + (sx>>4)*vStride + (sx&12)<<2 + (sx & 3)
		u0 := (wEven0*curU + wEven*prevU + 4) >> 3
		v0 := (wEven0*curV + wEven*prevV + 4) >> 3
		r0, g0, b0, ok := jxrFastUnsignedRGB3(int64(data[lIdx]), u0, v0, off, round, high, scale)
		if !ok {
			return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
		}
		di := x * 8
		rh, rl := jxrDirectExpand16(r0, scale8)
		gh, gl := jxrDirectExpand16(g0, scale8)
		bh, bl := jxrDirectExpand16(b0, scale8)
		dst[di], dst[di+1], dst[di+2], dst[di+3], dst[di+4], dst[di+5], dst[di+6], dst[di+7] = rh, rl, gh, gl, bh, bl, 0xff, 0xff
	}
	return nil
}

// jxrWriteUpsampledDirect8Row 融合执行子采样RGB单行的SIMD色度上采样、YCoCg逆变换与八位RGBA/NRGBA打包
// 入参: ctx Context, layout 上采样布局, sy 源亮度行号, left 源亮度列起点, w 行宽, hasAlpha 是否含透明度, alignedAlpha 透明度是否与亮度十六列对齐, aData 透明度样本切片, aRowBase 透明度行基址, aStride 透明度宏块步长, aLeft 透明度列起点, aOff, aRound, aHigh, aScale 透明度缩放参数, pixRow 目标行字节切片
// 返回: error 三十二位数值范围或取消错误
func jxrWriteUpsampledDirect8Row(ctx context.Context, layout *jxrUpsampledViewLayout, sy, left, w int, hasAlpha, alignedAlpha bool, aData []int32, aRowBase, aStride, aLeft int, aOff, aRound, aHigh int64, aScale uint8, pixRow []byte) error {
	lRowBase, cRowBase0, cRowBase1, vW0, vW, singleRow, wEven, wOdd := jxrUpsampledRowSetup(layout, sy)
	bodyStart := (16 - (left & 15)) & 15
	if bodyStart > w {
		bodyStart = w
	}
	if bodyStart > 0 {
		if err := jxrWriteUpsampledDirect8Span(layout, lRowBase, cRowBase0, cRowBase1, vW0, vW, singleRow, wEven, wOdd, left, bodyStart, alignedAlpha, aData, aRowBase, aStride, aLeft, aOff, aRound, aHigh, aScale, pixRow[:bodyStart*4]); err != nil {
			return err
		}
	}
	mbTotal := (w - bodyStart) >> 4
	if mbTotal > 0 {
		data, vStride, cWidth := layout.data, layout.stride, layout.cWidth
		offRound32, aOffRound32 := int32(layout.off+layout.round), int32(aOff+aRound)
		sx0 := left + bodyStart
		ck0 := sx0 >> 1
		ax0 := aLeft + bodyStart
		for mb := 0; mb < mbTotal; {
			if mb > 0 && mb&63 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			chunk := min(64, mbTotal-mb)
			curCk := ck0 + mb*8
			prevU64, prevV64 := jxrLoadChromaSample(data, vStride, cRowBase0, cRowBase1, vW0, vW, singleRow, max(0, curCk-1))
			lastCk := min(cWidth-1, curCk+chunk*8)
			lastNextU64, lastNextV64 := jxrLoadChromaSample(data, vStride, cRowBase0, cRowBase1, vW0, vW, singleRow, lastCk)
			runMBs := chunk
			if !jxrSafeChromaScalar(lastNextU64) || !jxrSafeChromaScalar(lastNextV64) {
				runMBs = chunk - 1
			}
			done := 0
			if runMBs > 0 && jxrSafeChromaScalar(prevU64) && jxrSafeChromaScalar(prevV64) {
				if runMBs < chunk {
					lastNextU64, lastNextV64 = jxrLoadChromaSample(data, vStride, cRowBase0, cRowBase1, vW0, vW, singleRow, min(cWidth-1, curCk+runMBs*8))
				}
				if jxrSafeChromaScalar(lastNextU64) && jxrSafeChromaScalar(lastNextV64) {
					dstOff := (bodyStart + mb*16) * 4
					args := jxrUpsampleRowArgs{
						data:      data,
						aData:     aData,
						dst:       pixRow[dstOff : dstOff+runMBs*64],
						yOff:      lRowBase + ((sx0+mb*16)>>4)*vStride,
						c0Off:     cRowBase0 + (curCk>>3)*vStride,
						c1Off:     cRowBase1 + (curCk>>3)*vStride,
						aOff:      aRowBase + ((ax0+mb*16)>>4)*aStride,
						stride:    vStride,
						aStride:   aStride,
						mbCount:   runMBs,
						vW0:       int32(vW0),
						vW1:       int32(vW),
						wEven0:    int32(8 - wEven),
						wEven1:    int32(wEven),
						wOdd0:     int32(8 - wOdd),
						wOdd1:     int32(wOdd),
						prevU:     int32(prevU64),
						prevV:     int32(prevV64),
						lastNextU: int32(lastNextU64),
						lastNextV: int32(lastNextV64),
						offRound:  offRound32,
						aOffRound: aOffRound32,
						high:      255,
						scale:     layout.scale,
						aScale:    aScale,
						singleRow: singleRow,
					}
					if alignedAlpha {
						done = jxrPackUpsampledRGBA8Row(&args)
					} else {
						done = jxrPackUpsampledRGB8Row(&args)
					}
				}
			}
			mb += done
			if done < chunk {
				xPos := bodyStart + mb*16
				if err := jxrWriteUpsampledDirect8Span(layout, lRowBase, cRowBase0, cRowBase1, vW0, vW, singleRow, wEven, wOdd, left+xPos, 16, alignedAlpha, aData, aRowBase, aStride, aLeft+xPos, aOff, aRound, aHigh, aScale, pixRow[xPos*4:xPos*4+64]); err != nil {
					return err
				}
				mb++
			}
		}
	}
	tailStart := bodyStart + mbTotal*16
	if tailStart < w {
		if err := jxrWriteUpsampledDirect8Span(layout, lRowBase, cRowBase0, cRowBase1, vW0, vW, singleRow, wEven, wOdd, left+tailStart, w-tailStart, alignedAlpha, aData, aRowBase, aStride, aLeft+tailStart, aOff, aRound, aHigh, aScale, pixRow[tailStart*4:w*4]); err != nil {
			return err
		}
	}
	if hasAlpha && !alignedAlpha {
		aOffRound32 := int32(aOff + aRound)
		for i := 0; i < w; {
			ax := aLeft + i
			if ax&3 == 0 && i+4 <= w {
				idx := aRowBase + (ax>>4)*aStride + (ax&12)<<2
				s := aData[idx : idx+4]
				a0, a1, a2, a3 := s[0], s[1], s[2], s[3]
				if ((uint32(a0) + jxrSafePixelInt32Limit) | (uint32(a1) + jxrSafePixelInt32Limit) | (uint32(a2) + jxrSafePixelInt32Limit) | (uint32(a3) + jxrSafePixelInt32Limit)) < jxrSafePixelInt32Limit<<1 {
					d := pixRow[i*4 : i*4+16]
					d[3] = byte(min(255, max(0, (a0+aOffRound32)>>aScale)))
					d[7] = byte(min(255, max(0, (a1+aOffRound32)>>aScale)))
					d[11] = byte(min(255, max(0, (a2+aOffRound32)>>aScale)))
					d[15] = byte(min(255, max(0, (a3+aOffRound32)>>aScale)))
					i += 4
					continue
				}
			}
			y0 := int64(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)]) + aOff
			if (uint64(y0)+jxrInt32Bias)>>32 != 0 {
				return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
			}
			pixRow[i*4+3] = byte(min(aHigh, max(0, (y0+aRound)>>aScale)))
			i++
		}
	}
	return nil
}

// jxrWriteUpsampledDirect64Row 融合执行子采样RGB单行的SIMD色度上采样、YCoCg逆变换与大端NRGBA64打包
// 入参: ctx Context, layout 上采样布局, sy 源亮度行号, left 源亮度列起点, w 行宽, scale8 是否八位重复扩展, hasAlpha 是否含透明度, aData 透明度样本切片, aRowBase 透明度行基址, aStride 透明度宏块步长, aLeft 透明度列起点, aOff, aRound, aHigh, aScale 透明度缩放参数, pixRow 目标行字节切片
// 返回: error 三十二位数值范围或取消错误
func jxrWriteUpsampledDirect64Row(ctx context.Context, layout *jxrUpsampledViewLayout, sy, left, w int, scale8, hasAlpha bool, aData []int32, aRowBase, aStride, aLeft int, aOff, aRound, aHigh int64, aScale uint8, pixRow []byte) error {
	lRowBase, cRowBase0, cRowBase1, vW0, vW, singleRow, wEven, wOdd := jxrUpsampledRowSetup(layout, sy)
	bodyStart := (16 - (left & 15)) & 15
	if bodyStart > w {
		bodyStart = w
	}
	if bodyStart > 0 {
		if err := jxrWriteUpsampledDirect64Span(layout, lRowBase, cRowBase0, cRowBase1, vW0, vW, singleRow, wEven, wOdd, left, bodyStart, scale8, pixRow[:bodyStart*8]); err != nil {
			return err
		}
	}
	mbTotal := (w - bodyStart) >> 4
	if mbTotal > 0 {
		data, vStride, cWidth := layout.data, layout.stride, layout.cWidth
		offRound32, high32 := int32(layout.off+layout.round), int32(layout.high)
		sx0 := left + bodyStart
		ck0 := sx0 >> 1
		for mb := 0; mb < mbTotal; {
			if mb > 0 && mb&63 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			chunk := min(64, mbTotal-mb)
			curCk := ck0 + mb*8
			prevU64, prevV64 := jxrLoadChromaSample(data, vStride, cRowBase0, cRowBase1, vW0, vW, singleRow, max(0, curCk-1))
			lastCk := min(cWidth-1, curCk+chunk*8)
			lastNextU64, lastNextV64 := jxrLoadChromaSample(data, vStride, cRowBase0, cRowBase1, vW0, vW, singleRow, lastCk)
			runMBs := chunk
			if !jxrSafeChromaScalar(lastNextU64) || !jxrSafeChromaScalar(lastNextV64) {
				runMBs = chunk - 1
			}
			done := 0
			if runMBs > 0 && jxrSafeChromaScalar(prevU64) && jxrSafeChromaScalar(prevV64) {
				if runMBs < chunk {
					lastNextU64, lastNextV64 = jxrLoadChromaSample(data, vStride, cRowBase0, cRowBase1, vW0, vW, singleRow, min(cWidth-1, curCk+runMBs*8))
				}
				if jxrSafeChromaScalar(lastNextU64) && jxrSafeChromaScalar(lastNextV64) {
					dstOff := (bodyStart + mb*16) * 8
					args := jxrUpsampleRowArgs{
						data:      data,
						dst:       pixRow[dstOff : dstOff+runMBs*128],
						yOff:      lRowBase + ((sx0+mb*16)>>4)*vStride,
						c0Off:     cRowBase0 + (curCk>>3)*vStride,
						c1Off:     cRowBase1 + (curCk>>3)*vStride,
						stride:    vStride,
						mbCount:   runMBs,
						vW0:       int32(vW0),
						vW1:       int32(vW),
						wEven0:    int32(8 - wEven),
						wEven1:    int32(wEven),
						wOdd0:     int32(8 - wOdd),
						wOdd1:     int32(wOdd),
						prevU:     int32(prevU64),
						prevV:     int32(prevV64),
						lastNextU: int32(lastNextU64),
						lastNextV: int32(lastNextV64),
						offRound:  offRound32,
						high:      high32,
						scale:     layout.scale,
						singleRow: singleRow,
						scale8:    scale8,
					}
					done = jxrPackUpsampledRGBNRGBA64Row(&args)
				}
			}
			mb += done
			if done < chunk {
				xPos := bodyStart + mb*16
				if err := jxrWriteUpsampledDirect64Span(layout, lRowBase, cRowBase0, cRowBase1, vW0, vW, singleRow, wEven, wOdd, left+xPos, 16, scale8, pixRow[xPos*8:xPos*8+128]); err != nil {
					return err
				}
				mb++
			}
		}
	}
	tailStart := bodyStart + mbTotal*16
	if tailStart < w {
		if err := jxrWriteUpsampledDirect64Span(layout, lRowBase, cRowBase0, cRowBase1, vW0, vW, singleRow, wEven, wOdd, left+tailStart, w-tailStart, scale8, pixRow[tailStart*8:w*8]); err != nil {
			return err
		}
	}
	if hasAlpha {
		aOffRound32, aHigh32 := int32(aOff+aRound), int32(aHigh)
		for i := 0; i < w; {
			ax := aLeft + i
			if ax&3 == 0 && i+4 <= w {
				idx := aRowBase + (ax>>4)*aStride + (ax&12)<<2
				s := aData[idx : idx+4]
				a0, a1, a2, a3 := s[0], s[1], s[2], s[3]
				if ((uint32(a0) + jxrSafePixelInt32Limit) | (uint32(a1) + jxrSafePixelInt32Limit) | (uint32(a2) + jxrSafePixelInt32Limit) | (uint32(a3) + jxrSafePixelInt32Limit)) < jxrSafePixelInt32Limit<<1 {
					d := pixRow[i*8 : i*8+32]
					if scale8 {
						b0 := byte(min(aHigh32, max(0, (a0+aOffRound32)>>aScale)))
						b1 := byte(min(aHigh32, max(0, (a1+aOffRound32)>>aScale)))
						b2 := byte(min(aHigh32, max(0, (a2+aOffRound32)>>aScale)))
						b3 := byte(min(aHigh32, max(0, (a3+aOffRound32)>>aScale)))
						d[6], d[7], d[14], d[15], d[22], d[23], d[30], d[31] = b0, b0, b1, b1, b2, b2, b3, b3
					} else {
						for k := range 4 {
							aw := uint16(min(aHigh32, max(0, (s[k]+aOffRound32)>>aScale)))
							di := k * 8
							d[di+6], d[di+7] = byte(aw>>8), byte(aw)
						}
					}
					i += 4
					continue
				}
			}
			y0 := int64(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)]) + aOff
			if (uint64(y0)+jxrInt32Bias)>>32 != 0 {
				return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
			}
			ah, al := jxrDirectExpand16(uint16(min(aHigh, max(0, (y0+aRound)>>aScale))), scale8)
			di := i * 8
			pixRow[di+6], pixRow[di+7] = ah, al
			i++
		}
	}
	return nil
}

// renderJXRDisplay 共用标准解码与原生显示转换的直通整数快路径与通用采样渲染循环
// 入参: ctx 已规范化Context, r 原生图像, info 图像元数据, mapping 已选显示映射, filter 采样策略, transform 可选显式色彩变换
// 返回: *image.NRGBA64 独立十六位非预乘显示图像, error 采样、颜色、数值、变换或取消错误
func renderJXRDisplay(ctx context.Context, r *Raster, info Info, mapping jxrDisplayMapping, filter ResampleFilter, transform ColorTransform) (*image.NRGBA64, error) {
	bounds := info.Bounds
	if transform == nil {
		if precision, interleaved, ok := canDisplayJXRDirect(r, info, mapping); ok {
			output := image.NewNRGBA64(bounds)
			if err := displayJXRDirect(ctx, r, info, precision, interleaved, output); err != nil {
				return nil, err
			}
			return output, nil
		}
		if precision, interleaved, ok := canDisplayJXRPremulDirect(r, info, mapping); ok {
			output := image.NewNRGBA64(bounds)
			if err := displayJXRPremulDirect(ctx, r, info, precision, interleaved, output); err != nil {
				return nil, err
			}
			return output, nil
		}
		if interleaved, ok := canDisplayJXRFloat32Direct(r, info, mapping); ok {
			output := image.NewNRGBA64(bounds)
			if err := displayJXRFloat32Direct(ctx, r, info, mapping.linear, interleaved, output); err != nil {
				return nil, err
			}
			return output, nil
		}
		if mapping.linear && mapping.cicp.transfer == 0 && mapping.icc.channels == 0 && !info.Premultiplied && (info.ColorSpace == ColorGray || info.ColorSpace == ColorRGB) {
			if precision, interleaved, ok := jxrFastFullUnsignedLayout(r, info); ok {
				output := image.NewNRGBA64(bounds)
				if err := displayJXRLinearUnsignedDirect(ctx, r, info, precision, interleaved, output); err != nil {
					return nil, err
				}
				return output, nil
			}
		}
		if mapping.icc.fast8 != nil {
			if interleaved, ok := jxrFastICC8Layout(r, info, &mapping.icc); ok {
				output := image.NewNRGBA64(bounds)
				if err := displayJXRICCFast8(ctx, r, &mapping.icc, interleaved, output); err != nil {
					return nil, err
				}
				return output, nil
			}
		}
		if mapping.icc.canFastCLUTRow() {
			if precision, interleaved, ok := jxrFastICCCLUTLayout(r, info, &mapping.icc); ok {
				output := image.NewNRGBA64(bounds)
				if err := displayJXRICCCLUT(ctx, r, &mapping.icc, precision, interleaved, output); err != nil {
					return nil, err
				}
				return output, nil
			}
		}
		if mapping.icc.canFastMatrix16Row() {
			if interleaved, ok := jxrFastICCMatrix16Layout(r, info, &mapping.icc); ok {
				output := image.NewNRGBA64(bounds)
				if err := displayJXRICCMatrix16(ctx, r, &mapping.icc, interleaved, output); err != nil {
					return nil, err
				}
				return output, nil
			}
		}
		if precision, interleaved, ok := canDisplayJXRCICPDirect(r, info, mapping); ok {
			output := image.NewNRGBA64(bounds)
			if err := displayJXRCICPDirect(ctx, r, info, &mapping.cicp, precision, interleaved, output); err != nil {
				return nil, err
			}
			return output, nil
		}
		if mapping.cicp.transfer != 0 && mapping.cicp.transfer != 16 && mapping.cicp.transfer != 18 && info.ColorSpace == ColorYCC && !info.Premultiplied && jxrIsStandardYCCMatrix(mapping.cicp.matrixCode) {
			if precision, interleaved, ok := jxrFastYCCLayout(r, info); ok {
				output := image.NewNRGBA64(bounds)
				if err := displayJXRYCCDirect(ctx, r, info, &mapping.cicp, precision, interleaved, filter, output); err != nil {
					return nil, err
				}
				return output, nil
			}
		}
	}
	count := info.Channels
	if info.Alpha {
		count++
	}
	var compStorage [9]Component
	var valueStorage [9]float64
	components := compStorage[:]
	values := valueStorage[:]
	if count > len(components) {
		components = make([]Component, count)
		values = make([]float64, count)
	} else {
		components = components[:count]
		values = values[:count]
	}
	for index := range count {
		if index&1023 == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		var err error
		components[index], err = r.component(index)
		if err != nil {
			return nil, err
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	output := image.NewNRGBA64(bounds)
	width, height := bounds.Dx(), bounds.Dy()
	useNearestFast := filter == ResampleNearest && bounds.Min == (image.Point{})
	var xTaps [][]jxrAxisTap
	if !useNearestFast && height > 1 {
		xTaps = buildJXRAxisTaps(components, width, filter)
	}
	renderRange := func(runCtx context.Context, startY, endY int, rowValues []float64, samplers []jxrRowSampler) error {
		for y := startY; y < endY; y++ {
			if err := runCtx.Err(); err != nil {
				return err
			}
			if !useNearestFast {
				for index, component := range components {
					var taps []jxrAxisTap
					if index < len(xTaps) {
						taps = xTaps[index]
					}
					samplers[index].prepareWithTaps(component, y, width, height, filter, taps)
				}
			}
			dst := output.Pix[y*output.Stride : y*output.Stride+width*8]
			for x := range width {
				if x&1023 == 0 {
					if err := runCtx.Err(); err != nil {
						return err
					}
				}
				if useNearestFast {
					if err := jxrDisplayNearestPixel(r, x, y, rowValues); err != nil {
						return err
					}
				} else {
					for index := range count {
						var err error
						rowValues[index], err = samplers[index].sample(x, width)
						if err != nil {
							return err
						}
					}
				}
				alpha := 1.0
				if info.Alpha {
					alpha = rowValues[info.Channels]
				}
				var r16, g16, b16 uint16
				if transform != nil {
					red, green, blue, err := transform(rowValues[:info.Channels:info.Channels], alpha)
					if err != nil {
						return jxrCallbackError{err: err}
					}
					if err := runCtx.Err(); err != nil {
						return err
					}
					r16, g16, b16 = displayWord(red), displayWord(green), displayWord(blue)
				} else {
					var err error
					r16, g16, b16, err = mapping.colorWords(runCtx, info, rowValues, alpha)
					if err != nil {
						return err
					}
				}
				a16 := displayWord(alpha)
				di := x * 8
				dst[di], dst[di+1], dst[di+2], dst[di+3], dst[di+4], dst[di+5], dst[di+6], dst[di+7] = byte(r16>>8), byte(r16), byte(g16>>8), byte(g16), byte(b16>>8), byte(b16), byte(a16>>8), byte(a16)
			}
		}
		return runCtx.Err()
	}
	if transform == nil && height >= 32 && width*height >= 16384 {
		workers, chunkRows, tasks := jxrMacroChunkPlan(height, 16, normalizeJXRWorkers(0))
		if workers > 1 {
			if err := runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
				var vStorage [9]float64
				var sStorage [9]jxrRowSampler
				rowValues := vStorage[:]
				samplers := sStorage[:]
				if count > len(rowValues) {
					rowValues = make([]float64, count)
					samplers = make([]jxrRowSampler, count)
				} else {
					rowValues = rowValues[:count]
					samplers = samplers[:count]
				}
				startY := task * chunkRows
				return renderRange(runCtx, startY, min(startY+chunkRows, height), rowValues, samplers)
			}); err != nil {
				return nil, err
			}
			return output, ctx.Err()
		}
	}
	var samplerStorage [9]jxrRowSampler
	samplers := samplerStorage[:]
	if count > len(samplers) {
		samplers = make([]jxrRowSampler, count)
	} else {
		samplers = samplers[:count]
	}
	if err := renderRange(ctx, 0, height, values, samplers); err != nil {
		return nil, err
	}
	return output, nil
}

// buildJXRAxisTaps 为各非直读分量预计算一次水平重采样索引与权重，相同几何的分量共享同一采样表
// 入参: components 分量视图切片, width 显示宽度, filter 采样策略
// 返回: [][]jxrAxisTap 逐分量水平采样表，直读分量对应项为nil
func buildJXRAxisTaps(components []Component, width int, filter ResampleFilter) [][]jxrAxisTap {
	if width <= 0 || len(components) == 0 {
		return nil
	}
	const tapBytes = 24
	if uint64(width) > uint64(^uint(0)>>1)/tapBytes {
		return nil
	}
	type tapKey struct {
		srcW    int
		offsetX float64
		step    uint8
	}
	var keys [9]tapKey
	var tables [9][]jxrAxisTap
	keyCount := 0
	var out [][]jxrAxisTap
	nearest := filter == ResampleNearest
	for index, comp := range components {
		info := comp.info
		srcW := info.Bounds.Dx()
		if srcW <= 0 {
			continue
		}
		offsetX := jxrEffectiveOffset(info.XOffset, info.XStep, info.XPositionKnown)
		if info.XStep == 1 && srcW == width && offsetX == 0 {
			continue
		}
		key := tapKey{srcW: srcW, offsetX: offsetX, step: info.XStep}
		var shared []jxrAxisTap
		for k := range keyCount {
			if keys[k] == key {
				shared = tables[k]
				break
			}
		}
		if shared == nil {
			shared = make([]jxrAxisTap, width)
			for x := range width {
				x0, x1, fx := resampleJXRAxis(x, width, width, srcW, offsetX, info.XStep)
				if nearest {
					if fx >= 0.5 {
						x0 = x1
					}
					fx = 0
				}
				shared[x] = jxrAxisTap{x0: x0, x1: x1, fx: fx}
			}
			if keyCount < len(keys) {
				keys[keyCount] = key
				tables[keyCount] = shared
				keyCount++
			}
		}
		if out == nil {
			out = make([][]jxrAxisTap, len(components))
		}
		out[index] = shared
	}
	return out
}

// jxrDisplayNearestPixel 按原生相位取得整幅显示网格上的分量，兼容交织和独立色度
// 入参: raster 原生图像, x,y 零起点的显示坐标, values 可复用分量工作区
// 返回: error 采样位置或索引错误
func jxrDisplayNearestPixel(raster *Raster, x, y int, values []float64) error {
	width, height := raster.info.Bounds.Dx(), raster.info.Bounds.Dy()
	at := y*width + x
	if raster.native != nil {
		base := at * len(values)
		for index := range values {
			values[index] = sampleValue(raster.native.sampleBits(base+index), raster.info.Components[index])
		}
		return nil
	}
	for index := range values {
		info := raster.info.Components[index]
		plane := &raster.planes[index]
		if info.XStep == 1 && info.YStep == 1 {
			values[index] = sampleValue(plane.sampleBits(at), info)
			continue
		}
		var err error
		values[index], err = displayJXRSample(Component{source: plane, info: info}, x, y, width, height, ResampleNearest)
		if err != nil {
			return err
		}
	}
	return nil
}

// displayJXRSample 在显示网格取分量数值，不在双线性计算后重新量化原生编码
// 入参: source 原生分量, x,y 显示坐标, width,height 显示尺寸, filter 采样策略
// 返回: float64 原生分量数值, error 样本或非有限插值错误
func displayJXRSample(source Component, x, y, width, height int, filter ResampleFilter) (float64, error) {
	info := source.info
	x0, x1, fx := resampleJXRAxis(x, width, width, info.Bounds.Dx(), jxrEffectiveOffset(info.XOffset, info.XStep, info.XPositionKnown), info.XStep)
	y0, y1, fy := resampleJXRAxis(y, height, height, info.Bounds.Dy(), jxrEffectiveOffset(info.YOffset, info.YStep, info.YPositionKnown), info.YStep)
	if filter == ResampleNearest {
		if fx >= 0.5 {
			x0 = x1
		}
		if fy >= 0.5 {
			y0 = y1
		}
		return source.sampleAt(info.Bounds.Min.X+x0, info.Bounds.Min.Y+y0)
	}
	if fx == 0 && fy == 0 {
		return source.sampleAt(info.Bounds.Min.X+x0, info.Bounds.Min.Y+y0)
	}
	var values [4]float64
	for index, point := range [4]image.Point{{X: x0, Y: y0}, {X: x1, Y: y0}, {X: x0, Y: y1}, {X: x1, Y: y1}} {
		if index&1 != 0 && fx == 0 || index&2 != 0 && fy == 0 {
			continue
		}
		value, err := source.sampleAt(info.Bounds.Min.X+point.X, info.Bounds.Min.Y+point.Y)
		if err != nil {
			return 0, err
		}
		if math.IsNaN(value) || math.IsInf(value, 0) {
			return 0, fmt.Errorf("%w: nonfinite display interpolation", ErrInvalid)
		}
		values[index] = value
	}
	return (values[0]*(1-fx)+values[1]*fx)*(1-fy) + (values[2]*(1-fx)+values[3]*fx)*fy, nil
}

// displayJXRColor 按基本显示策略解释无ICC的分量，不应用调用方变换或猜测其他颜色空间
// 入参: info 原生信息, values 可复用颜色工作值, alpha 原透明度, linear 是否转为sRGB
// 返回: float64 非预乘红、绿、蓝显示值
func displayJXRColor(info Info, values []float64, alpha float64, linear bool) (float64, float64, float64) {
	if info.Premultiplied {
		if !(alpha > 0) || !geometryFinite(alpha) {
			return 0, 0, 0
		}
		jxrUnpremultiplyDisplay(values[:info.Channels], alpha)
	}
	var red, green, blue float64
	switch info.ColorSpace {
	case ColorGray:
		v := values[0]
		if linear {
			v = displayLinear(v)
		}
		return v, v, v
	case ColorRGB:
		red, green, blue = values[0], values[1], values[2]
	case ColorCMYK, ColorCMYKDirect:
		red = (1 - values[0]) * (1 - values[3])
		green = (1 - values[1]) * (1 - values[3])
		blue = (1 - values[2]) * (1 - values[3])
		if info.Components[0].Precision == 8 {
			c, m, y, k := uint8(math.Round(colorClamp(values[0])*255)), uint8(math.Round(colorClamp(values[1])*255)), uint8(math.Round(colorClamp(values[2])*255)), uint8(math.Round(colorClamp(values[3])*255))
			r, g, b, _ := (color.CMYK{C: c, M: m, Y: y, K: k}).RGBA()
			red, green, blue = float64(r)/65535, float64(g)/65535, float64(b)/65535
		}
	}
	if linear {
		red, green, blue = displayLinear(red), displayLinear(green), displayLinear(blue)
	}
	return red, green, blue
}

// jxrUnpremultiplyDisplay 按原透明度恢复非预乘设备分量，非正或非有限透明度清零颜色，有限正数直接相除
// 入参: values 原生颜色工作值, alpha 原透明度
func jxrUnpremultiplyDisplay(values []float64, alpha float64) {
	if !(alpha > 0) || !geometryFinite(alpha) {
		clear(values)
		return
	}
	for index := range values {
		values[index] /= alpha
	}
}

// canDisplayJXRDirect 检查原生图像是否满足无变换、无子采样、非预乘的整数直通显示条件
// 入参: raster 原生图像, info 图像元数据, mapping 已选显示映射
// 返回: uint8 分量位深, bool 是否为交织存储, bool 是否可走整数快路径
func canDisplayJXRDirect(raster *Raster, info Info, mapping jxrDisplayMapping) (uint8, bool, bool) {
	if raster == nil || mapping.linear || mapping.cicp.transfer != 0 || mapping.icc.channels != 0 || info.Premultiplied {
		return 0, false, false
	}
	bounds := info.Bounds
	if bounds.Empty() {
		return 0, false, false
	}
	switch info.ColorSpace {
	case ColorGray:
		if info.Channels != 1 {
			return 0, false, false
		}
	case ColorRGB:
		if info.Channels != 3 {
			return 0, false, false
		}
	case ColorCMYK, ColorCMYKDirect:
		if info.Channels != 4 {
			return 0, false, false
		}
	default:
		return 0, false, false
	}
	stride := info.Channels
	if info.Alpha {
		stride++
	}
	if len(info.Components) != stride {
		return 0, false, false
	}
	precision := info.Components[0].Precision
	if info.ColorSpace == ColorCMYK || info.ColorSpace == ColorCMYKDirect {
		if precision != 8 {
			return 0, false, false
		}
	} else if precision != 8 && precision != 16 {
		return 0, false, false
	}
	for _, component := range info.Components {
		if component.Format != SampleUnsigned || component.Inverted || component.Precision != precision ||
			component.XStep != 1 || component.YStep != 1 ||
			jxrEffectiveOffset(component.XOffset, component.XStep, component.XPositionKnown) != 0 ||
			jxrEffectiveOffset(component.YOffset, component.YStep, component.YPositionKnown) != 0 ||
			component.Bounds != bounds {
			return 0, false, false
		}
	}
	pixels := bounds.Dx() * bounds.Dy()
	if raster.native != nil && len(raster.planes) == 0 {
		n := raster.native
		if n.words != nil || n.channels != info.Channels || n.alpha != info.Alpha || n.bounds != bounds || len(n.values) < pixels*stride {
			return 0, false, false
		}
		return precision, true, true
	}
	if raster.native == nil && len(raster.planes) == stride {
		for index := range stride {
			p := &raster.planes[index]
			if p.words != nil || p.channels != 1 || p.alpha || p.bounds != bounds || len(p.values) < pixels {
				return 0, false, false
			}
		}
		return precision, false, true
	}
	return 0, false, false
}

// displayJXRDirect 用纯整数算术直接填充非预乘十六位标准图像缓冲区，与通用浮点路径逐位一致
// 入参: ctx Context, raster 原生图像, info 图像元数据, precision 分量位深, interleaved 是否交织存储, output 目标标准图像
// 返回: error 取消错误
func displayJXRDirect(ctx context.Context, raster *Raster, info Info, precision uint8, interleaved bool, output *image.NRGBA64) error {
	width, height := output.Rect.Dx(), output.Rect.Dy()
	if height >= 64 && width*height >= 262144 {
		minRows := max(16, 32768/max(width, 1))
		workers, chunkRows, tasks := jxrMacroChunkPlan(height, minRows, normalizeJXRWorkers(0))
		if workers > 1 {
			return runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
				startY := task * chunkRows
				endY := min(startY+chunkRows, height)
				for y := startY; y < endY; y++ {
					if err := runCtx.Err(); err != nil {
						return err
					}
					displayJXRDirectRow64(raster, info, precision, interleaved, y, width, output.Pix[y*output.Stride:y*output.Stride+width*8])
				}
				return runCtx.Err()
			})
		}
	}
	for y := range height {
		if y&63 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		displayJXRDirectRow64(raster, info, precision, interleaved, y, width, output.Pix[y*output.Stride:y*output.Stride+width*8])
	}
	return ctx.Err()
}

// canDisplayJXRFloat32Direct 检查原生图像是否满足无ICC/CICP、无子采样、非预乘的32位浮点直通显示条件
// 入参: raster 原生图像, info 图像元数据, mapping 已选显示映射
// 返回: bool 是否为交织存储, bool 是否可走浮点直通快路径
func canDisplayJXRFloat32Direct(raster *Raster, info Info, mapping jxrDisplayMapping) (bool, bool) {
	if raster == nil || mapping.cicp.transfer != 0 || mapping.icc.channels != 0 || info.Premultiplied {
		return false, false
	}
	bounds := info.Bounds
	if bounds.Empty() {
		return false, false
	}
	switch info.ColorSpace {
	case ColorGray:
		if info.Channels != 1 {
			return false, false
		}
	case ColorRGB:
		if info.Channels != 3 {
			return false, false
		}
	default:
		return false, false
	}
	stride := info.Channels
	if info.Alpha {
		stride++
	}
	if len(info.Components) != stride {
		return false, false
	}
	for _, component := range info.Components {
		if component.Format != SampleFloat || component.Precision != 32 || component.Inverted ||
			component.XStep != 1 || component.YStep != 1 ||
			jxrEffectiveOffset(component.XOffset, component.XStep, component.XPositionKnown) != 0 ||
			jxrEffectiveOffset(component.YOffset, component.YStep, component.YPositionKnown) != 0 ||
			component.Bounds != bounds {
			return false, false
		}
	}
	pixels := bounds.Dx() * bounds.Dy()
	if raster.native != nil && len(raster.planes) == 0 {
		n := raster.native
		if n.words == nil || n.channels != info.Channels || n.alpha != info.Alpha || n.bounds != bounds || len(n.words) < pixels*stride {
			return false, false
		}
		return true, true
	}
	if raster.native == nil && len(raster.planes) == stride {
		for index := range stride {
			p := &raster.planes[index]
			if p.words == nil || p.channels != 1 || p.alpha || p.bounds != bounds || len(p.words) < pixels {
				return false, false
			}
		}
		return false, true
	}
	return false, false
}

// displayLinearWord 利用安全查表与边界回退将线性浮点值转换为十六位sRGB显示值，与displayWord(displayLinear(v))逐位一致
// 入参: v 线性光分量值
// 返回: uint16 十六位sRGB显示值
func displayLinearWord(v float64) uint16 {
	if !(v > 0) {
		return 0
	}
	if v >= 1 {
		return 65535
	}
	if v <= 0.0031308 {
		return uint16((v*12.92)*65535 + 0.5)
	}
	scaled := math.Sqrt(v) * 4096.0
	idx := int(scaled)
	if idx >= 4096 {
		return 65535
	}
	est := srgbLinearWordLUT[idx] + (scaled-float64(idx))*(srgbLinearWordLUT[idx+1]-srgbLinearWordLUT[idx])
	rem := est - float64(int(est))
	if rem < 0.495 || rem > 0.505 {
		return uint16(est + 0.5)
	}
	return uint16(displayLinear(v)*65535 + 0.5)
}

// displayLinearByte 利用IEEE-754位索引与精确单调阈值校准将线性浮点值零误差转换为八位sRGB显示字节
// 入参: v 线性光分量值
// 返回: byte 八位sRGB显示字节
func displayLinearByte(v float64) byte {
	return srgbEncodeLinear8(v)
}

// displayFloat32Word 将32位浮点编码位模式按可选线性转sRGB直接转换为十六位显示值，与通用路径逐位一致
// 入参: bits IEEE-754单精度浮点位模式, linear 是否执行线性到sRGB转换
// 返回: uint16 十六位显示值
func displayFloat32Word(bits uint32, linear bool) uint16 {
	v := float64(math.Float32frombits(bits))
	if linear {
		return displayLinearWord(v)
	}
	if !(v > 0) {
		return 0
	}
	if v >= 1 {
		return 65535
	}
	return uint16(v*65535 + 0.5)
}

// displayJXRFloat32DirectRow 将32位浮点原生图像单行直接写入大端十六位RGBA字节切片
// 入参: raster 源原生图像, info 图像元数据, linear 是否线性转sRGB, interleaved 是否交织存储, y 零起点行号, width 行宽, dst 目标字节切片
func displayJXRFloat32DirectRow(raster *Raster, info Info, linear, interleaved bool, y, width int, dst []byte) {
	if width <= 0 {
		return
	}
	dst = dst[:width*8]
	rowBase := y * width
	if info.ColorSpace == ColorGray {
		var g0, a0 []uint32
		step := 1
		if interleaved {
			if info.Alpha {
				step = 2
			}
			src := raster.native.words[rowBase*step : (rowBase+width)*step]
			g0 = src
			if info.Alpha {
				a0 = src[1:]
			}
		} else {
			g0 = raster.planes[0].words[rowBase : rowBase+width]
			if info.Alpha {
				a0 = raster.planes[1].words[rowBase : rowBase+width]
			}
		}
		if a0 == nil {
			for x := range width {
				di := x * 8
				gw := displayFloat32Word(g0[x], linear)
				gh, gl := byte(gw>>8), byte(gw)
				dst[di], dst[di+1], dst[di+2], dst[di+3], dst[di+4], dst[di+5], dst[di+6], dst[di+7] = gh, gl, gh, gl, gh, gl, 0xff, 0xff
			}
			return
		}
		for x := range width {
			si, di := x*step, x*8
			gw := displayFloat32Word(g0[si], linear)
			aw := displayFloat32Word(a0[si], false)
			gh, gl := byte(gw>>8), byte(gw)
			dst[di], dst[di+1], dst[di+2], dst[di+3], dst[di+4], dst[di+5], dst[di+6], dst[di+7] = gh, gl, gh, gl, gh, gl, byte(aw>>8), byte(aw)
		}
		return
	}
	var r0, g0, b0, a0 []uint32
	step := 1
	if interleaved {
		step = 3
		if info.Alpha {
			step = 4
		}
		src := raster.native.words[rowBase*step : (rowBase+width)*step]
		r0, g0, b0 = src, src[1:], src[2:]
		if info.Alpha {
			a0 = src[3:]
		}
	} else {
		r0 = raster.planes[0].words[rowBase : rowBase+width]
		g0 = raster.planes[1].words[rowBase : rowBase+width]
		b0 = raster.planes[2].words[rowBase : rowBase+width]
		if info.Alpha {
			a0 = raster.planes[3].words[rowBase : rowBase+width]
		}
	}
	if a0 == nil {
		for x := range width {
			si, di := x*step, x*8
			rw := displayFloat32Word(r0[si], linear)
			gw := displayFloat32Word(g0[si], linear)
			bw := displayFloat32Word(b0[si], linear)
			dst[di], dst[di+1], dst[di+2], dst[di+3], dst[di+4], dst[di+5], dst[di+6], dst[di+7] = byte(rw>>8), byte(rw), byte(gw>>8), byte(gw), byte(bw>>8), byte(bw), 0xff, 0xff
		}
		return
	}
	for x := range width {
		si, di := x*step, x*8
		rw := displayFloat32Word(r0[si], linear)
		gw := displayFloat32Word(g0[si], linear)
		bw := displayFloat32Word(b0[si], linear)
		aw := displayFloat32Word(a0[si], false)
		dst[di], dst[di+1], dst[di+2], dst[di+3], dst[di+4], dst[di+5], dst[di+6], dst[di+7] = byte(rw>>8), byte(rw), byte(gw>>8), byte(gw), byte(bw>>8), byte(bw), byte(aw>>8), byte(aw)
	}
}

// displayJXRFloat32Direct 将32位浮点原生图像直接写入非预乘十六位标准图像缓冲区，与通用路径逐位一致
// 入参: ctx Context, raster 原生图像, info 图像元数据, linear 是否线性转sRGB, interleaved 是否交织存储, output 目标标准图像
// 返回: error 取消错误
func displayJXRFloat32Direct(ctx context.Context, raster *Raster, info Info, linear, interleaved bool, output *image.NRGBA64) error {
	width, height := output.Rect.Dx(), output.Rect.Dy()
	if width == 0 || height == 0 {
		return ctx.Err()
	}
	if height >= 32 && width*height >= 16384 {
		workers, chunkRows, tasks := jxrMacroChunkPlan(height, 16, normalizeJXRWorkers(0))
		if workers > 1 {
			return runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
				startY := task * chunkRows
				endY := min(startY+chunkRows, height)
				for y := startY; y < endY; y++ {
					if err := runCtx.Err(); err != nil {
						return err
					}
					displayJXRFloat32DirectRow(raster, info, linear, interleaved, y, width, output.Pix[y*output.Stride:y*output.Stride+width*8])
				}
				return runCtx.Err()
			})
		}
	}
	for y := range height {
		if err := ctx.Err(); err != nil {
			return err
		}
		displayJXRFloat32DirectRow(raster, info, linear, interleaved, y, width, output.Pix[y*output.Stride:y*output.Stride+width*8])
	}
	return ctx.Err()
}

// NewColorConverter 预解析并构造可跨多个DecodeStrips回调复用的只读无锁行级色彩转换器
// 独立持有颜色元数据及ICC配置副本，不重复解析ICC查表或浮点管线；构造后支持多Goroutine安全并发调用
// 入参: ctx Context，nil采用Background, info 原生图像元数据, opts 显示选项，nil采用默认最近邻与基本显示策略
// 返回: *ColorConverter 可复用行级色彩转换器, error 参数、颜色、资源或取消错误
func NewColorConverter(ctx context.Context, info Info, opts *DisplayOptions) (*ColorConverter, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	conv, err := newColorConverter(ctx, info, opts)
	if err != nil {
		return nil, wrapJXRError("NewColorConverter", err)
	}
	return conv, nil
}

// newColorConverter 执行ColorConverter的参数校验与色彩管线预解析，由公开入口归一化错误
// 入参: ctx 已规范化Context, info 原生图像元数据, opts 显示选项
// 返回: *ColorConverter 行级色彩转换器, error 参数、颜色或取消错误
func newColorConverter(ctx context.Context, info Info, opts *DisplayOptions) (*ColorConverter, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if info.Channels < 1 {
		return nil, fmt.Errorf("%w: color converter channels", ErrInvalid)
	}
	count := info.Channels
	if info.Alpha {
		count++
	}
	if count != len(info.Components) {
		return nil, fmt.Errorf("%w: color converter components", ErrInvalid)
	}
	for _, comp := range info.Components {
		if comp.XStep == 0 || comp.YStep == 0 || comp.Precision == 0 {
			return nil, fmt.Errorf("%w: color converter component layout", ErrInvalid)
		}
	}
	filter, intent, peakNits := ResampleNearest, IntentRelative, 0.0
	var transform ColorTransform
	if opts != nil {
		filter, transform, intent, peakNits = opts.Filter, opts.Transform, opts.Intent, opts.HDRPeakNits
	}
	if filter > ResampleBilinear {
		return nil, fmt.Errorf("%w: color converter filter", ErrInvalid)
	}
	if intent > IntentAbsolute {
		return nil, fmt.Errorf("%w: color converter rendering intent", ErrInvalid)
	}
	if !geometryFinite(peakNits) || peakNits < 0 {
		return nil, fmt.Errorf("%w: color converter HDR peak luminance", ErrInvalid)
	}
	managed := transform == nil && opts != nil && opts.ApplyICC
	convInfo := Info{
		Bounds:        info.Bounds,
		Channels:      info.Channels,
		ColorSpace:    info.ColorSpace,
		ColorHint:     info.ColorHint,
		ColorEncoding: cloneColorEncoding(info.ColorEncoding),
		Alpha:         info.Alpha,
		Premultiplied: info.Premultiplied,
		Linear:        info.Linear,
		Components:    cloneComponentInfo(info.Components),
	}
	if len(info.ICCProfile) != 0 {
		if managed {
			convInfo.ICCProfile = cloneBytes(info.ICCProfile)
		} else if transform == nil {
			convInfo.ICCProfile = []byte{0}
		}
	}
	var mapping jxrDisplayMapping
	if transform == nil {
		var err error
		if managed {
			mapping, err = jxrManagedRasterDisplay(ctx, convInfo, peakNits, intent)
		} else {
			mapping, err = jxrBasicRasterDisplay(convInfo, peakNits)
		}
		if err != nil {
			return nil, err
		}
	}
	return &ColorConverter{info: convInfo, mapping: mapping, filter: filter, transform: transform}, ctx.Err()
}

// prepareStripRowBounds 校验当前条带行坐标及目标切片长度并返回局部零起点行号与条带尺寸
// 入参: curr 当前条带, y 目标行坐标, dstLen 目标缓冲元素长度, elemPerPixel 每像素目标元素数
// 返回: int 零起点局部行号, int 条带宽度, int 条带高度, error 坐标或目标长度错误
func prepareStripRowBounds(curr *Raster, y, dstLen, elemPerPixel int) (int, int, int, error) {
	bounds := curr.Bounds()
	width, height := bounds.Dx(), bounds.Dy()
	row := y - bounds.Min.Y
	if row < 0 || row >= height || int64(dstLen) < int64(width)*int64(elemPerPixel) {
		return 0, 0, 0, fmt.Errorf("%w: color converter row or destination", ErrInvalid)
	}
	return row, width, height, nil
}

// displayJXRStripSampleNeighbors 在当前带及上下或左右邻带内按分量相位采样，双线性模式下无缝跨带读取相邻色度行或列
// 入参: firstComp,currComp,secondComp 三带同一分量视图, hasFirst,hasSecond 是否存在前后邻带, horizontal 是否左右拼接, x,row 零起点显示坐标, width,height 当前带尺寸, filter 采样滤波
// 返回: float64 采样数值, error 样本或非有限插值错误
func displayJXRStripSampleNeighbors(firstComp, currComp, secondComp Component, hasFirst, hasSecond, horizontal bool, x, row, width, height int, filter ResampleFilter) (float64, error) {
	info := currComp.info
	if info.XStep == 1 && info.YStep == 1 && info.Bounds.Dx() == width && info.Bounds.Dy() == height {
		return currComp.sampleAt(info.Bounds.Min.X+x, info.Bounds.Min.Y+row)
	}
	offsetX := jxrEffectiveOffset(info.XOffset, info.XStep, info.XPositionKnown)
	offsetY := jxrEffectiveOffset(info.YOffset, info.YStep, info.YPositionKnown)
	currW, currH := info.Bounds.Dx(), info.Bounds.Dy()
	var x0, x1, y0, y1 int
	var fx, fy float64
	if horizontal {
		minX, maxX := 0, currW-1
		if hasFirst {
			minX = -1
		}
		if hasSecond {
			maxX = currW
		}
		posX := (float64(x) - offsetX) / float64(info.XStep)
		if posX < float64(minX) {
			posX = float64(minX)
		} else if posX > float64(maxX) {
			posX = float64(maxX)
		}
		x0 = int(math.Floor(posX))
		x1 = min(x0+1, maxX)
		fx = posX - float64(x0)
		y0, y1, fy = resampleJXRAxis(row, height, height, currH, offsetY, info.YStep)
	} else {
		x0, x1, fx = resampleJXRAxis(x, width, width, currW, offsetX, info.XStep)
		minY, maxY := 0, currH-1
		if hasFirst {
			minY = -1
		}
		if hasSecond {
			maxY = currH
		}
		posY := (float64(row) - offsetY) / float64(info.YStep)
		if posY < float64(minY) {
			posY = float64(minY)
		} else if posY > float64(maxY) {
			posY = float64(maxY)
		}
		y0 = int(math.Floor(posY))
		y1 = min(y0+1, maxY)
		fy = posY - float64(y0)
	}
	if filter == ResampleNearest {
		if fx >= 0.5 {
			x0 = x1
		}
		if fy >= 0.5 {
			y0 = y1
		}
		return jxrStripComponentSampleNeighbors(firstComp, currComp, secondComp, horizontal, currW, currH, x0, y0)
	}
	if fx == 0 && fy == 0 {
		return jxrStripComponentSampleNeighbors(firstComp, currComp, secondComp, horizontal, currW, currH, x0, y0)
	}
	var values [4]float64
	for index, point := range [4]image.Point{{X: x0, Y: y0}, {X: x1, Y: y0}, {X: x0, Y: y1}, {X: x1, Y: y1}} {
		if index&1 != 0 && fx == 0 || index&2 != 0 && fy == 0 {
			continue
		}
		value, err := jxrStripComponentSampleNeighbors(firstComp, currComp, secondComp, horizontal, currW, currH, point.X, point.Y)
		if err != nil {
			return 0, err
		}
		if math.IsNaN(value) || math.IsInf(value, 0) {
			return 0, fmt.Errorf("%w: nonfinite display interpolation", ErrInvalid)
		}
		values[index] = value
	}
	return (values[0]*(1-fx)+values[1]*fx)*(1-fy) + (values[2]*(1-fx)+values[3]*fx)*fy, nil
}

// jxrStripComponentSampleNeighbors 按跨带局部坐标从当前带或上下/左右邻带边界读取单个分量样本
// 入参: firstComp,currComp,secondComp 三带分量视图, horizontal 是否左右拼接, currW,currH 当前带分量尺寸, cx,cy 分量局部坐标
// 返回: float64 分量数值, error 坐标或视图错误
func jxrStripComponentSampleNeighbors(firstComp, currComp, secondComp Component, horizontal bool, currW, currH, cx, cy int) (float64, error) {
	if horizontal {
		if cx < 0 {
			return firstComp.sampleAt(firstComp.info.Bounds.Max.X-1, firstComp.info.Bounds.Min.Y+cy)
		}
		if cx >= currW {
			return secondComp.sampleAt(secondComp.info.Bounds.Min.X, secondComp.info.Bounds.Min.Y+cy)
		}
		return currComp.sampleAt(currComp.info.Bounds.Min.X+cx, currComp.info.Bounds.Min.Y+cy)
	}
	if cy < 0 {
		return firstComp.sampleAt(firstComp.info.Bounds.Min.X+cx, firstComp.info.Bounds.Max.Y-1)
	}
	if cy >= currH {
		return secondComp.sampleAt(secondComp.info.Bounds.Min.X+cx, secondComp.info.Bounds.Min.Y)
	}
	return currComp.sampleAt(currComp.info.Bounds.Min.X+cx, currComp.info.Bounds.Min.Y+cy)
}

// displayByte 将显示分量转换为八位无符号字节，非数值采用零并在单位区间裁剪
// 入参: value 显示分量
// 返回: byte 八位无符号值
func displayByte(value float64) byte {
	return byte(math.Floor(colorClamp(value)*255 + 0.5))
}

// jxrWriteDirectCMYK8Row 在整数域将单行八位无符号CMYK统一展开为八位NRGBA或大端十六位NRGBA64字节
// 入参: c0,m0,y0,k0,a0 源分量切片（无透明度时a0为空）, step 样本步长, width 行宽, out64 是否输出十六位大端字节, dst 目标字节切片
func jxrWriteDirectCMYK8Row(c0, m0, y0, k0, a0 []uint16, step, width int, out64 bool, dst []byte) {
	if width <= 0 {
		return
	}
	last := (width - 1) * step
	_ = c0[last]
	_ = m0[last]
	_ = y0[last]
	_ = k0[last]
	if a0 != nil {
		_ = a0[last]
	}
	if out64 {
		dst = dst[:width*8]
		_ = dst[width*8-1]
		if a0 == nil {
			for x, si := 0, 0; x < width; x, si = x+1, si+step {
				c, m, yv, k := uint32(byte(c0[si])), uint32(byte(m0[si])), uint32(byte(y0[si])), uint32(byte(k0[si]))
				w := (255 - k) * 257
				r, g, b := uint64((255-c)*w/255), uint64((255-m)*w/255), uint64((255-yv)*w/255)
				binary.BigEndian.PutUint64(dst[x*8:], r<<48|g<<32|b<<16|0xffff)
			}
			return
		}
		for x, si := 0, 0; x < width; x, si = x+1, si+step {
			c, m, yv, k := uint32(byte(c0[si])), uint32(byte(m0[si])), uint32(byte(y0[si])), uint32(byte(k0[si]))
			w := (255 - k) * 257
			r, g, b := uint64((255-c)*w/255), uint64((255-m)*w/255), uint64((255-yv)*w/255)
			av := uint64(byte(a0[si])) * 0x0101
			binary.BigEndian.PutUint64(dst[x*8:], r<<48|g<<32|b<<16|av)
		}
		return
	}
	dst = dst[:width*4]
	_ = dst[width*4-1]
	if a0 == nil {
		for x, si := 0, 0; x < width; x, si = x+1, si+step {
			c, m, yv, k := uint32(byte(c0[si])), uint32(byte(m0[si])), uint32(byte(y0[si])), uint32(byte(k0[si]))
			w := (255 - k) * 257
			r, g, b := (255-c)*w/255, (255-m)*w/255, (255-yv)*w/255
			di := x * 4
			dst[di], dst[di+1], dst[di+2], dst[di+3] = jxrScale16To8(uint16(r)), jxrScale16To8(uint16(g)), jxrScale16To8(uint16(b)), 0xff
		}
		return
	}
	for x, si := 0, 0; x < width; x, si = x+1, si+step {
		c, m, yv, k := uint32(byte(c0[si])), uint32(byte(m0[si])), uint32(byte(y0[si])), uint32(byte(k0[si]))
		w := (255 - k) * 257
		r, g, b := (255-c)*w/255, (255-m)*w/255, (255-yv)*w/255
		di := x * 4
		dst[di], dst[di+1], dst[di+2], dst[di+3] = jxrScale16To8(uint16(r)), jxrScale16To8(uint16(g)), jxrScale16To8(uint16(b)), byte(a0[si])
	}
}

// jxrConfigDisplayTarget 判断标准解码可无损直出的目标图像格式及每像素字节数
// 入参: info 方向变换后的图像元数据
// 返回: uint8 目标图像格式常量, uint64 每像素字节数
func jxrConfigDisplayTarget(info Info) (uint8, uint64) {
	if len(info.ICCProfile) != 0 || info.ColorEncoding != nil || info.Linear || info.Premultiplied || info.ColorHint == ColorHintUnspecified {
		return jxrDisplayTargetNRGBA64, 8
	}
	bounds := info.Bounds
	if bounds.Empty() || bounds.Min != (image.Point{}) {
		return jxrDisplayTargetNRGBA64, 8
	}
	var target uint8
	var bpp uint64
	switch info.ColorSpace {
	case ColorGray:
		if info.Channels != 1 {
			return jxrDisplayTargetNRGBA64, 8
		}
		if info.Alpha {
			target, bpp = jxrDisplayTargetNRGBA8, 4
		} else {
			target, bpp = jxrDisplayTargetGray8, 1
		}
	case ColorRGB:
		if info.Channels != 3 {
			return jxrDisplayTargetNRGBA64, 8
		}
		if info.Alpha {
			target, bpp = jxrDisplayTargetNRGBA8, 4
		} else {
			target, bpp = jxrDisplayTargetRGBA8, 4
		}
	default:
		return jxrDisplayTargetNRGBA64, 8
	}
	stride := info.Channels
	if info.Alpha {
		stride++
	}
	if len(info.Components) != stride {
		return jxrDisplayTargetNRGBA64, 8
	}
	for _, comp := range info.Components {
		if comp.Format != SampleUnsigned || comp.Inverted || comp.Precision != 8 ||
			comp.XStep != 1 || comp.YStep != 1 ||
			jxrEffectiveOffset(comp.XOffset, comp.XStep, comp.XPositionKnown) != 0 ||
			jxrEffectiveOffset(comp.YOffset, comp.YStep, comp.YPositionKnown) != 0 ||
			comp.Bounds != bounds {
			return jxrDisplayTargetNRGBA64, 8
		}
	}
	return target, bpp
}

// jxrConfigColorModel 返回与DecodeContext输出类型严格对应的标准颜色模型
// 入参: info 方向变换后的图像元数据
// 返回: color.Model 标准颜色模型
func jxrConfigColorModel(info Info) color.Model {
	target, _ := jxrConfigDisplayTarget(info)
	switch target {
	case jxrDisplayTargetGray8:
		return color.GrayModel
	case jxrDisplayTargetRGBA8:
		return color.RGBAModel
	case jxrDisplayTargetNRGBA8:
		return color.NRGBAModel
	default:
		return color.NRGBA64Model
	}
}

// renderJXRDisplay8 将已重建的八位无符号原生图像直接打包为紧凑八位标准图像，支持多核行带并行
// 入参: ctx 已规范化Context, r 原生图像, info 图像元数据, target 目标八位格式常量
// 返回: image.Image 紧凑八位标准图像, error 参数或取消错误
func renderJXRDisplay8(ctx context.Context, r *Raster, info Info, target uint8) (image.Image, error) {
	bounds := info.Bounds
	width, height := bounds.Dx(), bounds.Dy()
	stride := info.Channels
	if info.Alpha {
		stride++
	}
	pixels := width * height
	interleaved := false
	if r != nil && r.native != nil && len(r.planes) == 0 && r.native.words == nil && r.native.channels == info.Channels && r.native.alpha == info.Alpha && r.native.bounds == bounds && len(r.native.values) >= pixels*stride {
		interleaved = true
	} else if r != nil && r.native == nil && len(r.planes) == stride {
		for index := range stride {
			p := &r.planes[index]
			if p.words != nil || p.channels != 1 || p.alpha || p.bounds != bounds || len(p.values) < pixels {
				return renderJXRDisplay(ctx, r, info, jxrDisplayMapping{}, ResampleNearest, nil)
			}
		}
	} else {
		return renderJXRDisplay(ctx, r, info, jxrDisplayMapping{}, ResampleNearest, nil)
	}
	var img image.Image
	var pix []byte
	var rowStride int
	switch target {
	case jxrDisplayTargetGray8:
		out := image.NewGray(bounds)
		img, pix, rowStride = out, out.Pix, out.Stride
	case jxrDisplayTargetRGBA8:
		out := image.NewRGBA(bounds)
		img, pix, rowStride = out, out.Pix, out.Stride
	default:
		out := image.NewNRGBA(bounds)
		img, pix, rowStride = out, out.Pix, out.Stride
	}
	rowBytes := width * 4
	if target == jxrDisplayTargetGray8 {
		rowBytes = width
	}
	if height >= 64 && width*height >= 262144 {
		minRows := max(16, 32768/max(width, 1))
		workers, chunkRows, tasks := jxrMacroChunkPlan(height, minRows, normalizeJXRWorkers(0))
		if workers > 1 {
			if err := runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
				startY := task * chunkRows
				endY := min(startY+chunkRows, height)
				for y := startY; y < endY; y++ {
					if err := runCtx.Err(); err != nil {
						return err
					}
					displayJXRDirectRow8(r, info, target, interleaved, y, width, pix[y*rowStride:y*rowStride+rowBytes])
				}
				return runCtx.Err()
			}); err != nil {
				return nil, err
			}
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			return img, nil
		}
	}
	for y := range height {
		if y&63 == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		displayJXRDirectRow8(r, info, target, interleaved, y, width, pix[y*rowStride:y*rowStride+rowBytes])
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return img, nil
}

// displayJXRDirectRow8 将八位无符号原生图像单行直接写入紧凑八位灰度或RGBA字节缓冲
// 入参: raster 源原生图像, info 图像元数据, target 目标八位格式常量, interleaved 是否交织存储, row 零起点行号, width 行宽, dst 目标字节切片
func displayJXRDirectRow8(raster *Raster, info Info, target uint8, interleaved bool, row, width int, dst []byte) {
	if width <= 0 {
		return
	}
	rowBase := row * width
	if target == jxrDisplayTargetGray8 {
		dst = dst[:width]
		_ = dst[width-1]
		var src []uint16
		if interleaved {
			src = raster.native.values[rowBase : rowBase+width]
		} else {
			src = raster.planes[0].values[rowBase : rowBase+width]
		}
		jxrPackUint16ToByteRow(src, dst)
		return
	}
	dst = dst[:width*4]
	_ = dst[width*4-1]
	if info.ColorSpace == ColorGray {
		if interleaved {
			src := raster.native.values[rowBase*2 : (rowBase+width)*2]
			for x := range width {
				g, a := byte(src[x*2]), byte(src[x*2+1])
				di := x * 4
				dst[di], dst[di+1], dst[di+2], dst[di+3] = g, g, g, a
			}
			return
		}
		g0 := raster.planes[0].values[rowBase : rowBase+width]
		a0 := raster.planes[1].values[rowBase : rowBase+width]
		jxrPackPlanar8ToRGBA8Row(g0, g0, g0, a0, dst)
		return
	}
	if interleaved {
		if !info.Alpha {
			src := raster.native.values[rowBase*3 : (rowBase+width)*3]
			for x := range width {
				si, di := x*3, x*4
				dst[di], dst[di+1], dst[di+2], dst[di+3] = byte(src[si]), byte(src[si+1]), byte(src[si+2]), 0xff
			}
			return
		}
		src := raster.native.values[rowBase*4 : (rowBase+width)*4]
		jxrPackUint16ToByteRow(src, dst)
		return
	}
	r0 := raster.planes[0].values[rowBase : rowBase+width]
	g0 := raster.planes[1].values[rowBase : rowBase+width]
	b0 := raster.planes[2].values[rowBase : rowBase+width]
	if !info.Alpha {
		jxrPackPlanar8ToRGBA8Row(r0, g0, b0, nil, dst)
		return
	}
	a0 := raster.planes[3].values[rowBase : rowBase+width]
	jxrPackPlanar8ToRGBA8Row(r0, g0, b0, a0, dst)
}

// jxrDirectExpand16 将八位或十六位无符号样本转为大端十六位高低字节对
// 入参: v 原始无符号样本, scale8 是否为八位输入
// 返回: byte 高字节, byte 低字节
func jxrDirectExpand16(v uint16, scale8 bool) (byte, byte) {
	if scale8 {
		b := byte(v)
		return b, b
	}
	return byte(v >> 8), byte(v)
}

// displayJXRDirectCMYK8Row8 在整数域将单行八位无符号CMYK转换为紧凑八位NRGBA字节，与通用浮点路径逐位一致
// 入参: raster 源图像, alpha 是否含透明度, interleaved 是否交织存储, row 零起点行号, width 行宽, dst 目标字节切片
func displayJXRDirectCMYK8Row8(raster *Raster, alpha, interleaved bool, row, width int, dst []byte) {
	rowBase := row * width
	if interleaved {
		stride := 4
		if alpha {
			stride = 5
		}
		src := raster.native.values[rowBase*stride : (rowBase+width)*stride]
		var a0 []uint16
		if alpha {
			a0 = src[4:]
		}
		jxrWriteDirectCMYK8Row(src, src[1:], src[2:], src[3:], a0, stride, width, false, dst)
		return
	}
	var a0 []uint16
	if alpha {
		a0 = raster.planes[4].values[rowBase : rowBase+width]
	}
	jxrWriteDirectCMYK8Row(raster.planes[0].values[rowBase:rowBase+width], raster.planes[1].values[rowBase:rowBase+width], raster.planes[2].values[rowBase:rowBase+width], raster.planes[3].values[rowBase:rowBase+width], a0, 1, width, false, dst)
}

// displayJXRDirectRow64 用纯整数算术直接填充单行大端十六位非预乘RGBA字节缓冲
// 入参: raster 源图像, info 图像元数据, precision 分量位深, interleaved 是否交织存储, row 零起点行号, width 行宽, dst 目标字节切片
func displayJXRDirectRow64(raster *Raster, info Info, precision uint8, interleaved bool, row, width int, dst []byte) {
	if width <= 0 {
		return
	}
	dst = dst[:width*8]
	_ = dst[width*8-1]
	rowBase := row * width
	scale8 := precision == 8
	switch info.ColorSpace {
	case ColorGray:
		var g0, a0 []uint16
		step := 1
		if interleaved {
			if info.Alpha {
				step = 2
			}
			src := raster.native.values[rowBase*step : (rowBase+width)*step]
			g0 = src
			if info.Alpha {
				a0 = src[1:]
			}
		} else {
			g0 = raster.planes[0].values[rowBase : rowBase+width]
			if info.Alpha {
				a0 = raster.planes[1].values[rowBase : rowBase+width]
			}
		}
		last := (width - 1) * step
		_ = g0[last]
		if a0 != nil {
			_ = a0[last]
		}
		if scale8 {
			if step == 1 {
				if a0 == nil {
					for x := range width {
						v := uint64(byte(g0[x])) * 0x0101
						binary.BigEndian.PutUint64(dst[x*8:], v<<48|v<<32|v<<16|0xffff)
					}
					return
				}
				for x := range width {
					v, av := uint64(byte(g0[x]))*0x0101, uint64(byte(a0[x]))*0x0101
					binary.BigEndian.PutUint64(dst[x*8:], v<<48|v<<32|v<<16|av)
				}
				return
			}
			for x, si := 0, 0; x < width; x, si = x+1, si+step {
				v, av := uint64(byte(g0[si]))*0x0101, uint64(byte(a0[si]))*0x0101
				binary.BigEndian.PutUint64(dst[x*8:], v<<48|v<<32|v<<16|av)
			}
			return
		}
		if step == 1 {
			if a0 == nil {
				for x := range width {
					v := uint64(g0[x])
					binary.BigEndian.PutUint64(dst[x*8:], v<<48|v<<32|v<<16|0xffff)
				}
				return
			}
			for x := range width {
				v, av := uint64(g0[x]), uint64(a0[x])
				binary.BigEndian.PutUint64(dst[x*8:], v<<48|v<<32|v<<16|av)
			}
			return
		}
		for x, si := 0, 0; x < width; x, si = x+1, si+step {
			v, av := uint64(g0[si]), uint64(a0[si])
			binary.BigEndian.PutUint64(dst[x*8:], v<<48|v<<32|v<<16|av)
		}
	case ColorRGB:
		var r0, g0, b0, a0 []uint16
		step := 1
		if interleaved {
			step = 3
			if info.Alpha {
				step = 4
			}
			src := raster.native.values[rowBase*step : (rowBase+width)*step]
			r0, g0, b0 = src, src[1:], src[2:]
			if info.Alpha {
				a0 = src[3:]
			}
		} else {
			r0, g0, b0 = raster.planes[0].values[rowBase:rowBase+width], raster.planes[1].values[rowBase:rowBase+width], raster.planes[2].values[rowBase:rowBase+width]
			if info.Alpha {
				a0 = raster.planes[3].values[rowBase : rowBase+width]
			}
		}
		last := (width - 1) * step
		_ = r0[last]
		_ = g0[last]
		_ = b0[last]
		if a0 != nil {
			_ = a0[last]
		}
		if scale8 {
			if step == 1 {
				if a0 == nil {
					for x := range width {
						rv, gv, bv := uint64(byte(r0[x]))*0x0101, uint64(byte(g0[x]))*0x0101, uint64(byte(b0[x]))*0x0101
						binary.BigEndian.PutUint64(dst[x*8:], rv<<48|gv<<32|bv<<16|0xffff)
					}
					return
				}
				for x := range width {
					rv, gv, bv, av := uint64(byte(r0[x]))*0x0101, uint64(byte(g0[x]))*0x0101, uint64(byte(b0[x]))*0x0101, uint64(byte(a0[x]))*0x0101
					binary.BigEndian.PutUint64(dst[x*8:], rv<<48|gv<<32|bv<<16|av)
				}
				return
			}
			if a0 == nil {
				for x, si := 0, 0; x < width; x, si = x+1, si+step {
					rv, gv, bv := uint64(byte(r0[si]))*0x0101, uint64(byte(g0[si]))*0x0101, uint64(byte(b0[si]))*0x0101
					binary.BigEndian.PutUint64(dst[x*8:], rv<<48|gv<<32|bv<<16|0xffff)
				}
				return
			}
			for x, si := 0, 0; x < width; x, si = x+1, si+step {
				rv, gv, bv, av := uint64(byte(r0[si]))*0x0101, uint64(byte(g0[si]))*0x0101, uint64(byte(b0[si]))*0x0101, uint64(byte(a0[si]))*0x0101
				binary.BigEndian.PutUint64(dst[x*8:], rv<<48|gv<<32|bv<<16|av)
			}
			return
		}
		if step == 1 {
			if a0 == nil {
				for x := range width {
					binary.BigEndian.PutUint64(dst[x*8:], uint64(r0[x])<<48|uint64(g0[x])<<32|uint64(b0[x])<<16|0xffff)
				}
				return
			}
			for x := range width {
				binary.BigEndian.PutUint64(dst[x*8:], uint64(r0[x])<<48|uint64(g0[x])<<32|uint64(b0[x])<<16|uint64(a0[x]))
			}
			return
		}
		if a0 == nil {
			for x, si := 0, 0; x < width; x, si = x+1, si+step {
				binary.BigEndian.PutUint64(dst[x*8:], uint64(r0[si])<<48|uint64(g0[si])<<32|uint64(b0[si])<<16|0xffff)
			}
			return
		}
		for x, si := 0, 0; x < width; x, si = x+1, si+step {
			binary.BigEndian.PutUint64(dst[x*8:], uint64(r0[si])<<48|uint64(g0[si])<<32|uint64(b0[si])<<16|uint64(a0[si]))
		}
	default:
		if interleaved {
			stride := 4
			if info.Alpha {
				stride = 5
			}
			src := raster.native.values[rowBase*stride : (rowBase+width)*stride]
			var a0 []uint16
			if info.Alpha {
				a0 = src[4:]
			}
			jxrWriteDirectCMYK8Row(src, src[1:], src[2:], src[3:], a0, stride, width, true, dst)
			return
		}
		var a0 []uint16
		if info.Alpha {
			a0 = raster.planes[4].values[rowBase : rowBase+width]
		}
		jxrWriteDirectCMYK8Row(raster.planes[0].values[rowBase:rowBase+width], raster.planes[1].values[rowBase:rowBase+width], raster.planes[2].values[rowBase:rowBase+width], raster.planes[3].values[rowBase:rowBase+width], a0, 1, width, true, dst)
	}
}

// jxrFastFullUnsignedLayout 检查图像是否为满采样无偏移的八位或十六位无符号灰度、RGB或CMYK，可用于整行切片批处理
// 入参: raster 源图像, info 图像元数据
// 返回: uint8 分量位深, bool 是否交织存储, bool 是否满足满采样无符号批处理条件
func jxrFastFullUnsignedLayout(raster *Raster, info Info) (uint8, bool, bool) {
	if raster == nil {
		return 0, false, false
	}
	bounds := info.Bounds
	if bounds.Empty() {
		return 0, false, false
	}
	switch info.ColorSpace {
	case ColorGray:
		if info.Channels != 1 {
			return 0, false, false
		}
	case ColorRGB:
		if info.Channels != 3 {
			return 0, false, false
		}
	case ColorCMYK, ColorCMYKDirect:
		if info.Channels != 4 {
			return 0, false, false
		}
	default:
		return 0, false, false
	}
	stride := info.Channels
	if info.Alpha {
		stride++
	}
	if len(info.Components) != stride {
		return 0, false, false
	}
	precision := info.Components[0].Precision
	if precision != 8 && precision != 16 {
		return 0, false, false
	}
	for _, component := range info.Components {
		if component.Format != SampleUnsigned || component.Inverted || component.Precision != precision ||
			component.XStep != 1 || component.YStep != 1 ||
			jxrEffectiveOffset(component.XOffset, component.XStep, component.XPositionKnown) != 0 ||
			jxrEffectiveOffset(component.YOffset, component.YStep, component.YPositionKnown) != 0 ||
			component.Bounds != bounds {
			return 0, false, false
		}
	}
	pixels := bounds.Dx() * bounds.Dy()
	if raster.native != nil && len(raster.planes) == 0 {
		n := raster.native
		if n.words != nil || n.channels != info.Channels || n.alpha != info.Alpha || n.bounds != bounds || len(n.values) < pixels*stride {
			return 0, false, false
		}
		return precision, true, true
	}
	if raster.native == nil && len(raster.planes) == stride {
		for index := range stride {
			p := &raster.planes[index]
			if p.words != nil || p.channels != 1 || p.alpha || p.bounds != bounds || len(p.values) < pixels {
				return 0, false, false
			}
		}
		return precision, false, true
	}
	return 0, false, false
}

// jxrFastICC8Layout 检查图像是否满足三通道八位矩阵曲线ICC的整行批量转换条件
// 入参: raster 源图像, info 图像元数据, icc ICC转换指针
// 返回: bool 是否交织存储, bool 是否可走八位ICC快路径
func jxrFastICC8Layout(raster *Raster, info Info, icc *jxrICCTransform) (bool, bool) {
	if icc == nil || icc.fast8 == nil || info.Premultiplied || info.ColorSpace != ColorRGB || info.Channels != 3 {
		return false, false
	}
	precision, interleaved, ok := jxrFastFullUnsignedLayout(raster, info)
	return interleaved, ok && precision == 8
}

// jxrFastICCCLUTLayout 检查图像是否满足三维或四维整数CLUT ICC的整行批量转换条件
// 入参: raster 源图像, info 图像元数据, icc ICC转换指针
// 返回: uint8 分量位深, bool 是否交织存储, bool 是否可走CLUT整行快路径
func jxrFastICCCLUTLayout(raster *Raster, info Info, icc *jxrICCTransform) (uint8, bool, bool) {
	if icc == nil || !icc.canFastCLUTRow() || info.Premultiplied || info.Channels != icc.channels {
		return 0, false, false
	}
	return jxrFastFullUnsignedLayout(raster, info)
}

// jxrFastICCMatrix16Layout 检查图像是否满足十六位无符号RGB矩阵曲线ICC的整行批量转换条件
// 入参: raster 源图像, info 图像元数据, icc ICC转换指针
// 返回: bool 是否交织存储, bool 是否可走十六位矩阵曲线快路径
func jxrFastICCMatrix16Layout(raster *Raster, info Info, icc *jxrICCTransform) (bool, bool) {
	if icc == nil || !icc.canFastMatrix16Row() || info.Premultiplied || info.ColorSpace != ColorRGB || info.Channels != 3 {
		return false, false
	}
	precision, interleaved, ok := jxrFastFullUnsignedLayout(raster, info)
	return interleaved, ok && precision == 16
}

// jxrIsStandardYCCMatrix 判断H.273矩阵编号是否采用标准非恒定亮度YCC到RGB反解公式
// 入参: code H.273矩阵编号
// 返回: bool 为标准非恒定亮度YCC矩阵时为真
func jxrIsStandardYCCMatrix(code uint16) bool {
	switch code {
	case 0, 8, 10, 11, 13, 14, 15, 16, 17:
		return false
	default:
		return true
	}
}

// jxrFastYCCLayout 检查图像是否为八位或十六位无符号YCC且色度分量几何相位一致，支持444、422与420整行批处理
// 入参: raster 源图像, info 图像元数据
// 返回: uint8 分量位深, bool 是否交织存储, bool 是否可走YCC整行批处理
func jxrFastYCCLayout(raster *Raster, info Info) (uint8, bool, bool) {
	if raster == nil || info.ColorSpace != ColorYCC || info.Channels != 3 {
		return 0, false, false
	}
	bounds := info.Bounds
	if bounds.Empty() {
		return 0, false, false
	}
	stride := 3
	if info.Alpha {
		stride = 4
	}
	if len(info.Components) != stride {
		return 0, false, false
	}
	precision := info.Components[0].Precision
	if precision != 8 && precision != 16 {
		return 0, false, false
	}
	for index, comp := range info.Components {
		if comp.Format != SampleUnsigned || comp.Inverted || comp.Precision != precision || comp.Bounds.Empty() {
			return 0, false, false
		}
		if index == 0 || index == 3 {
			if comp.XStep != 1 || comp.YStep != 1 ||
				jxrEffectiveOffset(comp.XOffset, comp.XStep, comp.XPositionKnown) != 0 ||
				jxrEffectiveOffset(comp.YOffset, comp.YStep, comp.YPositionKnown) != 0 ||
				comp.Bounds != bounds {
				return 0, false, false
			}
		}
	}
	cb, cr := info.Components[1], info.Components[2]
	if cb.Bounds != cr.Bounds || cb.XStep != cr.XStep || cb.YStep != cr.YStep || !jxrSharedChromaPhase(cb, cr) {
		return 0, false, false
	}
	pixels := bounds.Dx() * bounds.Dy()
	if raster.native != nil && len(raster.planes) == 0 {
		if cb.XStep != 1 || cb.YStep != 1 || cb.Bounds != bounds ||
			jxrEffectiveOffset(cb.XOffset, cb.XStep, cb.XPositionKnown) != 0 ||
			jxrEffectiveOffset(cb.YOffset, cb.YStep, cb.YPositionKnown) != 0 {
			return 0, false, false
		}
		n := raster.native
		if n.words != nil || n.channels != 3 || n.alpha != info.Alpha || n.bounds != bounds || len(n.values) < pixels*stride {
			return 0, false, false
		}
		return precision, true, true
	}
	if raster.native == nil && len(raster.planes) == stride {
		for index := range stride {
			p := &raster.planes[index]
			cbBounds := info.Components[index].Bounds
			if p.words != nil || p.channels != 1 || p.alpha || p.bounds != cbBounds || len(p.values) < cbBounds.Dx()*cbBounds.Dy() {
				return 0, false, false
			}
		}
		return precision, false, true
	}
	return 0, false, false
}

// jxrPrepareYCCFastRow 为无符号YCC整行批处理准备当前行的亮度、透明度及上下邻行色度切片与共享重采样参数
// 入参: raster 源图像, info 图像元数据, interleaved 是否交织存储, filter 重采样策略, row 零起点行号, width,height 显示尺寸, taps 可选预计算水平采样表
// 返回: jxrYCCFastRow 单行YCC采样切片与参数
func jxrPrepareYCCFastRow(raster *Raster, info Info, interleaved bool, filter ResampleFilter, row, width, height int, taps []jxrAxisTap) jxrYCCFastRow {
	var yr jxrYCCFastRow
	yr.nearest = filter == ResampleNearest
	yr.taps = taps
	if interleaved {
		step := 3
		if info.Alpha {
			step = 4
		}
		src := raster.native.values[row*width*step : (row+1)*width*step]
		yr.yRow, yr.cb0, yr.cr0 = src, src[1:], src[2:]
		if info.Alpha {
			yr.aRow = src[3:]
		}
		yr.step = step
		yr.directChroma = true
		return yr
	}
	cbInfo := info.Components[1]
	cbSrcW, cbSrcH := cbInfo.Bounds.Dx(), cbInfo.Bounds.Dy()
	cbOffX := jxrEffectiveOffset(cbInfo.XOffset, cbInfo.XStep, cbInfo.XPositionKnown)
	cbOffY := jxrEffectiveOffset(cbInfo.YOffset, cbInfo.YStep, cbInfo.YPositionKnown)
	y0, y1, fy := resampleJXRAxis(row, height, height, cbSrcH, cbOffY, cbInfo.YStep)
	if yr.nearest {
		if fy >= 0.5 {
			y0 = y1
		}
		fy = 0
	}
	yr.yRow = raster.planes[0].values[row*width : (row+1)*width]
	yr.cb0 = raster.planes[1].values[y0*cbSrcW : (y0+1)*cbSrcW]
	yr.cr0 = raster.planes[2].values[y0*cbSrcW : (y0+1)*cbSrcW]
	if fy != 0 {
		yr.cb1 = raster.planes[1].values[y1*cbSrcW : (y1+1)*cbSrcW]
		yr.cr1 = raster.planes[2].values[y1*cbSrcW : (y1+1)*cbSrcW]
	}
	if info.Alpha {
		yr.aRow = raster.planes[3].values[row*width : (row+1)*width]
	}
	yr.step = 1
	yr.cbSrcW = cbSrcW
	yr.cbOffX = cbOffX
	yr.cbXStep = cbInfo.XStep
	yr.fy = fy
	yr.directChroma = cbInfo.XStep == 1 && cbInfo.YStep == 1 && cbSrcW == width && cbSrcH == height && cbOffX == 0 && cbOffY == 0
	return yr
}

// jxrYCCChromaTap 返回指定显示列在共享色度网格上的水平采样索引与插值权重
// 入参: yr 单行YCC采样参数, x 显示列号, width 显示宽度
// 返回: int 左邻色度索引, int 右邻色度索引, float64 右邻权重
func jxrYCCChromaTap(yr *jxrYCCFastRow, x, width int) (int, int, float64) {
	if len(yr.taps) == width {
		tap := yr.taps[x]
		return tap.x0, tap.x1, tap.fx
	}
	x0, x1, fx := resampleJXRAxis(x, width, width, yr.cbSrcW, yr.cbOffX, yr.cbXStep)
	if yr.nearest {
		if fx >= 0.5 {
			x0 = x1
		}
		return x0, x1, 0
	}
	return x0, x1, fx
}

// jxrExtractRGBRowSlices 从已校验满采样8位或16位无符号RGB图像提取指定行的三通道及可选透明度切片与像素步长
// 入参: raster 源图像, interleaved 是否交织存储, row 零起点行号, width 行宽
// 返回: []uint16 红、绿、蓝与可选透明度切片, int 像素步长
func jxrExtractRGBRowSlices(raster *Raster, interleaved bool, row, width int) ([]uint16, []uint16, []uint16, []uint16, int) {
	rowBase := row * width
	if interleaved {
		step := 3
		if raster.info.Alpha {
			step = 4
		}
		src := raster.native.values[rowBase*step : (rowBase+width)*step]
		var a0 []uint16
		if raster.info.Alpha {
			a0 = src[3:]
		}
		return src, src[1:], src[2:], a0, step
	}
	var a0 []uint16
	if raster.info.Alpha {
		a0 = raster.planes[3].values[rowBase : rowBase+width]
	}
	return raster.planes[0].values[rowBase : rowBase+width], raster.planes[1].values[rowBase : rowBase+width], raster.planes[2].values[rowBase : rowBase+width], a0, 1
}

// jxrConvertICCFast8RowNRGBA 将满采样八位RGB单行经零误差矩阵曲线ICC批量转换为八位NRGBA字节
// 入参: icc ICC转换指针, raster 源图像, interleaved 是否交织存储, row 零起点行号, width 行宽, dst 目标八位RGBA字节切片
func jxrConvertICCFast8RowNRGBA(icc *jxrICCTransform, raster *Raster, interleaved bool, row, width int, dst []byte) {
	r0, g0, b0, a0, step := jxrExtractRGBRowSlices(raster, interleaved, row, width)
	icc.convertRowNRGBA8(r0, g0, b0, a0, step, width, dst)
}

// jxrConvertICCFast8RowNRGBA64 将满采样八位RGB单行经零误差矩阵曲线ICC批量转换为大端十六位NRGBA64字节
// 入参: icc ICC转换指针, raster 源图像, interleaved 是否交织存储, row 零起点行号, width 行宽, dst 目标十六位大端RGBA字节切片
func jxrConvertICCFast8RowNRGBA64(icc *jxrICCTransform, raster *Raster, interleaved bool, row, width int, dst []byte) {
	r0, g0, b0, a0, step := jxrExtractRGBRowSlices(raster, interleaved, row, width)
	icc.convertRowNRGBA64(r0, g0, b0, a0, step, width, dst)
}

// jxrConvertICCFast8RowLinear 将满采样八位RGB单行经零误差矩阵曲线ICC批量转换为D65线性scRGB浮点切片
// 入参: icc ICC转换指针, raster 源图像, interleaved 是否交织存储, row 零起点行号, width 行宽, dst 目标线性浮点切片
func jxrConvertICCFast8RowLinear(icc *jxrICCTransform, raster *Raster, interleaved bool, row, width int, dst []float64) {
	r0, g0, b0, a0, step := jxrExtractRGBRowSlices(raster, interleaved, row, width)
	icc.convertRowLinear(r0, g0, b0, a0, step, width, dst)
}

// displayJXRICCFast8 对满采样八位RGB三通道矩阵曲线ICC图像执行整行批量渲染为十六位NRGBA64图像
// 入参: ctx 已规范化Context, raster 源图像, icc ICC转换指针, interleaved 是否交织存储, output 目标十六位标准图像
// 返回: error 取消错误
func displayJXRICCFast8(ctx context.Context, raster *Raster, icc *jxrICCTransform, interleaved bool, output *image.NRGBA64) error {
	width, height := output.Rect.Dx(), output.Rect.Dy()
	minPixels := 16384
	if icc.fast8.identity16 || icc.fast8.decoupled16 {
		minPixels = 262144
	}
	if height >= 32 && width*height >= minPixels {
		minRows := max(16, minPixels/max(width*4, 1))
		workers, chunkRows, tasks := jxrMacroChunkPlan(height, minRows, normalizeJXRWorkers(0))
		if workers > 1 {
			return runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
				startY := task * chunkRows
				endY := min(startY+chunkRows, height)
				for y := startY; y < endY; y++ {
					if err := runCtx.Err(); err != nil {
						return err
					}
					jxrConvertICCFast8RowNRGBA64(icc, raster, interleaved, y, width, output.Pix[y*output.Stride:y*output.Stride+width*8])
				}
				return runCtx.Err()
			})
		}
	}
	for y := range height {
		if y&31 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		jxrConvertICCFast8RowNRGBA64(icc, raster, interleaved, y, width, output.Pix[y*output.Stride:y*output.Stride+width*8])
	}
	return ctx.Err()
}

// jxrExtractCLUTRowSlices 从已校验满采样无符号RGB或CMYK图像提取指定行的三或四通道及可选透明度切片与像素步长
// 入参: raster 源图像, channels 色彩通道数, interleaved 是否交织存储, row 零起点行号, width 行宽
// 返回: []uint16 各源通道与可选透明度切片, int 像素步长
func jxrExtractCLUTRowSlices(raster *Raster, channels int, interleaved bool, row, width int) ([]uint16, []uint16, []uint16, []uint16, []uint16, int) {
	if channels == 3 {
		r0, g0, b0, a0, step := jxrExtractRGBRowSlices(raster, interleaved, row, width)
		return r0, g0, b0, nil, a0, step
	}
	rowBase := row * width
	if interleaved {
		step := 4
		if raster.info.Alpha {
			step = 5
		}
		src := raster.native.values[rowBase*step : (rowBase+width)*step]
		var a0 []uint16
		if raster.info.Alpha {
			a0 = src[4:]
		}
		return src, src[1:], src[2:], src[3:], a0, step
	}
	var a0 []uint16
	if raster.info.Alpha {
		a0 = raster.planes[4].values[rowBase : rowBase+width]
	}
	return raster.planes[0].values[rowBase : rowBase+width], raster.planes[1].values[rowBase : rowBase+width], raster.planes[2].values[rowBase : rowBase+width], raster.planes[3].values[rowBase : rowBase+width], a0, 1
}

// jxrConvertICCCLUTRowNRGBA 将满采样无符号RGB或CMYK单行经CLUT ICC批量转换为八位NRGBA字节
// 入参: icc ICC转换指针, raster 源图像, precision 分量位深, interleaved 是否交织存储, row 零起点行号, width 行宽, dst 目标八位RGBA字节切片
func jxrConvertICCCLUTRowNRGBA(icc *jxrICCTransform, raster *Raster, precision uint8, interleaved bool, row, width int, dst []byte) {
	c0, c1, c2, c3, a0, step := jxrExtractCLUTRowSlices(raster, icc.channels, interleaved, row, width)
	icc.convertRowCLUTNRGBA8(c0, c1, c2, c3, a0, step, width, precision == 8, dst)
}

// jxrConvertICCCLUTRowNRGBA64 将满采样无符号RGB或CMYK单行经CLUT ICC批量转换为大端十六位NRGBA64字节
// 入参: icc ICC转换指针, raster 源图像, precision 分量位深, interleaved 是否交织存储, row 零起点行号, width 行宽, dst 目标十六位大端RGBA字节切片
func jxrConvertICCCLUTRowNRGBA64(icc *jxrICCTransform, raster *Raster, precision uint8, interleaved bool, row, width int, dst []byte) {
	c0, c1, c2, c3, a0, step := jxrExtractCLUTRowSlices(raster, icc.channels, interleaved, row, width)
	icc.convertRowCLUTNRGBA64(c0, c1, c2, c3, a0, step, width, precision == 8, dst)
}

// jxrConvertICCCLUTRowLinear 将满采样无符号RGB或CMYK单行经CLUT ICC批量转换为D65线性scRGB浮点切片
// 入参: icc ICC转换指针, raster 源图像, precision 分量位深, interleaved 是否交织存储, row 零起点行号, width 行宽, dst 目标线性浮点切片
func jxrConvertICCCLUTRowLinear(icc *jxrICCTransform, raster *Raster, precision uint8, interleaved bool, row, width int, dst []float64) {
	c0, c1, c2, c3, a0, step := jxrExtractCLUTRowSlices(raster, icc.channels, interleaved, row, width)
	icc.convertRowCLUTLinear(c0, c1, c2, c3, a0, step, width, precision == 8, dst)
}

// jxrConvertICCMatrix16RowNRGBA 将满采样十六位RGB单行经矩阵曲线ICC批量转换为八位NRGBA字节
// 入参: icc ICC转换指针, raster 源图像, interleaved 是否交织存储, row 零起点行号, width 行宽, dst 目标八位RGBA字节切片
func jxrConvertICCMatrix16RowNRGBA(icc *jxrICCTransform, raster *Raster, interleaved bool, row, width int, dst []byte) {
	r0, g0, b0, a0, step := jxrExtractRGBRowSlices(raster, interleaved, row, width)
	icc.convertRowMatrix16NRGBA8(r0, g0, b0, a0, step, width, dst)
}

// jxrConvertICCMatrix16RowNRGBA64 将满采样十六位RGB单行经矩阵曲线ICC批量转换为大端十六位NRGBA64字节
// 入参: icc ICC转换指针, raster 源图像, interleaved 是否交织存储, row 零起点行号, width 行宽, dst 目标十六位大端RGBA字节切片
func jxrConvertICCMatrix16RowNRGBA64(icc *jxrICCTransform, raster *Raster, interleaved bool, row, width int, dst []byte) {
	r0, g0, b0, a0, step := jxrExtractRGBRowSlices(raster, interleaved, row, width)
	icc.convertRowMatrix16NRGBA64(r0, g0, b0, a0, step, width, dst)
}

// jxrConvertICCMatrix16RowLinear 将满采样十六位RGB单行经矩阵曲线ICC批量转换为D65线性scRGB浮点切片
// 入参: icc ICC转换指针, raster 源图像, interleaved 是否交织存储, row 零起点行号, width 行宽, dst 目标线性浮点切片
func jxrConvertICCMatrix16RowLinear(icc *jxrICCTransform, raster *Raster, interleaved bool, row, width int, dst []float64) {
	r0, g0, b0, a0, step := jxrExtractRGBRowSlices(raster, interleaved, row, width)
	icc.convertRowMatrix16Linear(r0, g0, b0, a0, step, width, dst)
}

// displayJXRICCCLUT 对满采样无符号RGB或CMYK CLUT ICC图像执行多核整行批量渲染为十六位NRGBA64图像
// 入参: ctx 已规范化Context, raster 源图像, icc ICC转换指针, precision 分量位深, interleaved 是否交织存储, output 目标十六位标准图像
// 返回: error 取消错误
func displayJXRICCCLUT(ctx context.Context, raster *Raster, icc *jxrICCTransform, precision uint8, interleaved bool, output *image.NRGBA64) error {
	width, height := output.Rect.Dx(), output.Rect.Dy()
	if height >= 16 && width*height >= 4096 {
		minRows := max(8, 4096/max(width, 1))
		workers, chunkRows, tasks := jxrMacroChunkPlan(height, minRows, normalizeJXRWorkers(0))
		if workers > 1 {
			return runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
				startY := task * chunkRows
				endY := min(startY+chunkRows, height)
				for y := startY; y < endY; y++ {
					if err := runCtx.Err(); err != nil {
						return err
					}
					jxrConvertICCCLUTRowNRGBA64(icc, raster, precision, interleaved, y, width, output.Pix[y*output.Stride:y*output.Stride+width*8])
				}
				return runCtx.Err()
			})
		}
	}
	for y := range height {
		if y&15 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		jxrConvertICCCLUTRowNRGBA64(icc, raster, precision, interleaved, y, width, output.Pix[y*output.Stride:y*output.Stride+width*8])
	}
	return ctx.Err()
}

// displayJXRICCMatrix16 对满采样十六位无符号RGB矩阵曲线ICC图像执行多核整行批量渲染为十六位NRGBA64图像
// 入参: ctx 已规范化Context, raster 源图像, icc ICC转换指针, interleaved 是否交织存储, output 目标十六位标准图像
// 返回: error 取消错误
func displayJXRICCMatrix16(ctx context.Context, raster *Raster, icc *jxrICCTransform, interleaved bool, output *image.NRGBA64) error {
	width, height := output.Rect.Dx(), output.Rect.Dy()
	if height >= 16 && width*height >= 8192 {
		minRows := max(8, 8192/max(width, 1))
		workers, chunkRows, tasks := jxrMacroChunkPlan(height, minRows, normalizeJXRWorkers(0))
		if workers > 1 {
			return runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
				startY := task * chunkRows
				endY := min(startY+chunkRows, height)
				for y := startY; y < endY; y++ {
					if err := runCtx.Err(); err != nil {
						return err
					}
					jxrConvertICCMatrix16RowNRGBA64(icc, raster, interleaved, y, width, output.Pix[y*output.Stride:y*output.Stride+width*8])
				}
				return runCtx.Err()
			})
		}
	}
	for y := range height {
		if y&15 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		jxrConvertICCMatrix16RowNRGBA64(icc, raster, interleaved, y, width, output.Pix[y*output.Stride:y*output.Stride+width*8])
	}
	return ctx.Err()
}

// displayJXRLinearUnsignedDirect 对满采样无偏移八位或十六位无符号线性灰度或RGB图像执行整行批处理显示转换
// 入参: ctx 已规范化Context, raster 源图像, info 图像元数据, precision 分量位深, interleaved 是否交织存储, output 目标十六位标准图像
// 返回: error 取消错误
func displayJXRLinearUnsignedDirect(ctx context.Context, raster *Raster, info Info, precision uint8, interleaved bool, output *image.NRGBA64) error {
	width, height := output.Rect.Dx(), output.Rect.Dy()
	minPixels := 16384
	if precision == 8 {
		minPixels = 262144
	}
	if height >= 32 && width*height >= minPixels {
		minRows := max(16, 16384/max(width, 1))
		workers, chunkRows, tasks := jxrMacroChunkPlan(height, minRows, normalizeJXRWorkers(0))
		if workers > 1 {
			return runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
				startY := task * chunkRows
				endY := min(startY+chunkRows, height)
				for y := startY; y < endY; y++ {
					if err := runCtx.Err(); err != nil {
						return err
					}
					displayJXRLinearUnsignedRow64(raster, info, precision, interleaved, y, width, output.Pix[y*output.Stride:y*output.Stride+width*8])
				}
				return runCtx.Err()
			})
		}
	}
	for y := range height {
		if y&31 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		displayJXRLinearUnsignedRow64(raster, info, precision, interleaved, y, width, output.Pix[y*output.Stride:y*output.Stride+width*8])
	}
	return ctx.Err()
}

// displayJXRLinearUnsignedRow64 将单行八位或十六位线性无符号灰度或RGB批量转换为大端十六位sRGB字节
// 入参: raster 源图像, info 图像元数据, precision 分量位深, interleaved 是否交织存储, row 零起点行号, width 行宽, dst 目标字节切片
func displayJXRLinearUnsignedRow64(raster *Raster, info Info, precision uint8, interleaved bool, row, width int, dst []byte) {
	if width <= 0 {
		return
	}
	dst = dst[:width*8]
	_ = dst[width*8-1]
	rowBase := row * width
	if info.ColorSpace == ColorGray {
		var g0, a0 []uint16
		step := 1
		if interleaved {
			if info.Alpha {
				step = 2
			}
			src := raster.native.values[rowBase*step : (rowBase+width)*step]
			g0 = src
			if info.Alpha {
				a0 = src[1:]
			}
		} else {
			g0 = raster.planes[0].values[rowBase : rowBase+width]
			if info.Alpha {
				a0 = raster.planes[1].values[rowBase : rowBase+width]
			}
		}
		last := (width - 1) * step
		_ = g0[last]
		if a0 != nil {
			_ = a0[last]
		}
		if precision == 8 {
			if a0 == nil {
				for x, si := 0, 0; x < width; x, si = x+1, si+step {
					v := uint64(jxrLinear8ToSRGB16[byte(g0[si])])
					binary.BigEndian.PutUint64(dst[x*8:], v<<48|v<<32|v<<16|0xffff)
				}
				return
			}
			for x, si := 0, 0; x < width; x, si = x+1, si+step {
				v, av := uint64(jxrLinear8ToSRGB16[byte(g0[si])]), uint64(byte(a0[si]))*0x0101
				binary.BigEndian.PutUint64(dst[x*8:], v<<48|v<<32|v<<16|av)
			}
			return
		}
		if a0 == nil {
			for x, si := 0, 0; x < width; x, si = x+1, si+step {
				v := uint64(displayLinearWord(float64(g0[si]) / 65535.0))
				binary.BigEndian.PutUint64(dst[x*8:], v<<48|v<<32|v<<16|0xffff)
			}
			return
		}
		for x, si := 0, 0; x < width; x, si = x+1, si+step {
			v, av := uint64(displayLinearWord(float64(g0[si])/65535.0)), uint64(a0[si])
			binary.BigEndian.PutUint64(dst[x*8:], v<<48|v<<32|v<<16|av)
		}
		return
	}
	r0, g0, b0, a0, step := jxrExtractRGBRowSlices(raster, interleaved, row, width)
	last := (width - 1) * step
	_ = r0[last]
	_ = g0[last]
	_ = b0[last]
	if a0 != nil {
		_ = a0[last]
	}
	if precision == 8 {
		if a0 == nil {
			for x, si := 0, 0; x < width; x, si = x+1, si+step {
				rv, gv, bv := uint64(jxrLinear8ToSRGB16[byte(r0[si])]), uint64(jxrLinear8ToSRGB16[byte(g0[si])]), uint64(jxrLinear8ToSRGB16[byte(b0[si])])
				binary.BigEndian.PutUint64(dst[x*8:], rv<<48|gv<<32|bv<<16|0xffff)
			}
			return
		}
		for x, si := 0, 0; x < width; x, si = x+1, si+step {
			rv, gv, bv := uint64(jxrLinear8ToSRGB16[byte(r0[si])]), uint64(jxrLinear8ToSRGB16[byte(g0[si])]), uint64(jxrLinear8ToSRGB16[byte(b0[si])])
			av := uint64(byte(a0[si])) * 0x0101
			binary.BigEndian.PutUint64(dst[x*8:], rv<<48|gv<<32|bv<<16|av)
		}
		return
	}
	if a0 == nil {
		for x, si := 0, 0; x < width; x, si = x+1, si+step {
			rv := uint64(displayLinearWord(float64(r0[si]) / 65535.0))
			gv := uint64(displayLinearWord(float64(g0[si]) / 65535.0))
			bv := uint64(displayLinearWord(float64(b0[si]) / 65535.0))
			binary.BigEndian.PutUint64(dst[x*8:], rv<<48|gv<<32|bv<<16|0xffff)
		}
		return
	}
	for x, si := 0, 0; x < width; x, si = x+1, si+step {
		rv := uint64(displayLinearWord(float64(r0[si]) / 65535.0))
		gv := uint64(displayLinearWord(float64(g0[si]) / 65535.0))
		bv := uint64(displayLinearWord(float64(b0[si]) / 65535.0))
		av := uint64(a0[si])
		binary.BigEndian.PutUint64(dst[x*8:], rv<<48|gv<<32|bv<<16|av)
	}
}

// displayJXRYCCDirect 对八位或十六位无符号标准SDR YCC图像执行整行色度上采样与矩阵融合批处理显示转换
// 入参: ctx 已规范化Context, raster 源图像, info 图像元数据, display CICP显示参数, precision 分量位深, interleaved 是否交织存储, filter 重采样策略, output 目标十六位标准图像
// 返回: error 取消错误
func displayJXRYCCDirect(ctx context.Context, raster *Raster, info Info, display *jxrCICPColorDisplay, precision uint8, interleaved bool, filter ResampleFilter, output *image.NRGBA64) error {
	width, height := output.Rect.Dx(), output.Rect.Dy()
	var taps []jxrAxisTap
	if !interleaved && height > 1 {
		if list := buildJXRAxisTaps([]Component{{info: info.Components[1]}}, width, filter); len(list) > 0 {
			taps = list[0]
		}
	}
	if height >= 32 && width*height >= 16384 {
		workers, chunkRows, tasks := jxrMacroChunkPlan(height, 16, normalizeJXRWorkers(0))
		if workers > 1 {
			return runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
				startY := task * chunkRows
				endY := min(startY+chunkRows, height)
				for y := startY; y < endY; y++ {
					if err := runCtx.Err(); err != nil {
						return err
					}
					if err := displayJXRYCCRow64(runCtx, raster, info, display, precision, interleaved, filter, y, width, height, taps, output.Pix[y*output.Stride:y*output.Stride+width*8]); err != nil {
						return err
					}
				}
				return runCtx.Err()
			})
		}
	}
	for y := range height {
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := displayJXRYCCRow64(ctx, raster, info, display, precision, interleaved, filter, y, width, height, taps, output.Pix[y*output.Stride:y*output.Stride+width*8]); err != nil {
			return err
		}
	}
	return ctx.Err()
}

// displayJXRYCCRow64 执行单行无符号标准SDR YCC色度上采样、矩阵解码及十六位大端sRGB写出
// 入参: ctx 已规范化Context, raster 源图像, info 图像元数据, display CICP显示参数, precision 分量位深, interleaved 是否交织存储, filter 重采样策略, row 行号, width,height 尺寸, taps 可选水平采样表, dst 目标字节切片
// 返回: error 取消错误
func displayJXRYCCRow64(ctx context.Context, raster *Raster, info Info, display *jxrCICPColorDisplay, precision uint8, interleaved bool, filter ResampleFilter, row, width, height int, taps []jxrAxisTap, dst []byte) error {
	if width <= 0 {
		return ctx.Err()
	}
	dst = dst[:width*8]
	_ = dst[width*8-1]
	yr := jxrPrepareYCCFastRow(raster, info, interleaved, filter, row, width, height, taps)
	off0, off1, off2 := display.offset[0], display.offset[1], display.offset[2]
	sc0, sc1, sc2 := display.scale[0], display.scale[1], display.scale[2]
	kr, kb := display.red, display.blue
	kCr, kCb, invKg := 2*(1-kr), 2*(1-kb), 1-kr-kb
	directSRGB := display.transfer == jxrCICPDirectSRGB
	transfer := display.transfer
	m := display.matrix
	fy, wy0 := yr.fy, 1-yr.fy
	is8 := precision == 8
	if is8 && directSRGB && !yr.directChroma && len(yr.taps) == width && yr.aRow == nil {
		yRow, cb0, cr0, rowTaps := yr.yRow[:width], yr.cb0, yr.cr0, yr.taps[:width]
		if yr.nearest {
			for start := 0; start < width; start += 1024 {
				if start > 0 {
					if err := ctx.Err(); err != nil {
						return err
					}
				}
				end := min(start+1024, width)
				for x := start; x < end; x++ {
					x0 := rowTaps[x].x0
					y0 := (jxrByteToFloat64[byte(yRow[x])] - off0) * sc0
					cb := (jxrByteToFloat64[byte(cb0[x0])] - off1) * sc1
					cr := (jxrByteToFloat64[byte(cr0[x0])] - off2) * sc2
					red := y0 + kCr*cr
					blue := y0 + kCb*cb
					green := (y0 - kr*red - kb*blue) / invKg
					r16, g16, b16 := uint64(displayWord(red)), uint64(displayWord(green)), uint64(displayWord(blue))
					binary.BigEndian.PutUint64(dst[x*8:], r16<<48|g16<<32|b16<<16|0xffff)
				}
			}
			return ctx.Err()
		}
		if fy == 0 {
			for start := 0; start < width; start += 1024 {
				if start > 0 {
					if err := ctx.Err(); err != nil {
						return err
					}
				}
				end := min(start+1024, width)
				for x := start; x < end; x++ {
					tap := rowTaps[x]
					cbv := jxrByteToFloat64[byte(cb0[tap.x0])]
					crv := jxrByteToFloat64[byte(cr0[tap.x0])]
					if tap.fx != 0 {
						wx0 := 1 - tap.fx
						cbv = cbv*wx0 + jxrByteToFloat64[byte(cb0[tap.x1])]*tap.fx
						crv = crv*wx0 + jxrByteToFloat64[byte(cr0[tap.x1])]*tap.fx
					}
					y0 := (jxrByteToFloat64[byte(yRow[x])] - off0) * sc0
					cb := (cbv - off1) * sc1
					cr := (crv - off2) * sc2
					red := y0 + kCr*cr
					blue := y0 + kCb*cb
					green := (y0 - kr*red - kb*blue) / invKg
					r16, g16, b16 := uint64(displayWord(red)), uint64(displayWord(green)), uint64(displayWord(blue))
					binary.BigEndian.PutUint64(dst[x*8:], r16<<48|g16<<32|b16<<16|0xffff)
				}
			}
			return ctx.Err()
		}
		cb1, cr1 := yr.cb1, yr.cr1
		for start := 0; start < width; start += 1024 {
			if start > 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			end := min(start+1024, width)
			for x := start; x < end; x++ {
				tap := rowTaps[x]
				var cbv, crv float64
				if tap.fx == 0 {
					cbv = jxrByteToFloat64[byte(cb0[tap.x0])]*wy0 + jxrByteToFloat64[byte(cb1[tap.x0])]*fy
					crv = jxrByteToFloat64[byte(cr0[tap.x0])]*wy0 + jxrByteToFloat64[byte(cr1[tap.x0])]*fy
				} else {
					wx0 := 1 - tap.fx
					cbv = (jxrByteToFloat64[byte(cb0[tap.x0])]*wx0+jxrByteToFloat64[byte(cb0[tap.x1])]*tap.fx)*wy0 + (jxrByteToFloat64[byte(cb1[tap.x0])]*wx0+jxrByteToFloat64[byte(cb1[tap.x1])]*tap.fx)*fy
					crv = (jxrByteToFloat64[byte(cr0[tap.x0])]*wx0+jxrByteToFloat64[byte(cr0[tap.x1])]*tap.fx)*wy0 + (jxrByteToFloat64[byte(cr1[tap.x0])]*wx0+jxrByteToFloat64[byte(cr1[tap.x1])]*tap.fx)*fy
				}
				y0 := (jxrByteToFloat64[byte(yRow[x])] - off0) * sc0
				cb := (cbv - off1) * sc1
				cr := (crv - off2) * sc2
				red := y0 + kCr*cr
				blue := y0 + kCb*cb
				green := (y0 - kr*red - kb*blue) / invKg
				r16, g16, b16 := uint64(displayWord(red)), uint64(displayWord(green)), uint64(displayWord(blue))
				binary.BigEndian.PutUint64(dst[x*8:], r16<<48|g16<<32|b16<<16|0xffff)
			}
		}
		return ctx.Err()
	}
	for start := 0; start < width; start += 1024 {
		if start > 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		end := min(start+1024, width)
		for x := start; x < end; x++ {
			si := x * yr.step
			var yv, cbv, crv float64
			if is8 {
				yv = jxrByteToFloat64[byte(yr.yRow[si])]
				if yr.directChroma {
					cbv = jxrByteToFloat64[byte(yr.cb0[si])]
					crv = jxrByteToFloat64[byte(yr.cr0[si])]
				} else {
					x0, x1, fx := jxrYCCChromaTap(&yr, x, width)
					if fx == 0 && fy == 0 {
						cbv = jxrByteToFloat64[byte(yr.cb0[x0])]
						crv = jxrByteToFloat64[byte(yr.cr0[x0])]
					} else if fy == 0 {
						wx0 := 1 - fx
						cbv = jxrByteToFloat64[byte(yr.cb0[x0])]*wx0 + jxrByteToFloat64[byte(yr.cb0[x1])]*fx
						crv = jxrByteToFloat64[byte(yr.cr0[x0])]*wx0 + jxrByteToFloat64[byte(yr.cr0[x1])]*fx
					} else if fx == 0 {
						cbv = jxrByteToFloat64[byte(yr.cb0[x0])]*wy0 + jxrByteToFloat64[byte(yr.cb1[x0])]*fy
						crv = jxrByteToFloat64[byte(yr.cr0[x0])]*wy0 + jxrByteToFloat64[byte(yr.cr1[x0])]*fy
					} else {
						wx0 := 1 - fx
						cbv = (jxrByteToFloat64[byte(yr.cb0[x0])]*wx0+jxrByteToFloat64[byte(yr.cb0[x1])]*fx)*wy0 + (jxrByteToFloat64[byte(yr.cb1[x0])]*wx0+jxrByteToFloat64[byte(yr.cb1[x1])]*fx)*fy
						crv = (jxrByteToFloat64[byte(yr.cr0[x0])]*wx0+jxrByteToFloat64[byte(yr.cr0[x1])]*fx)*wy0 + (jxrByteToFloat64[byte(yr.cr1[x0])]*wx0+jxrByteToFloat64[byte(yr.cr1[x1])]*fx)*fy
					}
				}
			} else {
				yv = float64(yr.yRow[si]) / 65535.0
				if yr.directChroma {
					cbv = float64(yr.cb0[si]) / 65535.0
					crv = float64(yr.cr0[si]) / 65535.0
				} else {
					x0, x1, fx := jxrYCCChromaTap(&yr, x, width)
					if fx == 0 && fy == 0 {
						cbv = float64(yr.cb0[x0]) / 65535.0
						crv = float64(yr.cr0[x0]) / 65535.0
					} else if fy == 0 {
						wx0 := 1 - fx
						cbv = (float64(yr.cb0[x0])/65535.0)*wx0 + (float64(yr.cb0[x1])/65535.0)*fx
						crv = (float64(yr.cr0[x0])/65535.0)*wx0 + (float64(yr.cr0[x1])/65535.0)*fx
					} else if fx == 0 {
						cbv = (float64(yr.cb0[x0])/65535.0)*wy0 + (float64(yr.cb1[x0])/65535.0)*fy
						crv = (float64(yr.cr0[x0])/65535.0)*wy0 + (float64(yr.cr1[x0])/65535.0)*fy
					} else {
						wx0 := 1 - fx
						cbv = ((float64(yr.cb0[x0])/65535.0)*wx0+(float64(yr.cb0[x1])/65535.0)*fx)*wy0 + ((float64(yr.cb1[x0])/65535.0)*wx0+(float64(yr.cb1[x1])/65535.0)*fx)*fy
						crv = ((float64(yr.cr0[x0])/65535.0)*wx0+(float64(yr.cr0[x1])/65535.0)*fx)*wy0 + ((float64(yr.cr1[x0])/65535.0)*wx0+(float64(yr.cr1[x1])/65535.0)*fx)*fy
					}
				}
			}
			y0 := (yv - off0) * sc0
			cb := (cbv - off1) * sc1
			cr := (crv - off2) * sc2
			red := y0 + kCr*cr
			blue := y0 + kCb*cb
			green := (y0 - kr*red - kb*blue) / invKg
			var r16, g16, b16 uint64
			if directSRGB {
				r16, g16, b16 = uint64(displayWord(red)), uint64(displayWord(green)), uint64(displayWord(blue))
			} else {
				rl := jxrCICPInverseTransfer(red, transfer, true)
				gl := jxrCICPInverseTransfer(green, transfer, true)
				bl := jxrCICPInverseTransfer(blue, transfer, true)
				r16 = uint64(displayLinearWord(m[0][0]*rl + m[0][1]*gl + m[0][2]*bl))
				g16 = uint64(displayLinearWord(m[1][0]*rl + m[1][1]*gl + m[1][2]*bl))
				b16 = uint64(displayLinearWord(m[2][0]*rl + m[2][1]*gl + m[2][2]*bl))
			}
			av := uint64(0xffff)
			if yr.aRow != nil {
				if is8 {
					av = uint64(byte(yr.aRow[si])) * 0x0101
				} else {
					av = uint64(yr.aRow[si])
				}
			}
			binary.BigEndian.PutUint64(dst[x*8:], r16<<48|g16<<32|b16<<16|av)
		}
	}
	return ctx.Err()
}

// jxrReadRGBUnsignedFullRow 将满采样无偏移八位或十六位无符号灰度、RGB或CMYK单行批量读取为设备域RGB浮点切片
// 入参: ctx 已规范化Context, raster 源图像, info 图像元数据, precision 分量位深, interleaved 是否交织存储, unpremultiply 是否解除预乘, row 行号, width 行宽, dst 目标浮点切片
// 返回: error 取消错误
func jxrReadRGBUnsignedFullRow(ctx context.Context, raster *Raster, info Info, precision uint8, interleaved, unpremultiply bool, row, width int, dst []float64) error {
	_ = dst[width*4-1]
	rowBase := row * width
	is8 := precision == 8
	needUnpremul := info.Premultiplied && (unpremultiply || info.ColorSpace == ColorCMYK || info.ColorSpace == ColorCMYKDirect)
	repremul := needUnpremul && !unpremultiply
	switch info.ColorSpace {
	case ColorGray:
		var g0, a0 []uint16
		step := 1
		if interleaved {
			if info.Alpha {
				step = 2
			}
			src := raster.native.values[rowBase*step : (rowBase+width)*step]
			g0 = src
			if info.Alpha {
				a0 = src[1:]
			}
		} else {
			g0 = raster.planes[0].values[rowBase : rowBase+width]
			if info.Alpha {
				a0 = raster.planes[1].values[rowBase : rowBase+width]
			}
		}
		last := (width - 1) * step
		_ = g0[last]
		if a0 != nil {
			_ = a0[last]
		}
		for start := 0; start < width; start += 1024 {
			if start > 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			end := min(start+1024, width)
			for x := start; x < end; x++ {
				si := x * step
				var v float64
				alpha := 1.0
				if is8 {
					v = jxrByteToFloat64[byte(g0[si])]
					if a0 != nil {
						alpha = jxrByteToFloat64[byte(a0[si])]
					}
				} else {
					v = float64(g0[si]) / 65535.0
					if a0 != nil {
						alpha = float64(a0[si]) / 65535.0
					}
				}
				if needUnpremul {
					if !(alpha > 0) {
						v = 0
					} else {
						v /= alpha
					}
				}
				di := x * 4
				dst[di], dst[di+1], dst[di+2], dst[di+3] = v, v, v, alpha
			}
		}
	case ColorRGB:
		r0, g0, b0, a0, step := jxrExtractRGBRowSlices(raster, interleaved, row, width)
		last := (width - 1) * step
		_ = r0[last]
		_ = g0[last]
		_ = b0[last]
		if a0 != nil {
			_ = a0[last]
		}
		for start := 0; start < width; start += 1024 {
			if start > 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			end := min(start+1024, width)
			if is8 && !needUnpremul && step == 1 {
				if a0 == nil {
					for x := start; x < end; x++ {
						di := x * 4
						dst[di], dst[di+1], dst[di+2], dst[di+3] = jxrByteToFloat64[byte(r0[x])], jxrByteToFloat64[byte(g0[x])], jxrByteToFloat64[byte(b0[x])], 1
					}
					continue
				}
				for x := start; x < end; x++ {
					di := x * 4
					dst[di], dst[di+1], dst[di+2], dst[di+3] = jxrByteToFloat64[byte(r0[x])], jxrByteToFloat64[byte(g0[x])], jxrByteToFloat64[byte(b0[x])], jxrByteToFloat64[byte(a0[x])]
				}
				continue
			}
			for x := start; x < end; x++ {
				si := x * step
				var rv, gv, bv float64
				alpha := 1.0
				if is8 {
					rv, gv, bv = jxrByteToFloat64[byte(r0[si])], jxrByteToFloat64[byte(g0[si])], jxrByteToFloat64[byte(b0[si])]
					if a0 != nil {
						alpha = jxrByteToFloat64[byte(a0[si])]
					}
				} else {
					rv, gv, bv = float64(r0[si])/65535.0, float64(g0[si])/65535.0, float64(b0[si])/65535.0
					if a0 != nil {
						alpha = float64(a0[si]) / 65535.0
					}
				}
				if needUnpremul {
					if !(alpha > 0) {
						rv, gv, bv = 0, 0, 0
					} else {
						rv, gv, bv = rv/alpha, gv/alpha, bv/alpha
					}
				}
				di := x * 4
				dst[di], dst[di+1], dst[di+2], dst[di+3] = rv, gv, bv, alpha
			}
		}
	default:
		var c0, m0, y0, k0, a0 []uint16
		step := 1
		if interleaved {
			step = 4
			if info.Alpha {
				step = 5
			}
			src := raster.native.values[rowBase*step : (rowBase+width)*step]
			c0, m0, y0, k0 = src, src[1:], src[2:], src[3:]
			if info.Alpha {
				a0 = src[4:]
			}
		} else {
			c0, m0, y0, k0 = raster.planes[0].values[rowBase:rowBase+width], raster.planes[1].values[rowBase:rowBase+width], raster.planes[2].values[rowBase:rowBase+width], raster.planes[3].values[rowBase:rowBase+width]
			if info.Alpha {
				a0 = raster.planes[4].values[rowBase : rowBase+width]
			}
		}
		last := (width - 1) * step
		_ = c0[last]
		_ = m0[last]
		_ = y0[last]
		_ = k0[last]
		if a0 != nil {
			_ = a0[last]
		}
		for start := 0; start < width; start += 1024 {
			if start > 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			end := min(start+1024, width)
			for x := start; x < end; x++ {
				si := x * step
				var cv, mv, yv, kv float64
				alpha := 1.0
				if is8 {
					cv, mv, yv, kv = jxrByteToFloat64[byte(c0[si])], jxrByteToFloat64[byte(m0[si])], jxrByteToFloat64[byte(y0[si])], jxrByteToFloat64[byte(k0[si])]
					if a0 != nil {
						alpha = jxrByteToFloat64[byte(a0[si])]
					}
				} else {
					cv, mv, yv, kv = float64(c0[si])/65535.0, float64(m0[si])/65535.0, float64(y0[si])/65535.0, float64(k0[si])/65535.0
					if a0 != nil {
						alpha = float64(a0[si]) / 65535.0
					}
				}
				di := x * 4
				if needUnpremul {
					if !(alpha > 0) {
						dst[di], dst[di+1], dst[di+2], dst[di+3] = 0, 0, 0, alpha
						continue
					}
					cv, mv, yv, kv = cv/alpha, mv/alpha, yv/alpha, kv/alpha
				}
				invK := 1 - kv
				rv, gv, bv := (1-cv)*invK, (1-mv)*invK, (1-yv)*invK
				if repremul {
					rv, gv, bv = rv*alpha, gv*alpha, bv*alpha
				}
				dst[di], dst[di+1], dst[di+2], dst[di+3] = rv, gv, bv, alpha
			}
		}
	}
	return ctx.Err()
}

// jxrReadRGBYCCRow 对八位或十六位无符号标准YCC单行执行色度上采样、矩阵融合与可选解预乘输出设备RGB浮点
// 入参: ctx 已规范化Context, raster 源图像, info 图像元数据, ycc YCC矩阵参数, precision 分量位深, interleaved 是否交织存储, filter 重采样策略, unpremultiply 是否解除预乘, row 行号, width,height 尺寸, taps 可选水平采样表, dst 目标浮点切片
// 返回: error 取消错误
func jxrReadRGBYCCRow(ctx context.Context, raster *Raster, info Info, ycc *jxrYCCDecoder, precision uint8, interleaved bool, filter ResampleFilter, unpremultiply bool, row, width, height int, taps []jxrAxisTap, dst []float64) error {
	_ = dst[width*4-1]
	yr := jxrPrepareYCCFastRow(raster, info, interleaved, filter, row, width, height, taps)
	off0, off1, off2 := ycc.offset[0], ycc.offset[1], ycc.offset[2]
	sc0, sc1, sc2 := ycc.scale[0], ycc.scale[1], ycc.scale[2]
	kr, kb := ycc.red, ycc.blue
	kCr, kCb, invKg := 2*(1-kr), 2*(1-kb), 1-kr-kb
	fy, wy0 := yr.fy, 1-yr.fy
	is8 := precision == 8
	premul := info.Premultiplied
	repremul := premul && !unpremultiply
	if is8 && !yr.directChroma && len(yr.taps) == width && !premul && yr.aRow == nil {
		yRow, cb0, cr0, rowTaps := yr.yRow[:width], yr.cb0, yr.cr0, yr.taps[:width]
		if yr.nearest {
			for start := 0; start < width; start += 1024 {
				if start > 0 {
					if err := ctx.Err(); err != nil {
						return err
					}
				}
				end := min(start+1024, width)
				for x := start; x < end; x++ {
					x0 := rowTaps[x].x0
					y0 := (jxrByteToFloat64[byte(yRow[x])] - off0) * sc0
					cb := (jxrByteToFloat64[byte(cb0[x0])] - off1) * sc1
					cr := (jxrByteToFloat64[byte(cr0[x0])] - off2) * sc2
					red := y0 + kCr*cr
					blue := y0 + kCb*cb
					green := (y0 - kr*red - kb*blue) / invKg
					di := x * 4
					dst[di], dst[di+1], dst[di+2], dst[di+3] = red, green, blue, 1
				}
			}
			return ctx.Err()
		}
		if fy == 0 {
			for start := 0; start < width; start += 1024 {
				if start > 0 {
					if err := ctx.Err(); err != nil {
						return err
					}
				}
				end := min(start+1024, width)
				for x := start; x < end; x++ {
					tap := rowTaps[x]
					cbv := jxrByteToFloat64[byte(cb0[tap.x0])]
					crv := jxrByteToFloat64[byte(cr0[tap.x0])]
					if tap.fx != 0 {
						wx0 := 1 - tap.fx
						cbv = cbv*wx0 + jxrByteToFloat64[byte(cb0[tap.x1])]*tap.fx
						crv = crv*wx0 + jxrByteToFloat64[byte(cr0[tap.x1])]*tap.fx
					}
					y0 := (jxrByteToFloat64[byte(yRow[x])] - off0) * sc0
					cb := (cbv - off1) * sc1
					cr := (crv - off2) * sc2
					red := y0 + kCr*cr
					blue := y0 + kCb*cb
					green := (y0 - kr*red - kb*blue) / invKg
					di := x * 4
					dst[di], dst[di+1], dst[di+2], dst[di+3] = red, green, blue, 1
				}
			}
			return ctx.Err()
		}
		cb1, cr1 := yr.cb1, yr.cr1
		for start := 0; start < width; start += 1024 {
			if start > 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			end := min(start+1024, width)
			for x := start; x < end; x++ {
				tap := rowTaps[x]
				var cbv, crv float64
				if tap.fx == 0 {
					cbv = jxrByteToFloat64[byte(cb0[tap.x0])]*wy0 + jxrByteToFloat64[byte(cb1[tap.x0])]*fy
					crv = jxrByteToFloat64[byte(cr0[tap.x0])]*wy0 + jxrByteToFloat64[byte(cr1[tap.x0])]*fy
				} else {
					wx0 := 1 - tap.fx
					cbv = (jxrByteToFloat64[byte(cb0[tap.x0])]*wx0+jxrByteToFloat64[byte(cb0[tap.x1])]*tap.fx)*wy0 + (jxrByteToFloat64[byte(cb1[tap.x0])]*wx0+jxrByteToFloat64[byte(cb1[tap.x1])]*tap.fx)*fy
					crv = (jxrByteToFloat64[byte(cr0[tap.x0])]*wx0+jxrByteToFloat64[byte(cr0[tap.x1])]*tap.fx)*wy0 + (jxrByteToFloat64[byte(cr1[tap.x0])]*wx0+jxrByteToFloat64[byte(cr1[tap.x1])]*tap.fx)*fy
				}
				y0 := (jxrByteToFloat64[byte(yRow[x])] - off0) * sc0
				cb := (cbv - off1) * sc1
				cr := (crv - off2) * sc2
				red := y0 + kCr*cr
				blue := y0 + kCb*cb
				green := (y0 - kr*red - kb*blue) / invKg
				di := x * 4
				dst[di], dst[di+1], dst[di+2], dst[di+3] = red, green, blue, 1
			}
		}
		return ctx.Err()
	}
	for start := 0; start < width; start += 1024 {
		if start > 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		end := min(start+1024, width)
		for x := start; x < end; x++ {
			si := x * yr.step
			var yv, cbv, crv float64
			alpha := 1.0
			if is8 {
				yv = jxrByteToFloat64[byte(yr.yRow[si])]
				if yr.aRow != nil {
					alpha = jxrByteToFloat64[byte(yr.aRow[si])]
				}
				if yr.directChroma {
					cbv = jxrByteToFloat64[byte(yr.cb0[si])]
					crv = jxrByteToFloat64[byte(yr.cr0[si])]
				} else {
					x0, x1, fx := jxrYCCChromaTap(&yr, x, width)
					if fx == 0 && fy == 0 {
						cbv = jxrByteToFloat64[byte(yr.cb0[x0])]
						crv = jxrByteToFloat64[byte(yr.cr0[x0])]
					} else if fy == 0 {
						wx0 := 1 - fx
						cbv = jxrByteToFloat64[byte(yr.cb0[x0])]*wx0 + jxrByteToFloat64[byte(yr.cb0[x1])]*fx
						crv = jxrByteToFloat64[byte(yr.cr0[x0])]*wx0 + jxrByteToFloat64[byte(yr.cr0[x1])]*fx
					} else if fx == 0 {
						cbv = jxrByteToFloat64[byte(yr.cb0[x0])]*wy0 + jxrByteToFloat64[byte(yr.cb1[x0])]*fy
						crv = jxrByteToFloat64[byte(yr.cr0[x0])]*wy0 + jxrByteToFloat64[byte(yr.cr1[x0])]*fy
					} else {
						wx0 := 1 - fx
						cbv = (jxrByteToFloat64[byte(yr.cb0[x0])]*wx0+jxrByteToFloat64[byte(yr.cb0[x1])]*fx)*wy0 + (jxrByteToFloat64[byte(yr.cb1[x0])]*wx0+jxrByteToFloat64[byte(yr.cb1[x1])]*fx)*fy
						crv = (jxrByteToFloat64[byte(yr.cr0[x0])]*wx0+jxrByteToFloat64[byte(yr.cr0[x1])]*fx)*wy0 + (jxrByteToFloat64[byte(yr.cr1[x0])]*wx0+jxrByteToFloat64[byte(yr.cr1[x1])]*fx)*fy
					}
				}
			} else {
				yv = float64(yr.yRow[si]) / 65535.0
				if yr.aRow != nil {
					alpha = float64(yr.aRow[si]) / 65535.0
				}
				if yr.directChroma {
					cbv = float64(yr.cb0[si]) / 65535.0
					crv = float64(yr.cr0[si]) / 65535.0
				} else {
					x0, x1, fx := jxrYCCChromaTap(&yr, x, width)
					if fx == 0 && fy == 0 {
						cbv = float64(yr.cb0[x0]) / 65535.0
						crv = float64(yr.cr0[x0]) / 65535.0
					} else if fy == 0 {
						wx0 := 1 - fx
						cbv = (float64(yr.cb0[x0])/65535.0)*wx0 + (float64(yr.cb0[x1])/65535.0)*fx
						crv = (float64(yr.cr0[x0])/65535.0)*wx0 + (float64(yr.cr0[x1])/65535.0)*fx
					} else if fx == 0 {
						cbv = (float64(yr.cb0[x0])/65535.0)*wy0 + (float64(yr.cb1[x0])/65535.0)*fy
						crv = (float64(yr.cr0[x0])/65535.0)*wy0 + (float64(yr.cr1[x0])/65535.0)*fy
					} else {
						wx0 := 1 - fx
						cbv = ((float64(yr.cb0[x0])/65535.0)*wx0+(float64(yr.cb0[x1])/65535.0)*fx)*wy0 + ((float64(yr.cb1[x0])/65535.0)*wx0+(float64(yr.cb1[x1])/65535.0)*fx)*fy
						crv = ((float64(yr.cr0[x0])/65535.0)*wx0+(float64(yr.cr0[x1])/65535.0)*fx)*wy0 + ((float64(yr.cr1[x0])/65535.0)*wx0+(float64(yr.cr1[x1])/65535.0)*fx)*fy
					}
				}
			}
			di := x * 4
			if premul {
				if !(alpha > 0) {
					dst[di], dst[di+1], dst[di+2], dst[di+3] = 0, 0, 0, alpha
					continue
				}
				yv, cbv, crv = yv/alpha, cbv/alpha, crv/alpha
			}
			y0 := (yv - off0) * sc0
			cb := (cbv - off1) * sc1
			cr := (crv - off2) * sc2
			red := y0 + kCr*cr
			blue := y0 + kCb*cb
			green := (y0 - kr*red - kb*blue) / invKg
			if repremul {
				red, green, blue = red*alpha, green*alpha, blue*alpha
			}
			dst[di], dst[di+1], dst[di+2], dst[di+3] = red, green, blue, alpha
		}
	}
	return ctx.Err()
}

// jxrReadLinearUnsignedFullRow 将满采样无偏移八位或十六位无符号灰度、RGB或CMYK单行批量读取为D65线性scRGB浮点切片
// 入参: ctx 已规范化Context, raster 源图像, info 图像元数据, precision 分量位深, interleaved 是否交织存储, srcLinear 源是否线性光, unpremultiply 是否解除预乘, row 行号, width 行宽, dst 目标线性浮点切片
// 返回: error 取消错误
func jxrReadLinearUnsignedFullRow(ctx context.Context, raster *Raster, info Info, precision uint8, interleaved, srcLinear, unpremultiply bool, row, width int, dst []float64) error {
	_ = dst[width*4-1]
	rowBase := row * width
	is8 := precision == 8
	premul := info.Premultiplied
	repremul := premul && !unpremultiply
	switch info.ColorSpace {
	case ColorGray:
		var g0, a0 []uint16
		step := 1
		if interleaved {
			if info.Alpha {
				step = 2
			}
			src := raster.native.values[rowBase*step : (rowBase+width)*step]
			g0 = src
			if info.Alpha {
				a0 = src[1:]
			}
		} else {
			g0 = raster.planes[0].values[rowBase : rowBase+width]
			if info.Alpha {
				a0 = raster.planes[1].values[rowBase : rowBase+width]
			}
		}
		last := (width - 1) * step
		_ = g0[last]
		if a0 != nil {
			_ = a0[last]
		}
		for start := 0; start < width; start += 1024 {
			if start > 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			end := min(start+1024, width)
			if is8 && !premul {
				table := &jxrSRGB8ToLinear
				if srcLinear {
					table = &jxrByteToFloat64
				}
				if a0 == nil {
					for x := start; x < end; x++ {
						v := table[byte(g0[x*step])]
						di := x * 4
						dst[di], dst[di+1], dst[di+2], dst[di+3] = v, v, v, 1
					}
					continue
				}
				for x := start; x < end; x++ {
					si := x * step
					v := table[byte(g0[si])]
					di := x * 4
					dst[di], dst[di+1], dst[di+2], dst[di+3] = v, v, v, jxrByteToFloat64[byte(a0[si])]
				}
				continue
			}
			for x := start; x < end; x++ {
				si := x * step
				var v float64
				alpha := 1.0
				if is8 {
					v = jxrByteToFloat64[byte(g0[si])]
					if a0 != nil {
						alpha = jxrByteToFloat64[byte(a0[si])]
					}
				} else {
					v = float64(g0[si]) / 65535.0
					if a0 != nil {
						alpha = float64(a0[si]) / 65535.0
					}
				}
				di := x * 4
				if srcLinear {
					if premul && unpremultiply {
						if !(alpha > 0) {
							dst[di], dst[di+1], dst[di+2], dst[di+3] = 0, 0, 0, alpha
							continue
						}
						v /= alpha
					}
					dst[di], dst[di+1], dst[di+2], dst[di+3] = v, v, v, alpha
					continue
				}
				if premul {
					if !(alpha > 0) {
						dst[di], dst[di+1], dst[di+2], dst[di+3] = 0, 0, 0, alpha
						continue
					}
					v /= alpha
				}
				v = jxrCICPInverseTransfer(v, 13, true)
				if repremul {
					v *= alpha
				}
				dst[di], dst[di+1], dst[di+2], dst[di+3] = v, v, v, alpha
			}
		}
	case ColorRGB:
		r0, g0, b0, a0, step := jxrExtractRGBRowSlices(raster, interleaved, row, width)
		last := (width - 1) * step
		_ = r0[last]
		_ = g0[last]
		_ = b0[last]
		if a0 != nil {
			_ = a0[last]
		}
		for start := 0; start < width; start += 1024 {
			if start > 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			end := min(start+1024, width)
			if is8 && !premul {
				table := &jxrSRGB8ToLinear
				if srcLinear {
					table = &jxrByteToFloat64
				}
				if step == 1 {
					if a0 == nil {
						for x := start; x < end; x++ {
							di := x * 4
							dst[di], dst[di+1], dst[di+2], dst[di+3] = table[byte(r0[x])], table[byte(g0[x])], table[byte(b0[x])], 1
						}
						continue
					}
					for x := start; x < end; x++ {
						di := x * 4
						dst[di], dst[di+1], dst[di+2], dst[di+3] = table[byte(r0[x])], table[byte(g0[x])], table[byte(b0[x])], jxrByteToFloat64[byte(a0[x])]
					}
					continue
				}
				if a0 == nil {
					for x := start; x < end; x++ {
						si, di := x*step, x*4
						dst[di], dst[di+1], dst[di+2], dst[di+3] = table[byte(r0[si])], table[byte(g0[si])], table[byte(b0[si])], 1
					}
					continue
				}
				for x := start; x < end; x++ {
					si, di := x*step, x*4
					dst[di], dst[di+1], dst[di+2], dst[di+3] = table[byte(r0[si])], table[byte(g0[si])], table[byte(b0[si])], jxrByteToFloat64[byte(a0[si])]
				}
				continue
			}
			for x := start; x < end; x++ {
				si := x * step
				var rv, gv, bv float64
				alpha := 1.0
				if is8 {
					rv, gv, bv = jxrByteToFloat64[byte(r0[si])], jxrByteToFloat64[byte(g0[si])], jxrByteToFloat64[byte(b0[si])]
					if a0 != nil {
						alpha = jxrByteToFloat64[byte(a0[si])]
					}
				} else {
					rv, gv, bv = float64(r0[si])/65535.0, float64(g0[si])/65535.0, float64(b0[si])/65535.0
					if a0 != nil {
						alpha = float64(a0[si]) / 65535.0
					}
				}
				di := x * 4
				if srcLinear {
					if premul && unpremultiply {
						if !(alpha > 0) {
							dst[di], dst[di+1], dst[di+2], dst[di+3] = 0, 0, 0, alpha
							continue
						}
						rv, gv, bv = rv/alpha, gv/alpha, bv/alpha
					}
					dst[di], dst[di+1], dst[di+2], dst[di+3] = rv, gv, bv, alpha
					continue
				}
				if premul {
					if !(alpha > 0) {
						dst[di], dst[di+1], dst[di+2], dst[di+3] = 0, 0, 0, alpha
						continue
					}
					rv, gv, bv = rv/alpha, gv/alpha, bv/alpha
				}
				rv = jxrCICPInverseTransfer(rv, 13, true)
				gv = jxrCICPInverseTransfer(gv, 13, true)
				bv = jxrCICPInverseTransfer(bv, 13, true)
				if repremul {
					rv, gv, bv = rv*alpha, gv*alpha, bv*alpha
				}
				dst[di], dst[di+1], dst[di+2], dst[di+3] = rv, gv, bv, alpha
			}
		}
	default:
		var c0, m0, y0, k0, a0 []uint16
		step := 1
		if interleaved {
			step = 4
			if info.Alpha {
				step = 5
			}
			src := raster.native.values[rowBase*step : (rowBase+width)*step]
			c0, m0, y0, k0 = src, src[1:], src[2:], src[3:]
			if info.Alpha {
				a0 = src[4:]
			}
		} else {
			c0, m0, y0, k0 = raster.planes[0].values[rowBase:rowBase+width], raster.planes[1].values[rowBase:rowBase+width], raster.planes[2].values[rowBase:rowBase+width], raster.planes[3].values[rowBase:rowBase+width]
			if info.Alpha {
				a0 = raster.planes[4].values[rowBase : rowBase+width]
			}
		}
		last := (width - 1) * step
		_ = c0[last]
		_ = m0[last]
		_ = y0[last]
		_ = k0[last]
		if a0 != nil {
			_ = a0[last]
		}
		for start := 0; start < width; start += 1024 {
			if start > 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			end := min(start+1024, width)
			for x := start; x < end; x++ {
				si := x * step
				var cv, mv, yv, kv float64
				alpha := 1.0
				if is8 {
					cv, mv, yv, kv = jxrByteToFloat64[byte(c0[si])], jxrByteToFloat64[byte(m0[si])], jxrByteToFloat64[byte(y0[si])], jxrByteToFloat64[byte(k0[si])]
					if a0 != nil {
						alpha = jxrByteToFloat64[byte(a0[si])]
					}
				} else {
					cv, mv, yv, kv = float64(c0[si])/65535.0, float64(m0[si])/65535.0, float64(y0[si])/65535.0, float64(k0[si])/65535.0
					if a0 != nil {
						alpha = float64(a0[si]) / 65535.0
					}
				}
				di := x * 4
				if premul {
					if !(alpha > 0) {
						dst[di], dst[di+1], dst[di+2], dst[di+3] = 0, 0, 0, alpha
						continue
					}
					cv, mv, yv, kv = cv/alpha, mv/alpha, yv/alpha, kv/alpha
				}
				invK := 1 - kv
				rv := jxrCICPInverseTransfer((1-cv)*invK, 13, true)
				gv := jxrCICPInverseTransfer((1-mv)*invK, 13, true)
				bv := jxrCICPInverseTransfer((1-yv)*invK, 13, true)
				if repremul {
					rv, gv, bv = rv*alpha, gv*alpha, bv*alpha
				}
				dst[di], dst[di+1], dst[di+2], dst[di+3] = rv, gv, bv, alpha
			}
		}
	}
	return ctx.Err()
}

// jxrReadLinearYCCRow 对八位或十六位无符号标准SDR YCC单行执行色度上采样、矩阵融合、逆传递及基色矩阵线性化输出
// 入参: ctx 已规范化Context, raster 源图像, info 图像元数据, display CICP显示参数, precision 分量位深, interleaved 是否交织存储, filter 重采样策略, unpremultiply 是否解除预乘, row 行号, width,height 尺寸, taps 可选水平采样表, dst 目标线性浮点切片
// 返回: error 取消错误
func jxrReadLinearYCCRow(ctx context.Context, raster *Raster, info Info, display *jxrCICPColorDisplay, precision uint8, interleaved bool, filter ResampleFilter, unpremultiply bool, row, width, height int, taps []jxrAxisTap, dst []float64) error {
	_ = dst[width*4-1]
	yr := jxrPrepareYCCFastRow(raster, info, interleaved, filter, row, width, height, taps)
	off0, off1, off2 := display.offset[0], display.offset[1], display.offset[2]
	sc0, sc1, sc2 := display.scale[0], display.scale[1], display.scale[2]
	kr, kb := display.red, display.blue
	kCr, kCb, invKg := 2*(1-kr), 2*(1-kb), 1-kr-kb
	transfer := display.transfer
	if transfer == jxrCICPDirectSRGB {
		transfer = 13
	}
	m := display.linearMatrix
	isIdent := m == [3][3]float64{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}
	fy, wy0 := yr.fy, 1-yr.fy
	is8 := precision == 8
	premul := info.Premultiplied
	repremul := premul && !unpremultiply
	if is8 && !yr.directChroma && len(yr.taps) == width && !premul && yr.aRow == nil && isIdent {
		yRow, cb0, cr0, rowTaps := yr.yRow[:width], yr.cb0, yr.cr0, yr.taps[:width]
		if yr.nearest {
			for start := 0; start < width; start += 1024 {
				if start > 0 {
					if err := ctx.Err(); err != nil {
						return err
					}
				}
				end := min(start+1024, width)
				for x := start; x < end; x++ {
					x0 := rowTaps[x].x0
					y0 := (jxrByteToFloat64[byte(yRow[x])] - off0) * sc0
					cb := (jxrByteToFloat64[byte(cb0[x0])] - off1) * sc1
					cr := (jxrByteToFloat64[byte(cr0[x0])] - off2) * sc2
					red := y0 + kCr*cr
					blue := y0 + kCb*cb
					green := (y0 - kr*red - kb*blue) / invKg
					di := x * 4
					dst[di] = jxrCICPInverseTransfer(red, transfer, true)
					dst[di+1] = jxrCICPInverseTransfer(green, transfer, true)
					dst[di+2] = jxrCICPInverseTransfer(blue, transfer, true)
					dst[di+3] = 1
				}
			}
			return ctx.Err()
		}
		if fy == 0 {
			for start := 0; start < width; start += 1024 {
				if start > 0 {
					if err := ctx.Err(); err != nil {
						return err
					}
				}
				end := min(start+1024, width)
				for x := start; x < end; x++ {
					tap := rowTaps[x]
					cbv := jxrByteToFloat64[byte(cb0[tap.x0])]
					crv := jxrByteToFloat64[byte(cr0[tap.x0])]
					if tap.fx != 0 {
						wx0 := 1 - tap.fx
						cbv = cbv*wx0 + jxrByteToFloat64[byte(cb0[tap.x1])]*tap.fx
						crv = crv*wx0 + jxrByteToFloat64[byte(cr0[tap.x1])]*tap.fx
					}
					y0 := (jxrByteToFloat64[byte(yRow[x])] - off0) * sc0
					cb := (cbv - off1) * sc1
					cr := (crv - off2) * sc2
					red := y0 + kCr*cr
					blue := y0 + kCb*cb
					green := (y0 - kr*red - kb*blue) / invKg
					di := x * 4
					dst[di] = jxrCICPInverseTransfer(red, transfer, true)
					dst[di+1] = jxrCICPInverseTransfer(green, transfer, true)
					dst[di+2] = jxrCICPInverseTransfer(blue, transfer, true)
					dst[di+3] = 1
				}
			}
			return ctx.Err()
		}
		cb1, cr1 := yr.cb1, yr.cr1
		for start := 0; start < width; start += 1024 {
			if start > 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			end := min(start+1024, width)
			for x := start; x < end; x++ {
				tap := rowTaps[x]
				var cbv, crv float64
				if tap.fx == 0 {
					cbv = jxrByteToFloat64[byte(cb0[tap.x0])]*wy0 + jxrByteToFloat64[byte(cb1[tap.x0])]*fy
					crv = jxrByteToFloat64[byte(cr0[tap.x0])]*wy0 + jxrByteToFloat64[byte(cr1[tap.x0])]*fy
				} else {
					wx0 := 1 - tap.fx
					cbv = (jxrByteToFloat64[byte(cb0[tap.x0])]*wx0+jxrByteToFloat64[byte(cb0[tap.x1])]*tap.fx)*wy0 + (jxrByteToFloat64[byte(cb1[tap.x0])]*wx0+jxrByteToFloat64[byte(cb1[tap.x1])]*tap.fx)*fy
					crv = (jxrByteToFloat64[byte(cr0[tap.x0])]*wx0+jxrByteToFloat64[byte(cr0[tap.x1])]*tap.fx)*wy0 + (jxrByteToFloat64[byte(cr1[tap.x0])]*wx0+jxrByteToFloat64[byte(cr1[tap.x1])]*tap.fx)*fy
				}
				y0 := (jxrByteToFloat64[byte(yRow[x])] - off0) * sc0
				cb := (cbv - off1) * sc1
				cr := (crv - off2) * sc2
				red := y0 + kCr*cr
				blue := y0 + kCb*cb
				green := (y0 - kr*red - kb*blue) / invKg
				di := x * 4
				dst[di] = jxrCICPInverseTransfer(red, transfer, true)
				dst[di+1] = jxrCICPInverseTransfer(green, transfer, true)
				dst[di+2] = jxrCICPInverseTransfer(blue, transfer, true)
				dst[di+3] = 1
			}
		}
		return ctx.Err()
	}
	for start := 0; start < width; start += 1024 {
		if start > 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		end := min(start+1024, width)
		for x := start; x < end; x++ {
			si := x * yr.step
			var yv, cbv, crv float64
			alpha := 1.0
			if is8 {
				yv = jxrByteToFloat64[byte(yr.yRow[si])]
				if yr.aRow != nil {
					alpha = jxrByteToFloat64[byte(yr.aRow[si])]
				}
				if yr.directChroma {
					cbv = jxrByteToFloat64[byte(yr.cb0[si])]
					crv = jxrByteToFloat64[byte(yr.cr0[si])]
				} else {
					x0, x1, fx := jxrYCCChromaTap(&yr, x, width)
					if fx == 0 && fy == 0 {
						cbv = jxrByteToFloat64[byte(yr.cb0[x0])]
						crv = jxrByteToFloat64[byte(yr.cr0[x0])]
					} else if fy == 0 {
						wx0 := 1 - fx
						cbv = jxrByteToFloat64[byte(yr.cb0[x0])]*wx0 + jxrByteToFloat64[byte(yr.cb0[x1])]*fx
						crv = jxrByteToFloat64[byte(yr.cr0[x0])]*wx0 + jxrByteToFloat64[byte(yr.cr0[x1])]*fx
					} else if fx == 0 {
						cbv = jxrByteToFloat64[byte(yr.cb0[x0])]*wy0 + jxrByteToFloat64[byte(yr.cb1[x0])]*fy
						crv = jxrByteToFloat64[byte(yr.cr0[x0])]*wy0 + jxrByteToFloat64[byte(yr.cr1[x0])]*fy
					} else {
						wx0 := 1 - fx
						cbv = (jxrByteToFloat64[byte(yr.cb0[x0])]*wx0+jxrByteToFloat64[byte(yr.cb0[x1])]*fx)*wy0 + (jxrByteToFloat64[byte(yr.cb1[x0])]*wx0+jxrByteToFloat64[byte(yr.cb1[x1])]*fx)*fy
						crv = (jxrByteToFloat64[byte(yr.cr0[x0])]*wx0+jxrByteToFloat64[byte(yr.cr0[x1])]*fx)*wy0 + (jxrByteToFloat64[byte(yr.cr1[x0])]*wx0+jxrByteToFloat64[byte(yr.cr1[x1])]*fx)*fy
					}
				}
			} else {
				yv = float64(yr.yRow[si]) / 65535.0
				if yr.aRow != nil {
					alpha = float64(yr.aRow[si]) / 65535.0
				}
				if yr.directChroma {
					cbv = float64(yr.cb0[si]) / 65535.0
					crv = float64(yr.cr0[si]) / 65535.0
				} else {
					x0, x1, fx := jxrYCCChromaTap(&yr, x, width)
					if fx == 0 && fy == 0 {
						cbv = float64(yr.cb0[x0]) / 65535.0
						crv = float64(yr.cr0[x0]) / 65535.0
					} else if fy == 0 {
						wx0 := 1 - fx
						cbv = (float64(yr.cb0[x0])/65535.0)*wx0 + (float64(yr.cb0[x1])/65535.0)*fx
						crv = (float64(yr.cr0[x0])/65535.0)*wx0 + (float64(yr.cr0[x1])/65535.0)*fx
					} else if fx == 0 {
						cbv = (float64(yr.cb0[x0])/65535.0)*wy0 + (float64(yr.cb1[x0])/65535.0)*fy
						crv = (float64(yr.cr0[x0])/65535.0)*wy0 + (float64(yr.cr1[x0])/65535.0)*fy
					} else {
						wx0 := 1 - fx
						cbv = ((float64(yr.cb0[x0])/65535.0)*wx0+(float64(yr.cb0[x1])/65535.0)*fx)*wy0 + ((float64(yr.cb1[x0])/65535.0)*wx0+(float64(yr.cb1[x1])/65535.0)*fx)*fy
						crv = ((float64(yr.cr0[x0])/65535.0)*wx0+(float64(yr.cr0[x1])/65535.0)*fx)*wy0 + ((float64(yr.cr1[x0])/65535.0)*wx0+(float64(yr.cr1[x1])/65535.0)*fx)*fy
					}
				}
			}
			di := x * 4
			if premul {
				if !(alpha > 0) {
					dst[di], dst[di+1], dst[di+2], dst[di+3] = 0, 0, 0, alpha
					continue
				}
				yv, cbv, crv = yv/alpha, cbv/alpha, crv/alpha
			}
			y0 := (yv - off0) * sc0
			cb := (cbv - off1) * sc1
			cr := (crv - off2) * sc2
			red := y0 + kCr*cr
			blue := y0 + kCb*cb
			green := (y0 - kr*red - kb*blue) / invKg
			rl := jxrCICPInverseTransfer(red, transfer, true)
			gl := jxrCICPInverseTransfer(green, transfer, true)
			bl := jxrCICPInverseTransfer(blue, transfer, true)
			var o0, o1, o2 float64
			if isIdent {
				o0, o1, o2 = rl, gl, bl
			} else {
				o0 = m[0][0]*rl + m[0][1]*gl + m[0][2]*bl
				o1 = m[1][0]*rl + m[1][1]*gl + m[1][2]*bl
				o2 = m[2][0]*rl + m[2][1]*gl + m[2][2]*bl
			}
			if repremul {
				o0, o1, o2 = o0*alpha, o1*alpha, o2*alpha
			}
			dst[di], dst[di+1], dst[di+2], dst[di+3] = o0, o1, o2, alpha
		}
	}
	return ctx.Err()
}

// colorClamp 将显示或透明度分量安全裁剪到单位闭区间并将NaN归一化为零
// 入参: value 待裁剪数值
// 返回: float64 单位闭区间数值
func colorClamp(value float64) float64 {
	if !(value > 0) {
		return 0
	}
	if value > 1 {
		return 1
	}
	return value
}

// jxrWriteDirect8Row 将全分辨率无符号八位单行重建样本融合打包写入Gray、RGBA或NRGBA行缓冲
// 入参: ctx Context, hColor 输出颜色枚举, target 目标八位格式常量, data 主平面系数切片, vStride 宏块步长, rowBase 当前行基址, left 左裁剪偏移, w 输出行宽, off, round, high 缩放参数, scale 右移位, hasAlpha 是否含透明度, alignedAlpha 透明度列相位是否与主平面按8对齐, aData 透明度系数切片, aStride 透明度宏块步长, aRowBase 透明度行基址, aLeft 透明度左偏移, aOff, aRound, aHigh 透明度缩放参数, aScale 透明度右移位, pixRow 目标图像行切片
// 返回: error 三十二位系数范围或取消错误
func jxrWriteDirect8Row(ctx context.Context, hColor, target uint8, data []int32, vStride, rowBase, left, w int, off, round, high int64, scale uint8, hasAlpha, alignedAlpha bool, aData []int32, aStride, aRowBase, aLeft int, aOff, aRound, aHigh int64, aScale uint8, pixRow []byte) error {
	offRound32, aOffRound32 := int32(off+round), int32(aOff+aRound)
	if target == jxrDisplayTargetGray8 {
		for start := 0; start < w; start += 1024 {
			if start > 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			end := min(start+1024, w)
			n := end - start
			dst := pixRow[start:end]
			_ = dst[n-1]
			xBase := start + left
			i := 0
			for ; i < n && (xBase+i)&3 != 0; i++ {
				sx := xBase + i
				y0 := int64(data[rowBase+(sx>>4)*vStride+(sx&12)<<2+(sx&3)]) + off
				if (uint64(y0)+jxrInt32Bias)>>32 != 0 {
					return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
				}
				dst[i] = byte(min(high, max(0, (y0+round)>>scale)))
			}
			for i+4 <= n {
				sx := xBase + i
				idx := rowBase + (sx>>4)*vStride + (sx&12)<<2
				if sx&7 == 0 && i+8 <= n && jxrPackGray8(data[idx:], dst[i:i+8], offRound32, scale) {
					i += 8
					continue
				}
				if jxrPackGray4(data[idx:idx+4], dst[i:i+4], offRound32, scale) {
					i += 4
					continue
				}
				s := data[idx : idx+4]
				for k := range 4 {
					y0 := int64(s[k]) + off
					if (uint64(y0)+jxrInt32Bias)>>32 != 0 {
						return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
					}
					dst[i+k] = byte(min(high, max(0, (y0+round)>>scale)))
				}
				i += 4
			}
			for ; i < n; i++ {
				sx := xBase + i
				y0 := int64(data[rowBase+(sx>>4)*vStride+(sx&12)<<2+(sx&3)]) + off
				if (uint64(y0)+jxrInt32Bias)>>32 != 0 {
					return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
				}
				dst[i] = byte(min(high, max(0, (y0+round)>>scale)))
			}
		}
		return ctx.Err()
	}
	for start := 0; start < w; start += 1024 {
		if start > 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		end := min(start+1024, w)
		n := end - start
		dst := pixRow[start*4 : end*4]
		_ = dst[n*4-1]
		xBase := start + left
		if hColor == 7 {
			if alignedAlpha {
				axBase := start + aLeft
				i := 0
				for ; i < n && (xBase+i)&3 != 0; i++ {
					sx, ax := xBase+i, axBase+i
					idx := rowBase + (sx>>4)*vStride + (sx&12)<<2 + (sx & 3)
					v0, v1, v2 := int64(data[idx]), int64(data[idx+256]), int64(data[idx+512])
					t := -v1
					g := v0 - (t >> 1)
					r := t + g - ((v2 + 1) >> 1)
					b := v2 + r
					r0, g0, b0 := r+off, g+off, b+off
					av := int64(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)]) + aOff
					ov := (uint64(t) + jxrInt32Bias) | (uint64(g) + jxrInt32Bias) | (uint64(r) + jxrInt32Bias) | (uint64(b) + jxrInt32Bias) | (uint64(r0) + jxrInt32Bias) | (uint64(g0) + jxrInt32Bias) | (uint64(b0) + jxrInt32Bias) | (uint64(av) + jxrInt32Bias)
					if ov>>32 != 0 {
						return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
					}
					di := i * 4
					dst[di], dst[di+1], dst[di+2], dst[di+3] = byte(min(high, max(0, (r0+round)>>scale))), byte(min(high, max(0, (g0+round)>>scale))), byte(min(high, max(0, (b0+round)>>scale))), byte(min(aHigh, max(0, (av+aRound)>>aScale)))
				}
				for i+4 <= n {
					sx, ax := xBase+i, axBase+i
					idx := rowBase + (sx>>4)*vStride + (sx&12)<<2
					aIdx := aRowBase + (ax>>4)*aStride + (ax&12)<<2
					if sx&7 == 0 && i+8 <= n && jxrPackRGBA8(data[idx:], aData[aIdx:], dst[i*4:i*4+32], offRound32, aOffRound32, scale, aScale) {
						i += 8
						continue
					}
					if jxrPackRGBA4(data[idx:idx+4], data[idx+256:idx+260], data[idx+512:idx+516], aData[aIdx:aIdx+4], dst[i*4:i*4+16], offRound32, aOffRound32, scale, aScale) {
						i += 4
						continue
					}
					s0, s1, s2, sa := data[idx:idx+4], data[idx+256:idx+260], data[idx+512:idx+516], aData[aIdx:aIdx+4]
					var ov uint64
					for k := range 4 {
						v0, v1, v2 := int64(s0[k]), int64(s1[k]), int64(s2[k])
						t := -v1
						g := v0 - (t >> 1)
						r := t + g - ((v2 + 1) >> 1)
						b := v2 + r
						r0, g0, b0 := r+off, g+off, b+off
						av := int64(sa[k]) + aOff
						ov |= (uint64(t) + jxrInt32Bias) | (uint64(g) + jxrInt32Bias) | (uint64(r) + jxrInt32Bias) | (uint64(b) + jxrInt32Bias) | (uint64(r0) + jxrInt32Bias) | (uint64(g0) + jxrInt32Bias) | (uint64(b0) + jxrInt32Bias) | (uint64(av) + jxrInt32Bias)
						di := (i + k) * 4
						dst[di], dst[di+1], dst[di+2], dst[di+3] = byte(min(high, max(0, (r0+round)>>scale))), byte(min(high, max(0, (g0+round)>>scale))), byte(min(high, max(0, (b0+round)>>scale))), byte(min(aHigh, max(0, (av+aRound)>>aScale)))
					}
					if ov>>32 != 0 {
						return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
					}
					i += 4
				}
				for ; i < n; i++ {
					sx, ax := xBase+i, axBase+i
					idx := rowBase + (sx>>4)*vStride + (sx&12)<<2 + (sx & 3)
					v0, v1, v2 := int64(data[idx]), int64(data[idx+256]), int64(data[idx+512])
					t := -v1
					g := v0 - (t >> 1)
					r := t + g - ((v2 + 1) >> 1)
					b := v2 + r
					r0, g0, b0 := r+off, g+off, b+off
					av := int64(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)]) + aOff
					ov := (uint64(t) + jxrInt32Bias) | (uint64(g) + jxrInt32Bias) | (uint64(r) + jxrInt32Bias) | (uint64(b) + jxrInt32Bias) | (uint64(r0) + jxrInt32Bias) | (uint64(g0) + jxrInt32Bias) | (uint64(b0) + jxrInt32Bias) | (uint64(av) + jxrInt32Bias)
					if ov>>32 != 0 {
						return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
					}
					di := i * 4
					dst[di], dst[di+1], dst[di+2], dst[di+3] = byte(min(high, max(0, (r0+round)>>scale))), byte(min(high, max(0, (g0+round)>>scale))), byte(min(high, max(0, (b0+round)>>scale))), byte(min(aHigh, max(0, (av+aRound)>>aScale)))
				}
				continue
			}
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
				di := i * 4
				dst[di], dst[di+1], dst[di+2], dst[di+3] = byte(min(high, max(0, (r0+round)>>scale))), byte(min(high, max(0, (g0+round)>>scale))), byte(min(high, max(0, (b0+round)>>scale))), 0xff
			}
			for i+4 <= n {
				sx := xBase + i
				idx := rowBase + (sx>>4)*vStride + (sx&12)<<2
				if sx&7 == 0 && i+8 <= n && jxrPackRGB8(data[idx:], dst[i*4:i*4+32], offRound32, scale) {
					i += 8
					continue
				}
				if jxrPackRGB4(data[idx:idx+4], data[idx+256:idx+260], data[idx+512:idx+516], dst[i*4:i*4+16], offRound32, scale) {
					i += 4
					continue
				}
				s0, s1, s2 := data[idx:idx+4], data[idx+256:idx+260], data[idx+512:idx+516]
				var ov uint64
				for k := range 4 {
					v0, v1, v2 := int64(s0[k]), int64(s1[k]), int64(s2[k])
					t := -v1
					g := v0 - (t >> 1)
					r := t + g - ((v2 + 1) >> 1)
					b := v2 + r
					r0, g0, b0 := r+off, g+off, b+off
					ov |= (uint64(t) + jxrInt32Bias) | (uint64(g) + jxrInt32Bias) | (uint64(r) + jxrInt32Bias) | (uint64(b) + jxrInt32Bias) | (uint64(r0) + jxrInt32Bias) | (uint64(g0) + jxrInt32Bias) | (uint64(b0) + jxrInt32Bias)
					di := (i + k) * 4
					dst[di], dst[di+1], dst[di+2], dst[di+3] = byte(min(high, max(0, (r0+round)>>scale))), byte(min(high, max(0, (g0+round)>>scale))), byte(min(high, max(0, (b0+round)>>scale))), 0xff
				}
				if ov>>32 != 0 {
					return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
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
				di := i * 4
				dst[di], dst[di+1], dst[di+2], dst[di+3] = byte(min(high, max(0, (r0+round)>>scale))), byte(min(high, max(0, (g0+round)>>scale))), byte(min(high, max(0, (b0+round)>>scale))), 0xff
			}
		} else {
			i := 0
			for ; i < n && (xBase+i)&3 != 0; i++ {
				sx := xBase + i
				y0 := int64(data[rowBase+(sx>>4)*vStride+(sx&12)<<2+(sx&3)]) + off
				if (uint64(y0)+jxrInt32Bias)>>32 != 0 {
					return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
				}
				g := byte(min(high, max(0, (y0+round)>>scale)))
				di := i * 4
				dst[di], dst[di+1], dst[di+2], dst[di+3] = g, g, g, 0xff
			}
			for ; i+4 <= n; i += 4 {
				sx := xBase + i
				idx := rowBase + (sx>>4)*vStride + (sx&12)<<2
				s := data[idx : idx+4]
				a0, a1, a2, a3 := s[0], s[1], s[2], s[3]
				if ((uint32(a0) + jxrSafePixelInt32Limit) | (uint32(a1) + jxrSafePixelInt32Limit) | (uint32(a2) + jxrSafePixelInt32Limit) | (uint32(a3) + jxrSafePixelInt32Limit)) < jxrSafePixelInt32Limit<<1 {
					g0 := byte(min(255, max(0, (a0+offRound32)>>scale)))
					g1 := byte(min(255, max(0, (a1+offRound32)>>scale)))
					g2 := byte(min(255, max(0, (a2+offRound32)>>scale)))
					g3 := byte(min(255, max(0, (a3+offRound32)>>scale)))
					d := dst[i*4 : i*4+16]
					d[0], d[1], d[2], d[3] = g0, g0, g0, 0xff
					d[4], d[5], d[6], d[7] = g1, g1, g1, 0xff
					d[8], d[9], d[10], d[11] = g2, g2, g2, 0xff
					d[12], d[13], d[14], d[15] = g3, g3, g3, 0xff
					continue
				}
				for k := range 4 {
					y0 := int64(s[k]) + off
					if (uint64(y0)+jxrInt32Bias)>>32 != 0 {
						return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
					}
					g := byte(min(high, max(0, (y0+round)>>scale)))
					di := (i + k) * 4
					dst[di], dst[di+1], dst[di+2], dst[di+3] = g, g, g, 0xff
				}
			}
			for ; i < n; i++ {
				sx := xBase + i
				y0 := int64(data[rowBase+(sx>>4)*vStride+(sx&12)<<2+(sx&3)]) + off
				if (uint64(y0)+jxrInt32Bias)>>32 != 0 {
					return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
				}
				g := byte(min(high, max(0, (y0+round)>>scale)))
				di := i * 4
				dst[di], dst[di+1], dst[di+2], dst[di+3] = g, g, g, 0xff
			}
		}
		if hasAlpha {
			axBase := start + aLeft
			i := 0
			for ; i < n && (axBase+i)&3 != 0; i++ {
				ax := axBase + i
				y0 := int64(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)]) + aOff
				if (uint64(y0)+jxrInt32Bias)>>32 != 0 {
					return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
				}
				dst[i*4+3] = byte(min(aHigh, max(0, (y0+aRound)>>aScale)))
			}
			for ; i+4 <= n; i += 4 {
				ax := axBase + i
				idx := aRowBase + (ax>>4)*aStride + (ax&12)<<2
				s := aData[idx : idx+4]
				a0, a1, a2, a3 := s[0], s[1], s[2], s[3]
				if ((uint32(a0) + jxrSafePixelInt32Limit) | (uint32(a1) + jxrSafePixelInt32Limit) | (uint32(a2) + jxrSafePixelInt32Limit) | (uint32(a3) + jxrSafePixelInt32Limit)) < jxrSafePixelInt32Limit<<1 {
					d := dst[i*4 : i*4+16]
					d[3] = byte(min(255, max(0, (a0+aOffRound32)>>aScale)))
					d[7] = byte(min(255, max(0, (a1+aOffRound32)>>aScale)))
					d[11] = byte(min(255, max(0, (a2+aOffRound32)>>aScale)))
					d[15] = byte(min(255, max(0, (a3+aOffRound32)>>aScale)))
					continue
				}
				for k := range 4 {
					y0 := int64(s[k]) + aOff
					if (uint64(y0)+jxrInt32Bias)>>32 != 0 {
						return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
					}
					dst[(i+k)*4+3] = byte(min(aHigh, max(0, (y0+aRound)>>aScale)))
				}
			}
			for ; i < n; i++ {
				ax := axBase + i
				y0 := int64(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)]) + aOff
				if (uint64(y0)+jxrInt32Bias)>>32 != 0 {
					return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
				}
				dst[i*4+3] = byte(min(aHigh, max(0, (y0+aRound)>>aScale)))
			}
		}
	}
	return ctx.Err()
}

// jxrWriteDirect64Row 将全分辨率无符号灰度或RGB/YCoCg单行重建样本融合打包写入十六位大端NRGBA64行缓冲
// 入参: ctx Context, hColor 输出颜色枚举, data 主平面系数切片, vStride 宏块步长, rowBase 当前行基址, left 左裁剪偏移, w 输出行宽, off, round, high 缩放参数, scale 右移位, scale8 是否八位输入, hasAlpha 是否含透明度, aData 透明度系数切片, aStride 透明度宏块步长, aRowBase 透明度行基址, aLeft 透明度左偏移, aOff, aRound, aHigh 透明度缩放参数, aScale 透明度右移位, pixRow 目标图像行切片
// 返回: error 三十二位系数范围或取消错误
func jxrWriteDirect64Row(ctx context.Context, hColor uint8, data []int32, vStride, rowBase, left, w int, off, round, high int64, scale uint8, scale8, hasAlpha bool, aData []int32, aStride, aRowBase, aLeft int, aOff, aRound, aHigh int64, aScale uint8, pixRow []byte) error {
	offRound32, high32 := int32(off+round), int32(high)
	aOffRound32, aHigh32 := int32(aOff+aRound), int32(aHigh)
	for start := 0; start < w; start += 1024 {
		if start > 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		end := min(start+1024, w)
		n := end - start
		dst := pixRow[start*8 : end*8]
		_ = dst[n*8-1]
		xBase := start + left
		if hColor == 0 {
			i := 0
			for ; i < n && (xBase+i)&3 != 0; i++ {
				sx := xBase + i
				y0 := int64(data[rowBase+(sx>>4)*vStride+(sx&12)<<2+(sx&3)]) + off
				if (uint64(y0)+jxrInt32Bias)>>32 != 0 {
					return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
				}
				gh, gl := jxrDirectExpand16(uint16(min(high, max(0, (y0+round)>>scale))), scale8)
				di := i * 8
				dst[di], dst[di+1], dst[di+2], dst[di+3], dst[di+4], dst[di+5], dst[di+6], dst[di+7] = gh, gl, gh, gl, gh, gl, 0xff, 0xff
			}
			for ; i+4 <= n; i += 4 {
				sx := xBase + i
				idx := rowBase + (sx>>4)*vStride + (sx&12)<<2
				s := data[idx : idx+4]
				a0, a1, a2, a3 := s[0], s[1], s[2], s[3]
				if ((uint32(a0) + jxrSafePixelInt32Limit) | (uint32(a1) + jxrSafePixelInt32Limit) | (uint32(a2) + jxrSafePixelInt32Limit) | (uint32(a3) + jxrSafePixelInt32Limit)) < jxrSafePixelInt32Limit<<1 {
					if scale8 {
						g0 := byte(min(high32, max(0, (a0+offRound32)>>scale)))
						g1 := byte(min(high32, max(0, (a1+offRound32)>>scale)))
						g2 := byte(min(high32, max(0, (a2+offRound32)>>scale)))
						g3 := byte(min(high32, max(0, (a3+offRound32)>>scale)))
						d := dst[i*8 : i*8+32]
						d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7] = g0, g0, g0, g0, g0, g0, 0xff, 0xff
						d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15] = g1, g1, g1, g1, g1, g1, 0xff, 0xff
						d[16], d[17], d[18], d[19], d[20], d[21], d[22], d[23] = g2, g2, g2, g2, g2, g2, 0xff, 0xff
						d[24], d[25], d[26], d[27], d[28], d[29], d[30], d[31] = g3, g3, g3, g3, g3, g3, 0xff, 0xff
					} else {
						d := dst[i*8 : i*8+32]
						for k := range 4 {
							gw := uint16(min(high32, max(0, (s[k]+offRound32)>>scale)))
							gh, gl := byte(gw>>8), byte(gw)
							di := k * 8
							d[di], d[di+1], d[di+2], d[di+3], d[di+4], d[di+5], d[di+6], d[di+7] = gh, gl, gh, gl, gh, gl, 0xff, 0xff
						}
					}
					continue
				}
				for k := range 4 {
					y0 := int64(s[k]) + off
					if (uint64(y0)+jxrInt32Bias)>>32 != 0 {
						return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
					}
					gh, gl := jxrDirectExpand16(uint16(min(high, max(0, (y0+round)>>scale))), scale8)
					di := (i + k) * 8
					dst[di], dst[di+1], dst[di+2], dst[di+3], dst[di+4], dst[di+5], dst[di+6], dst[di+7] = gh, gl, gh, gl, gh, gl, 0xff, 0xff
				}
			}
			for ; i < n; i++ {
				sx := xBase + i
				y0 := int64(data[rowBase+(sx>>4)*vStride+(sx&12)<<2+(sx&3)]) + off
				if (uint64(y0)+jxrInt32Bias)>>32 != 0 {
					return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
				}
				gh, gl := jxrDirectExpand16(uint16(min(high, max(0, (y0+round)>>scale))), scale8)
				di := i * 8
				dst[di], dst[di+1], dst[di+2], dst[di+3], dst[di+4], dst[di+5], dst[di+6], dst[di+7] = gh, gl, gh, gl, gh, gl, 0xff, 0xff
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
				r0, g0, b0 := r+off, g+off, b+off
				ov := (uint64(t) + jxrInt32Bias) | (uint64(g) + jxrInt32Bias) | (uint64(r) + jxrInt32Bias) | (uint64(b) + jxrInt32Bias) | (uint64(r0) + jxrInt32Bias) | (uint64(g0) + jxrInt32Bias) | (uint64(b0) + jxrInt32Bias)
				if ov>>32 != 0 {
					return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
				}
				rh, rl := jxrDirectExpand16(uint16(min(high, max(0, (r0+round)>>scale))), scale8)
				gh, gl := jxrDirectExpand16(uint16(min(high, max(0, (g0+round)>>scale))), scale8)
				bh, bl := jxrDirectExpand16(uint16(min(high, max(0, (b0+round)>>scale))), scale8)
				di := i * 8
				dst[di], dst[di+1], dst[di+2], dst[di+3], dst[di+4], dst[di+5], dst[di+6], dst[di+7] = rh, rl, gh, gl, bh, bl, 0xff, 0xff
			}
			for i+4 <= n {
				sx := xBase + i
				idx := rowBase + (sx>>4)*vStride + (sx&12)<<2
				if (jxrUseAVX2 || jxrUseNEON) && sx&7 == 0 && i+8 <= n && jxrPackRGB16NRGBA64(data[idx:], dst[i*8:i*8+64], offRound32, high32, scale, scale8) {
					i += 8
					continue
				}
				s0, s1, s2 := data[idx:idx+4], data[idx+256:idx+260], data[idx+512:idx+516]
				acc := (uint32(s0[0]) + jxrSafePixelInt32Limit) | (uint32(s0[1]) + jxrSafePixelInt32Limit) | (uint32(s0[2]) + jxrSafePixelInt32Limit) | (uint32(s0[3]) + jxrSafePixelInt32Limit) |
					(uint32(s1[0]) + jxrSafePixelInt32Limit) | (uint32(s1[1]) + jxrSafePixelInt32Limit) | (uint32(s1[2]) + jxrSafePixelInt32Limit) | (uint32(s1[3]) + jxrSafePixelInt32Limit) |
					(uint32(s2[0]) + jxrSafePixelInt32Limit) | (uint32(s2[1]) + jxrSafePixelInt32Limit) | (uint32(s2[2]) + jxrSafePixelInt32Limit) | (uint32(s2[3]) + jxrSafePixelInt32Limit)
				if acc < jxrSafePixelInt32Limit<<1 {
					d := dst[i*8 : i*8+32]
					if scale8 {
						for k := range 4 {
							v0, v1, v2 := s0[k], s1[k], s2[k]
							t := -v1
							g := v0 - (t >> 1)
							r := t + g - ((v2 + 1) >> 1)
							b := v2 + r
							rb := byte(min(high32, max(0, (r+offRound32)>>scale)))
							gb := byte(min(high32, max(0, (g+offRound32)>>scale)))
							bb := byte(min(high32, max(0, (b+offRound32)>>scale)))
							di := k * 8
							d[di], d[di+1], d[di+2], d[di+3], d[di+4], d[di+5], d[di+6], d[di+7] = rb, rb, gb, gb, bb, bb, 0xff, 0xff
						}
					} else {
						for k := range 4 {
							v0, v1, v2 := s0[k], s1[k], s2[k]
							t := -v1
							g := v0 - (t >> 1)
							r := t + g - ((v2 + 1) >> 1)
							b := v2 + r
							rw := uint16(min(high32, max(0, (r+offRound32)>>scale)))
							gw := uint16(min(high32, max(0, (g+offRound32)>>scale)))
							bw := uint16(min(high32, max(0, (b+offRound32)>>scale)))
							di := k * 8
							d[di], d[di+1], d[di+2], d[di+3], d[di+4], d[di+5], d[di+6], d[di+7] = byte(rw>>8), byte(rw), byte(gw>>8), byte(gw), byte(bw>>8), byte(bw), 0xff, 0xff
						}
					}
					i += 4
					continue
				}
				var ov uint64
				for k := range 4 {
					v0, v1, v2 := int64(s0[k]), int64(s1[k]), int64(s2[k])
					t := -v1
					g := v0 - (t >> 1)
					r := t + g - ((v2 + 1) >> 1)
					b := v2 + r
					r0, g0, b0 := r+off, g+off, b+off
					ov |= (uint64(t) + jxrInt32Bias) | (uint64(g) + jxrInt32Bias) | (uint64(r) + jxrInt32Bias) | (uint64(b) + jxrInt32Bias) | (uint64(r0) + jxrInt32Bias) | (uint64(g0) + jxrInt32Bias) | (uint64(b0) + jxrInt32Bias)
					rh, rl := jxrDirectExpand16(uint16(min(high, max(0, (r0+round)>>scale))), scale8)
					gh, gl := jxrDirectExpand16(uint16(min(high, max(0, (g0+round)>>scale))), scale8)
					bh, bl := jxrDirectExpand16(uint16(min(high, max(0, (b0+round)>>scale))), scale8)
					di := (i + k) * 8
					dst[di], dst[di+1], dst[di+2], dst[di+3], dst[di+4], dst[di+5], dst[di+6], dst[di+7] = rh, rl, gh, gl, bh, bl, 0xff, 0xff
				}
				if ov>>32 != 0 {
					return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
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
				rh, rl := jxrDirectExpand16(uint16(min(high, max(0, (r0+round)>>scale))), scale8)
				gh, gl := jxrDirectExpand16(uint16(min(high, max(0, (g0+round)>>scale))), scale8)
				bh, bl := jxrDirectExpand16(uint16(min(high, max(0, (b0+round)>>scale))), scale8)
				di := i * 8
				dst[di], dst[di+1], dst[di+2], dst[di+3], dst[di+4], dst[di+5], dst[di+6], dst[di+7] = rh, rl, gh, gl, bh, bl, 0xff, 0xff
			}
		}
		if hasAlpha {
			axBase := start + aLeft
			i := 0
			for ; i < n && (axBase+i)&3 != 0; i++ {
				ax := axBase + i
				y0 := int64(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)]) + aOff
				if (uint64(y0)+jxrInt32Bias)>>32 != 0 {
					return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
				}
				ah, al := jxrDirectExpand16(uint16(min(aHigh, max(0, (y0+aRound)>>aScale))), scale8)
				di := i * 8
				dst[di+6], dst[di+7] = ah, al
			}
			for ; i+4 <= n; i += 4 {
				ax := axBase + i
				idx := aRowBase + (ax>>4)*aStride + (ax&12)<<2
				s := aData[idx : idx+4]
				a0, a1, a2, a3 := s[0], s[1], s[2], s[3]
				if ((uint32(a0) + jxrSafePixelInt32Limit) | (uint32(a1) + jxrSafePixelInt32Limit) | (uint32(a2) + jxrSafePixelInt32Limit) | (uint32(a3) + jxrSafePixelInt32Limit)) < jxrSafePixelInt32Limit<<1 {
					d := dst[i*8 : i*8+32]
					if scale8 {
						b0 := byte(min(aHigh32, max(0, (a0+aOffRound32)>>aScale)))
						b1 := byte(min(aHigh32, max(0, (a1+aOffRound32)>>aScale)))
						b2 := byte(min(aHigh32, max(0, (a2+aOffRound32)>>aScale)))
						b3 := byte(min(aHigh32, max(0, (a3+aOffRound32)>>aScale)))
						d[6], d[7], d[14], d[15], d[22], d[23], d[30], d[31] = b0, b0, b1, b1, b2, b2, b3, b3
					} else {
						for k := range 4 {
							aw := uint16(min(aHigh32, max(0, (s[k]+aOffRound32)>>aScale)))
							di := k * 8
							d[di+6], d[di+7] = byte(aw>>8), byte(aw)
						}
					}
					continue
				}
				for k := range 4 {
					y0 := int64(s[k]) + aOff
					if (uint64(y0)+jxrInt32Bias)>>32 != 0 {
						return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
					}
					ah, al := jxrDirectExpand16(uint16(min(aHigh, max(0, (y0+aRound)>>aScale))), scale8)
					di := (i + k) * 8
					dst[di+6], dst[di+7] = ah, al
				}
			}
			for ; i < n; i++ {
				ax := axBase + i
				y0 := int64(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)]) + aOff
				if (uint64(y0)+jxrInt32Bias)>>32 != 0 {
					return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
				}
				ah, al := jxrDirectExpand16(uint16(min(aHigh, max(0, (y0+aRound)>>aScale))), scale8)
				di := i * 8
				dst[di+6], dst[di+7] = ah, al
			}
		}
	}
	return ctx.Err()
}

// Display 按分量相位将原生图像绘制为十六位非预乘sRGB图像，不修改原图也不构造整幅重采样中间图
// 未知色度相位按ITU-T T.832默认居中相位处理；色彩按Transform优先、ApplyICC内建ICC或默认CICP与BT.2446方法A策略转换
// 入参: ctx Context，nil采用Background, opts 显示策略及限制，nil采用默认值
// 返回: *image.NRGBA64 独立显示图像, error 参数、颜色、数值、资源、变换或取消错误
func (r *Raster) Display(ctx context.Context, opts *DisplayOptions) (*image.NRGBA64, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	img, err := r.display(ctx, opts)
	if err != nil {
		return nil, wrapJXRError("Raster.Display", err)
	}
	return img, nil
}

// display 执行原生分量的十六位sRGB显示转换，由公开入口统一归一化错误
// 入参: ctx 已规范化Context, opts 显示策略
// 返回: *image.NRGBA64 独立显示图像, error 参数、颜色、数值、变换或取消错误
func (r *Raster) display(ctx context.Context, opts *DisplayOptions) (*image.NRGBA64, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if r == nil || r.Bounds().Empty() || r.info.Channels < 1 {
		return nil, fmt.Errorf("%w: display raster", ErrInvalid)
	}
	filter, intent, peakNits := ResampleNearest, IntentRelative, 0.0
	var transform ColorTransform
	if opts != nil {
		filter, transform, intent, peakNits = opts.Filter, opts.Transform, opts.Intent, opts.HDRPeakNits
	}
	if filter > ResampleBilinear {
		return nil, fmt.Errorf("%w: display filter", ErrInvalid)
	}
	if intent > IntentAbsolute {
		return nil, fmt.Errorf("%w: display rendering intent", ErrInvalid)
	}
	if !geometryFinite(peakNits) || peakNits < 0 {
		return nil, fmt.Errorf("%w: display HDR peak luminance", ErrInvalid)
	}
	info := r.info
	bounds := info.Bounds
	count := info.Channels
	if info.Alpha {
		count++
	}
	if count != len(info.Components) {
		return nil, fmt.Errorf("%w: display components", ErrInvalid)
	}
	managed := transform == nil && opts != nil && opts.ApplyICC
	var mapping jxrDisplayMapping
	if transform == nil && !managed {
		var err error
		mapping, err = jxrBasicRasterDisplay(info, peakNits)
		if err != nil {
			return nil, err
		}
	}
	pixels := uint64(bounds.Dx()) * uint64(bounds.Dy())
	maxInt := uint64(^uint(0) >> 1)
	if pixels > maxInt/8 {
		return nil, fmt.Errorf("%w: display output memory", ErrInvalid)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if managed {
		var err error
		mapping, err = jxrManagedRasterDisplay(ctx, info, peakNits, intent)
		if err != nil {
			return nil, err
		}
	}
	return renderJXRDisplay(ctx, r, info, mapping, filter, transform)
}

// NewLinearReader 为原生图像创建按行读取未裁剪线性scRGB浮点像素的读取器，不修改原图也不分配整幅输出缓冲
// 支持灰度、RGB、全十六种YCC子采样及CMYK与多通道ICC图像，未知色度相位按标准居中相位处理
// 入参: ctx Context，nil采用Background, opts 线性读取配置，nil默认双线性滤波
// 返回: *LinearReader 线性行读取器, error 参数、颜色或取消错误
func (r *Raster) NewLinearReader(ctx context.Context, opts *LinearOptions) (*LinearReader, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	reader, err := r.newLinearReader(ctx, opts)
	if err != nil {
		return nil, wrapJXRError("Raster.NewLinearReader", err)
	}
	return reader, nil
}

// newLinearReader 执行LinearReader的色彩管线装配与分量绑定，由公开入口归一化错误
// 入参: ctx 已规范化Context, opts 线性读取配置
// 返回: *LinearReader 线性行读取器, error 参数、颜色或取消错误
func (r *Raster) newLinearReader(ctx context.Context, opts *LinearOptions) (*LinearReader, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if r == nil || r.Bounds().Empty() || r.info.Channels < 1 {
		return nil, fmt.Errorf("%w: linear reader raster", ErrInvalid)
	}
	filter, intent, peakNits := ResampleBilinear, IntentRelative, 0.0
	applyCICP, applyICC, unpremultiply := false, false, false
	if opts != nil {
		filter, intent, peakNits = opts.Filter, opts.Intent, opts.HDRPeakNits
		applyCICP, applyICC, unpremultiply = opts.ApplyCICP, opts.ApplyICC, opts.Unpremultiply
	}
	if filter > ResampleBilinear {
		return nil, fmt.Errorf("%w: linear reader filter", ErrInvalid)
	}
	if intent > IntentAbsolute {
		return nil, fmt.Errorf("%w: linear reader rendering intent", ErrInvalid)
	}
	if !geometryFinite(peakNits) || peakNits < 0 {
		return nil, fmt.Errorf("%w: linear reader HDR peak luminance", ErrInvalid)
	}
	info := r.info
	count := info.Channels
	if info.Alpha {
		count++
	}
	if count != len(info.Components) {
		return nil, fmt.Errorf("%w: linear reader components", ErrInvalid)
	}
	var mapping jxrDisplayMapping
	defaultLinear := false
	switch {
	case applyICC && len(info.ICCProfile) != 0:
		icc, err := jxrReadICCTransform(ctx, info.ICCProfile, info, intent)
		if err != nil {
			return nil, err
		}
		mapping.icc = icc
	case applyCICP && info.ColorEncoding != nil:
		var supported bool
		mapping, supported = jxrCICPDisplay(info, *info.ColorEncoding, peakNits)
		if !supported {
			return nil, fmt.Errorf("%w: linear CICP color interpretation", ErrUnsupported)
		}
	default:
		if info.ColorHint == ColorHintUnspecified {
			return nil, fmt.Errorf("%w: unspecified linear color space", ErrUnsupported)
		}
		switch info.ColorSpace {
		case ColorGray:
			if info.Channels != 1 {
				return nil, fmt.Errorf("%w: linear gray channels", ErrUnsupported)
			}
			defaultLinear = true
		case ColorRGB:
			if info.Channels != 3 {
				return nil, fmt.Errorf("%w: linear RGB channels", ErrUnsupported)
			}
			defaultLinear = true
		case ColorYCC:
			var supported bool
			mapping, supported = jxrCICPDisplay(info, ColorEncoding{Primaries: 1, Transfer: 13, Matrix: 5, FullRange: true}, 0)
			if !supported {
				return nil, fmt.Errorf("%w: linear YCC channels", ErrUnsupported)
			}
		case ColorCMYK, ColorCMYKDirect:
			if info.Channels != 4 {
				return nil, fmt.Errorf("%w: linear CMYK channels", ErrUnsupported)
			}
			defaultLinear = true
		default:
			return nil, fmt.Errorf("%w: linear color interpretation", ErrUnsupported)
		}
	}
	components := make([]Component, count)
	for index := range count {
		if index&1023 == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		var err error
		components[index], err = r.component(index)
		if err != nil {
			return nil, err
		}
	}
	useNearest := filter == ResampleNearest && info.Bounds.Min == (image.Point{})
	var xTaps [][]jxrAxisTap
	if mapping.icc.channels == 0 && (!useNearest || info.ColorSpace == ColorYCC) {
		xTaps = buildJXRAxisTaps(components, info.Bounds.Dx(), filter)
	}
	return &LinearReader{
		raster:        r,
		info:          info,
		components:    components,
		xTaps:         xTaps,
		mapping:       mapping,
		filter:        filter,
		unpremultiply: unpremultiply,
		defaultLinear: defaultLinear,
		useNearest:    useNearest,
	}, ctx.Err()
}

// ReadRow 读取指定显示行并按每像素红、绿、蓝、透明度四个float64写入dst，输出未裁剪的D65线性scRGB
// dst长度须不少于图像宽度乘以四，当源Raster保持只读时支持多Goroutine安全并发调用
// 入参: ctx Context，nil采用Background, y 目标行坐标, dst 输出浮点切片
// 返回: error 参数、坐标、数值或取消错误
func (lr *LinearReader) ReadRow(ctx context.Context, y int, dst []float64) error {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := lr.readRow(ctx, y, dst); err != nil {
		return wrapJXRError("LinearReader.ReadRow", err)
	}
	return nil
}

// readRow 执行单行原生采样、线性色彩转换及预乘处理，由公开入口归一化错误
// 入参: ctx 已规范化Context, y 目标行坐标, dst 输出浮点切片
// 返回: error 参数、坐标、数值或取消错误
func (lr *LinearReader) readRow(ctx context.Context, y int, dst []float64) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if lr == nil || lr.raster == nil {
		return fmt.Errorf("%w: nil linear reader", ErrInvalid)
	}
	bounds := lr.info.Bounds
	width, height := bounds.Dx(), bounds.Dy()
	row := y - bounds.Min.Y
	if row < 0 || row >= height || int64(len(dst)) < int64(width)*4 {
		return fmt.Errorf("%w: linear reader row or destination", ErrInvalid)
	}
	if width == 0 {
		return ctx.Err()
	}
	if lr.mapping.icc.fast8 != nil {
		if interleaved, ok := jxrFastICC8Layout(lr.raster, lr.info, &lr.mapping.icc); ok {
			jxrConvertICCFast8RowLinear(&lr.mapping.icc, lr.raster, interleaved, row, width, dst[:width*4])
			return ctx.Err()
		}
	} else if lr.mapping.icc.canFastCLUTRow() {
		if precision, interleaved, ok := jxrFastICCCLUTLayout(lr.raster, lr.info, &lr.mapping.icc); ok {
			jxrConvertICCCLUTRowLinear(&lr.mapping.icc, lr.raster, precision, interleaved, row, width, dst[:width*4])
			return ctx.Err()
		}
	} else if lr.mapping.icc.canFastMatrix16Row() {
		if interleaved, ok := jxrFastICCMatrix16Layout(lr.raster, lr.info, &lr.mapping.icc); ok {
			jxrConvertICCMatrix16RowLinear(&lr.mapping.icc, lr.raster, interleaved, row, width, dst[:width*4])
			return ctx.Err()
		}
	} else if lr.mapping.icc.channels == 0 && lr.mapping.cicp.transfer == 0 {
		if precision, interleaved, ok := jxrFastFullUnsignedLayout(lr.raster, lr.info); ok {
			srcLinear := lr.mapping.linear
			if lr.defaultLinear {
				srcLinear = lr.info.Linear
			}
			return jxrReadLinearUnsignedFullRow(ctx, lr.raster, lr.info, precision, interleaved, srcLinear, lr.unpremultiply, row, width, dst[:width*4])
		}
	} else if lr.mapping.icc.channels == 0 && lr.mapping.cicp.transfer != 0 && lr.mapping.cicp.transfer != 16 && lr.mapping.cicp.transfer != 18 && lr.info.ColorSpace == ColorYCC && jxrIsStandardYCCMatrix(lr.mapping.cicp.matrixCode) {
		if precision, interleaved, ok := jxrFastYCCLayout(lr.raster, lr.info); ok {
			var taps []jxrAxisTap
			if len(lr.xTaps) > 1 {
				taps = lr.xTaps[1]
			}
			return jxrReadLinearYCCRow(ctx, lr.raster, lr.info, &lr.mapping.cicp, precision, interleaved, lr.filter, lr.unpremultiply, row, width, height, taps, dst[:width*4])
		}
	}
	count := len(lr.components)
	var valueStorage [9]float64
	values := valueStorage[:]
	if count > len(values) {
		values = make([]float64, count)
	} else {
		values = values[:count]
	}
	var samplerStorage [9]jxrRowSampler
	samplers := samplerStorage[:]
	if !lr.useNearest {
		if count > len(samplers) {
			samplers = make([]jxrRowSampler, count)
		} else {
			samplers = samplers[:count]
		}
		for index, component := range lr.components {
			var taps []jxrAxisTap
			if index < len(lr.xTaps) {
				taps = lr.xTaps[index]
			}
			samplers[index].prepareWithTaps(component, row, width, height, lr.filter, taps)
		}
	}
	for x := range width {
		if x&1023 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		if lr.useNearest {
			if err := jxrDisplayNearestPixel(lr.raster, x, row, values); err != nil {
				return err
			}
		} else {
			for index := range count {
				var err error
				values[index], err = samplers[index].sample(x, width)
				if err != nil {
					return err
				}
			}
		}
		alpha := 1.0
		if lr.info.Alpha {
			alpha = values[lr.info.Channels]
		}
		srcLinear := lr.mapping.linear
		if lr.defaultLinear {
			srcLinear = lr.info.Linear
		}
		red, green, blue, err := lr.mapping.linearColor(ctx, lr.info, values, alpha, srcLinear, lr.unpremultiply)
		if err != nil {
			return err
		}
		base := x * 4
		dst[base], dst[base+1], dst[base+2], dst[base+3] = red, green, blue, alpha
	}
	return ctx.Err()
}

// linearColor 将单个已采样原生像素转换为未裁剪的D65线性scRGB三通道，供LinearReader与ColorConverter复用
// 入参: ctx 已规范化Context, info 原生描述, values 可复用原生样本工作区, alpha 当前像素透明度, srcLinear 默认分支源是否线性光, unpremultiply 是否解除预乘
// 返回: float64 线性红、绿、蓝scRGB值, error ICC数值或取消错误
func (mapping *jxrDisplayMapping) linearColor(ctx context.Context, info Info, values []float64, alpha float64, srcLinear, unpremultiply bool) (float64, float64, float64, error) {
	if mapping.icc.channels != 0 {
		repremultiply := false
		if info.Premultiplied {
			if !(alpha > 0) || !geometryFinite(alpha) {
				return 0, 0, 0, nil
			}
			for index := range info.Channels {
				values[index] /= alpha
			}
			repremultiply = !unpremultiply
		}
		red, green, blue, err := mapping.icc.linearColor(ctx, values)
		if err != nil {
			return 0, 0, 0, err
		}
		if repremultiply {
			red *= alpha
			green *= alpha
			blue *= alpha
		}
		return red, green, blue, nil
	}
	if mapping.cicp.transfer != 0 {
		red, green, blue := mapping.cicp.linearColor(info, values, alpha, unpremultiply)
		return red, green, blue, nil
	}
	if srcLinear && (info.ColorSpace == ColorGray || info.ColorSpace == ColorRGB) {
		var red, green, blue float64
		if info.ColorSpace == ColorGray {
			red, green, blue = values[0], values[0], values[0]
		} else {
			red, green, blue = values[0], values[1], values[2]
		}
		if info.Premultiplied && unpremultiply {
			if !(alpha > 0) || !geometryFinite(alpha) {
				return 0, 0, 0, nil
			}
			red /= alpha
			green /= alpha
			blue /= alpha
		}
		return red, green, blue, nil
	}
	repremultiply := false
	if info.Premultiplied {
		if !(alpha > 0) || !geometryFinite(alpha) {
			return 0, 0, 0, nil
		}
		for index := range info.Channels {
			values[index] /= alpha
		}
		repremultiply = !unpremultiply
	}
	var red, green, blue float64
	switch info.ColorSpace {
	case ColorGray:
		v := jxrCICPInverseTransfer(values[0], 13, true)
		red, green, blue = v, v, v
	case ColorRGB:
		red = jxrCICPInverseTransfer(values[0], 13, true)
		green = jxrCICPInverseTransfer(values[1], 13, true)
		blue = jxrCICPInverseTransfer(values[2], 13, true)
	case ColorCMYK, ColorCMYKDirect:
		red = jxrCICPInverseTransfer((1-values[0])*(1-values[3]), 13, true)
		green = jxrCICPInverseTransfer((1-values[1])*(1-values[3]), 13, true)
		blue = jxrCICPInverseTransfer((1-values[2])*(1-values[3]), 13, true)
	}
	if repremultiply {
		red *= alpha
		green *= alpha
		blue *= alpha
	}
	return red, green, blue, nil
}

// NewRGBReader 为原生图像创建按行读取未裁剪设备域RGB浮点像素的读取器，不执行逆传递线性化或内嵌ICC转换
// 支持灰度、RGB、全十六种YCC子采样及CMYK，对YCC完成相位上采样与矩阵解码，供外部色彩管理管线套用外部ICC
// 入参: ctx Context，nil采用Background, opts 设备RGB读取配置，nil默认双线性滤波与T.832默认BT.601矩阵
// 返回: *RGBReader 设备RGB行读取器, error 参数、颜色、资源或取消错误
func (r *Raster) NewRGBReader(ctx context.Context, opts *RGBOptions) (*RGBReader, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	reader, err := r.newRGBReader(ctx, opts)
	if err != nil {
		return nil, wrapJXRError("Raster.NewRGBReader", err)
	}
	return reader, nil
}

// newRGBReader 执行RGBReader的参数校验、YCC矩阵解码器准备与分量绑定，由公开入口归一化错误
// 入参: ctx 已规范化Context, opts 设备RGB读取配置
// 返回: *RGBReader 设备RGB行读取器, error 参数、颜色或取消错误
func (r *Raster) newRGBReader(ctx context.Context, opts *RGBOptions) (*RGBReader, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if r == nil || r.Bounds().Empty() || r.info.Channels < 1 {
		return nil, fmt.Errorf("%w: RGB reader raster", ErrInvalid)
	}
	filter := ResampleBilinear
	applyCICPMatrix, unpremultiply := false, false
	if opts != nil {
		filter = opts.Filter
		applyCICPMatrix, unpremultiply = opts.ApplyCICPMatrix, opts.Unpremultiply
	}
	if filter > ResampleBilinear {
		return nil, fmt.Errorf("%w: RGB reader filter", ErrInvalid)
	}
	info := r.info
	count := info.Channels
	if info.Alpha {
		count++
	}
	if count != len(info.Components) {
		return nil, fmt.Errorf("%w: RGB reader components", ErrInvalid)
	}
	var ycc jxrYCCDecoder
	hasYCC := false
	switch info.ColorSpace {
	case ColorGray:
		if info.Channels != 1 {
			return nil, fmt.Errorf("%w: RGB reader gray channels", ErrUnsupported)
		}
	case ColorRGB:
		if info.Channels != 3 {
			return nil, fmt.Errorf("%w: RGB reader RGB channels", ErrUnsupported)
		}
	case ColorYCC:
		var encoding *ColorEncoding
		if applyCICPMatrix {
			encoding = info.ColorEncoding
		}
		var ok bool
		ycc, ok = jxrNewYCCDecoder(info, encoding)
		if !ok {
			return nil, fmt.Errorf("%w: RGB reader YCC layout", ErrUnsupported)
		}
		hasYCC = true
	case ColorCMYK, ColorCMYKDirect:
		if info.Channels != 4 {
			return nil, fmt.Errorf("%w: RGB reader CMYK channels", ErrUnsupported)
		}
	default:
		return nil, fmt.Errorf("%w: RGB reader color interpretation", ErrUnsupported)
	}
	components := make([]Component, count)
	for index := range count {
		var err error
		components[index], err = r.component(index)
		if err != nil {
			return nil, err
		}
	}
	useNearest := filter == ResampleNearest && info.Bounds.Min == (image.Point{})
	var xTaps [][]jxrAxisTap
	if !useNearest || info.ColorSpace == ColorYCC {
		xTaps = buildJXRAxisTaps(components, info.Bounds.Dx(), filter)
	}
	return &RGBReader{
		raster:        r,
		info:          info,
		components:    components,
		xTaps:         xTaps,
		ycc:           ycc,
		hasYCC:        hasYCC,
		filter:        filter,
		unpremultiply: unpremultiply,
		useNearest:    useNearest,
	}, ctx.Err()
}

// ReadRow 读取指定显示行并按每像素红、绿、蓝、透明度四个float64写入dst，保持设备非线性编码且不裁剪
// dst长度须不少于图像宽度乘以四，当源Raster保持只读时支持多Goroutine安全并发调用
// 入参: ctx Context，nil采用Background, y 目标行坐标, dst 输出浮点切片
// 返回: error 参数、坐标、数值或取消错误
func (rr *RGBReader) ReadRow(ctx context.Context, y int, dst []float64) error {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := rr.readRow(ctx, y, dst); err != nil {
		return wrapJXRError("RGBReader.ReadRow", err)
	}
	return nil
}

// readRow 执行单行原生采样、YCC矩阵解码及可选解预乘，由公开入口归一化错误
// 入参: ctx 已规范化Context, y 目标行坐标, dst 输出浮点切片
// 返回: error 参数、坐标、数值或取消错误
func (rr *RGBReader) readRow(ctx context.Context, y int, dst []float64) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if rr == nil || rr.raster == nil {
		return fmt.Errorf("%w: nil RGB reader", ErrInvalid)
	}
	bounds := rr.info.Bounds
	width, height := bounds.Dx(), bounds.Dy()
	row := y - bounds.Min.Y
	if row < 0 || row >= height || int64(len(dst)) < int64(width)*4 {
		return fmt.Errorf("%w: RGB reader row or destination", ErrInvalid)
	}
	if width == 0 {
		return ctx.Err()
	}
	if !rr.hasYCC {
		if precision, interleaved, ok := jxrFastFullUnsignedLayout(rr.raster, rr.info); ok {
			return jxrReadRGBUnsignedFullRow(ctx, rr.raster, rr.info, precision, interleaved, rr.unpremultiply, row, width, dst[:width*4])
		}
	} else if jxrIsStandardYCCMatrix(rr.ycc.matrixCode) {
		if precision, interleaved, ok := jxrFastYCCLayout(rr.raster, rr.info); ok {
			var taps []jxrAxisTap
			if len(rr.xTaps) > 1 {
				taps = rr.xTaps[1]
			}
			return jxrReadRGBYCCRow(ctx, rr.raster, rr.info, &rr.ycc, precision, interleaved, rr.filter, rr.unpremultiply, row, width, height, taps, dst[:width*4])
		}
	}
	count := len(rr.components)
	var valueStorage [5]float64
	values := valueStorage[:count]
	var samplerStorage [5]jxrRowSampler
	samplers := samplerStorage[:count]
	if !rr.useNearest {
		for index, component := range rr.components {
			var taps []jxrAxisTap
			if index < len(rr.xTaps) {
				taps = rr.xTaps[index]
			}
			samplers[index].prepareWithTaps(component, row, width, height, rr.filter, taps)
		}
	}
	for x := range width {
		if x&1023 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		if rr.useNearest {
			if err := jxrDisplayNearestPixel(rr.raster, x, row, values); err != nil {
				return err
			}
		} else {
			for index := range count {
				var err error
				values[index], err = samplers[index].sample(x, width)
				if err != nil {
					return err
				}
			}
		}
		alpha := 1.0
		if rr.info.Alpha {
			alpha = values[rr.info.Channels]
		}
		red, green, blue := rr.rgbPixel(values, alpha)
		base := x * 4
		dst[base], dst[base+1], dst[base+2], dst[base+3] = red, green, blue, alpha
	}
	return ctx.Err()
}

// rgbPixel 将单个已采样原生像素转换为未裁剪的设备域RGB三通道
// 入参: values 可复用原生样本工作区, alpha 当前像素透明度
// 返回: float64 设备域红、绿、蓝值
func (rr *RGBReader) rgbPixel(values []float64, alpha float64) (float64, float64, float64) {
	info := rr.info
	repremultiply := false
	if info.Premultiplied && (rr.unpremultiply || rr.hasYCC || info.ColorSpace == ColorCMYK || info.ColorSpace == ColorCMYKDirect) {
		if !(alpha > 0) || !geometryFinite(alpha) {
			return 0, 0, 0
		}
		for index := range info.Channels {
			values[index] /= alpha
		}
		repremultiply = !rr.unpremultiply
	}
	var red, green, blue float64
	if rr.hasYCC {
		rgb := rr.ycc.rgb(values)
		red, green, blue = rgb[0], rgb[1], rgb[2]
	} else {
		switch info.ColorSpace {
		case ColorGray:
			red, green, blue = values[0], values[0], values[0]
		case ColorRGB:
			red, green, blue = values[0], values[1], values[2]
		case ColorCMYK, ColorCMYKDirect:
			red = (1 - values[0]) * (1 - values[3])
			green = (1 - values[1]) * (1 - values[3])
			blue = (1 - values[2]) * (1 - values[3])
		}
	}
	if repremultiply {
		red *= alpha
		green *= alpha
		blue *= alpha
	}
	return red, green, blue
}

// prepareWithTaps 为当前显示行准备垂直插值权重、可选水平预计算采样表、整数缩放除数与行底层切片
// 入参: source 原生分量视图, y 零起点显示行号, width,height 显示尺寸, filter 采样策略, taps 可选预计算水平采样表
func (s *jxrRowSampler) prepareWithTaps(source Component, y, width, height int, filter ResampleFilter, taps []jxrAxisTap) {
	info := source.info
	s.info = info
	s.xTaps = taps
	s.nearest = filter == ResampleNearest
	s.valid = false
	if source.source == nil {
		return
	}
	stride := source.source.channels
	if source.source.alpha {
		stride++
	}
	srcBounds := source.source.bounds
	srcW, srcH := info.Bounds.Dx(), info.Bounds.Dy()
	if stride <= 0 || source.index < 0 || source.index >= stride || srcW <= 0 || srcH <= 0 {
		return
	}
	offsetX := jxrEffectiveOffset(info.XOffset, info.XStep, info.XPositionKnown)
	offsetY := jxrEffectiveOffset(info.YOffset, info.YStep, info.YPositionKnown)
	y0, y1, fy := resampleJXRAxis(y, height, height, srcH, offsetY, info.YStep)
	if s.nearest {
		if fy >= 0.5 {
			y0 = y1
		}
		fy = 0
	}
	ay0 := info.Bounds.Min.Y + y0
	ay1 := info.Bounds.Min.Y + y1
	if info.Bounds.Min.X < srcBounds.Min.X || info.Bounds.Max.X > srcBounds.Max.X || ay0 < srcBounds.Min.Y || ay0 >= srcBounds.Max.Y || (fy != 0 && (ay1 < srcBounds.Min.Y || ay1 >= srcBounds.Max.Y)) {
		return
	}
	rowStride := srcBounds.Dx() * stride
	colOff := (info.Bounds.Min.X-srcBounds.Min.X)*stride + source.index
	base0 := (ay0-srcBounds.Min.Y)*rowStride + colOff
	base1 := base0
	if fy != 0 {
		base1 = (ay1-srcBounds.Min.Y)*rowStride + colOff
	}
	s.stride = stride
	s.srcW = srcW
	s.offsetX = offsetX
	s.fy = fy
	s.direct = info.XStep == 1 && info.YStep == 1 && srcW == width && srcH == height && offsetX == 0 && offsetY == 0
	s.isFloat = info.Format == SampleFloat
	s.unsignedPlain = info.Format == SampleUnsigned && !info.Inverted && info.Precision > 0
	if s.unsignedPlain {
		s.scaleDiv = float64((uint64(1) << info.Precision) - 1)
	}
	if source.source.words != nil {
		s.words0 = source.source.words[base0:]
		s.words1 = source.source.words[base1:]
		s.vals0, s.vals1 = nil, nil
	} else {
		s.vals0 = source.source.values[base0:]
		s.vals1 = source.source.values[base1:]
		s.words0, s.words1 = nil, nil
	}
	s.valid = true
}

// sampleAtLine 从已缓存行切片读取指定局部列的分量浮点数值
// 入参: row1 是否读取下邻缓存行, col 零起点分量列号
// 返回: float64 原生分量数值
func (s *jxrRowSampler) sampleAtLine(row1 bool, col int) float64 {
	at := col * s.stride
	if s.words0 != nil {
		if row1 {
			return sampleValue(s.words1[at], s.info)
		}
		return sampleValue(s.words0[at], s.info)
	}
	if s.unsignedPlain {
		if row1 {
			return float64(s.vals1[at]) / s.scaleDiv
		}
		return float64(s.vals0[at]) / s.scaleDiv
	}
	if row1 {
		return sampleValue(uint32(s.vals1[at]), s.info)
	}
	return sampleValue(uint32(s.vals0[at]), s.info)
}

// sample 利用已缓存的行切片、水平采样表与垂直轴参数计算指定显示列的采样结果，与displayJXRSample逐位一致
// 入参: x 零起点显示列号, width 显示宽度
// 返回: float64 原生分量数值, error 视图或非有限插值错误
func (s *jxrRowSampler) sample(x, width int) (float64, error) {
	if !s.valid {
		return 0, fmt.Errorf("%w: uninitialized component view", ErrInvalid)
	}
	if s.direct {
		return s.sampleAtLine(false, x), nil
	}
	var x0, x1 int
	var fx float64
	if len(s.xTaps) == width {
		tap := s.xTaps[x]
		x0, x1, fx = tap.x0, tap.x1, tap.fx
		if s.nearest {
			return s.sampleAtLine(false, x0), nil
		}
	} else {
		x0, x1, fx = resampleJXRAxis(x, width, width, s.srcW, s.offsetX, s.info.XStep)
		if s.nearest {
			if fx >= 0.5 {
				x0 = x1
			}
			return s.sampleAtLine(false, x0), nil
		}
	}
	fy := s.fy
	if fx == 0 && fy == 0 {
		return s.sampleAtLine(false, x0), nil
	}
	v0 := s.sampleAtLine(false, x0)
	var v1, v2, v3 float64
	if !s.isFloat {
		if fx != 0 {
			v1 = s.sampleAtLine(false, x1)
		}
		if fy != 0 {
			v2 = s.sampleAtLine(true, x0)
			if fx != 0 {
				v3 = s.sampleAtLine(true, x1)
			}
		}
		return (v0*(1-fx)+v1*fx)*(1-fy) + (v2*(1-fx)+v3*fx)*fy, nil
	}
	if math.IsNaN(v0) || math.IsInf(v0, 0) {
		return 0, fmt.Errorf("%w: nonfinite display interpolation", ErrInvalid)
	}
	if fx != 0 {
		v1 = s.sampleAtLine(false, x1)
		if math.IsNaN(v1) || math.IsInf(v1, 0) {
			return 0, fmt.Errorf("%w: nonfinite display interpolation", ErrInvalid)
		}
	}
	if fy != 0 {
		v2 = s.sampleAtLine(true, x0)
		if math.IsNaN(v2) || math.IsInf(v2, 0) {
			return 0, fmt.Errorf("%w: nonfinite display interpolation", ErrInvalid)
		}
		if fx != 0 {
			v3 = s.sampleAtLine(true, x1)
			if math.IsNaN(v3) || math.IsInf(v3, 0) {
				return 0, fmt.Errorf("%w: nonfinite display interpolation", ErrInvalid)
			}
		}
	}
	return (v0*(1-fx)+v1*fx)*(1-fy) + (v2*(1-fx)+v3*fx)*fy, nil
}

// ConvertRowNRGBA 将源图像指定行直接转换为紧凑八位非预乘sRGB RGBA字节扫描行，不分配整幅中间图像
// dst长度须不少于源图像宽度乘以四，包含BT.2446 HDR映射与无色彩变换原生整数快路径
// 入参: ctx Context，nil采用Background, src 源原生图像或单条行带, y 目标行坐标, dst 目标八位RGBA字节切片
// 返回: error 参数、坐标、色彩、数值、变换或取消错误
func (c *ColorConverter) ConvertRowNRGBA(ctx context.Context, src *Raster, y int, dst []byte) error {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := c.convertStripRowNRGBA(ctx, nil, src, nil, y, dst); err != nil {
		return wrapJXRError("ColorConverter.ConvertRowNRGBA", err)
	}
	return nil
}

// ConvertRowNRGBA64 将源图像指定行直接转换为大端十六位非预乘sRGB RGBA字节扫描行，字节序与image.NRGBA64.Pix完全一致
// dst长度须不少于源图像宽度乘以八，不分配整幅中间图像
// 入参: ctx Context，nil采用Background, src 源原生图像或单条行带, y 目标行坐标, dst 目标十六位大端RGBA字节切片
// 返回: error 参数、坐标、色彩、数值、变换或取消错误
func (c *ColorConverter) ConvertRowNRGBA64(ctx context.Context, src *Raster, y int, dst []byte) error {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := c.convertStripRowNRGBA64(ctx, nil, src, nil, y, dst); err != nil {
		return wrapJXRError("ColorConverter.ConvertRowNRGBA64", err)
	}
	return nil
}

// ConvertRowLinear 将源图像指定行直接转换为未裁剪的D65线性scRGB浮点RGBA扫描行
// 每像素按顺序写入非预乘红、绿、蓝与原透明度四个float64值，dst长度须不少于源图像宽度乘以四
// 入参: ctx Context，nil采用Background, src 源原生图像或单条行带, y 目标行坐标, dst 目标线性scRGB浮点切片
// 返回: error 参数、坐标、色彩、数值、变换或取消错误
func (c *ColorConverter) ConvertRowLinear(ctx context.Context, src *Raster, y int, dst []float64) error {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := c.convertStripRowLinear(ctx, nil, src, nil, y, dst); err != nil {
		return wrapJXRError("ColorConverter.ConvertRowLinear", err)
	}
	return nil
}

// ConvertRowXYZ 将源图像指定行直接转换为D50 PCS XYZ与原透明度四个float64值，供外部CMM直连避免sRGB裁切
// 当源为ICC时省略末端XYZ到sRGB矩阵直接返回D50 PCS XYZ；当源为CICP或默认sRGB时经Bradford D65到D50适配输出D50 XYZ
// 入参: ctx Context，nil采用Background, src 源原生图像或单条行带, y 目标行坐标, dst 目标D50 XYZ与Alpha浮点切片
// 返回: error 参数、坐标、色彩、数值、变换或取消错误
func (c *ColorConverter) ConvertRowXYZ(ctx context.Context, src *Raster, y int, dst []float64) error {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := c.convertStripRowXYZ(ctx, nil, src, nil, y, dst); err != nil {
		return wrapJXRError("ColorConverter.ConvertRowXYZ", err)
	}
	return nil
}

// ConvertStripRowNRGBA 结合相邻上下行带将当前行带局部行号y转换为八位非预乘sRGB RGBA扫描行
// 在ResampleBilinear下跨带边界读取相邻带色度样本以彻底消除YCC420/422的跨带接缝，prev或next为nil表示图像顶底边界
// 仅适用于自顶向下的全宽水平相邻行带；遇到转置竖直列带时返回ErrInvalid，全部八种方向应使用ConvertStripRegionNRGBA
// 入参: ctx Context，nil采用Background, prev 上方相邻行带（可nil）, curr 当前行带, next 下方相邻行带（可nil）, y 当前带行坐标, dst 目标八位RGBA字节切片
// 返回: error 参数、坐标、色彩、数值、变换或取消错误
func (c *ColorConverter) ConvertStripRowNRGBA(ctx context.Context, prev, curr, next *Raster, y int, dst []byte) error {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := c.convertStripRowNRGBA(ctx, prev, curr, next, y, dst); err != nil {
		return wrapJXRError("ColorConverter.ConvertStripRowNRGBA", err)
	}
	return nil
}

// ConvertStripRowNRGBA64 结合相邻上下行带将当前行带局部行号y转换为大端十六位非预乘sRGB RGBA扫描行
// 在ResampleBilinear下跨带边界读取相邻带色度样本以彻底消除YCC420/422的跨带接缝，prev或next为nil表示图像顶底边界
// 仅适用于自顶向下的全宽水平相邻行带；遇到转置竖直列带时返回ErrInvalid，全部八种方向应使用ConvertStripRegionNRGBA64
// 入参: ctx Context，nil采用Background, prev 上方相邻行带（可nil）, curr 当前行带, next 下方相邻行带（可nil）, y 当前带行坐标, dst 目标十六位大端RGBA字节切片
// 返回: error 参数、坐标、色彩、数值、变换或取消错误
func (c *ColorConverter) ConvertStripRowNRGBA64(ctx context.Context, prev, curr, next *Raster, y int, dst []byte) error {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := c.convertStripRowNRGBA64(ctx, prev, curr, next, y, dst); err != nil {
		return wrapJXRError("ColorConverter.ConvertStripRowNRGBA64", err)
	}
	return nil
}

// ConvertStripRowLinear 结合相邻上下行带将当前行带局部行号y转换为未裁剪的D65线性scRGB浮点RGBA扫描行
// 在ResampleBilinear下跨带边界读取相邻带色度样本以消除YCC420/422的跨带接缝，prev或next为nil表示图像顶底边界
// 仅适用于自顶向下的全宽水平相邻行带；遇到转置竖直列带时返回ErrInvalid，全部八种方向应使用ConvertStripRegionLinear
// 入参: ctx Context，nil采用Background, prev 上方相邻行带（可nil）, curr 当前行带, next 下方相邻行带（可nil）, y 当前带行坐标, dst 目标线性scRGB浮点切片
// 返回: error 参数、坐标、色彩、数值、变换或取消错误
func (c *ColorConverter) ConvertStripRowLinear(ctx context.Context, prev, curr, next *Raster, y int, dst []float64) error {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := c.convertStripRowLinear(ctx, prev, curr, next, y, dst); err != nil {
		return wrapJXRError("ColorConverter.ConvertStripRowLinear", err)
	}
	return nil
}

// ConvertStripRowXYZ 结合相邻上下行带将当前行带局部行号y转换为D50 PCS XYZ与原透明度四个float64值
// 在ResampleBilinear下跨带边界读取相邻带色度样本以消除YCC420/422的跨带接缝，prev或next为nil表示图像顶底边界
// 仅适用于自顶向下的全宽水平相邻行带；遇到转置竖直列带时返回ErrInvalid，全部八种方向应使用ConvertStripRegionXYZ
// 入参: ctx Context，nil采用Background, prev 上方相邻行带（可nil）, curr 当前行带, next 下方相邻行带（可nil）, y 当前带行坐标, dst 目标D50 XYZ与Alpha浮点切片
// 返回: error 参数、坐标、色彩、数值、变换或取消错误
func (c *ColorConverter) ConvertStripRowXYZ(ctx context.Context, prev, curr, next *Raster, y int, dst []float64) error {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := c.convertStripRowXYZ(ctx, prev, curr, next, y, dst); err != nil {
		return wrapJXRError("ColorConverter.ConvertStripRowXYZ", err)
	}
	return nil
}

// ConvertStripRegionNRGBA 按显示区域几何自动识别正序水平行带、倒序水平行带与转置竖直列带的上下或左右邻域，将当前带局部行y转换为八位非预乘sRGB RGBA扫描行
// 支持DecodeStrips输出的全部八种方向条带无缝色度重采样，零值StripRegion表示图像边界
// 入参: ctx Context，nil采用Background, prev 回调序前一邻带（可零值）, curr 当前条带, next 回调序后一邻带（可零值）, y 当前带局部行坐标, dst 目标八位RGBA字节切片
// 返回: error 参数、区域几何、坐标、色彩、数值、变换或取消错误
func (c *ColorConverter) ConvertStripRegionNRGBA(ctx context.Context, prev, curr, next StripRegion, y int, dst []byte) error {
	if ctx == nil {
		ctx = context.Background()
	}
	neighbors, err := c.resolveStripRegionNeighbors(prev, curr, next)
	if err != nil {
		return wrapJXRError("ColorConverter.ConvertStripRegionNRGBA", err)
	}
	if err := c.convertStripNeighborsNRGBA(ctx, neighbors, curr.Raster, y, dst); err != nil {
		return wrapJXRError("ColorConverter.ConvertStripRegionNRGBA", err)
	}
	return nil
}

// ConvertStripRegionNRGBA64 按显示区域几何自动识别正序水平行带、倒序水平行带与转置竖直列带的上下或左右邻域，将当前带局部行y转换为大端十六位非预乘sRGB RGBA扫描行
// 支持DecodeStrips输出的全部八种方向条带无缝色度重采样，零值StripRegion表示图像边界
// 入参: ctx Context，nil采用Background, prev 回调序前一邻带（可零值）, curr 当前条带, next 回调序后一邻带（可零值）, y 当前带局部行坐标, dst 目标十六位大端RGBA字节切片
// 返回: error 参数、区域几何、坐标、色彩、数值、变换或取消错误
func (c *ColorConverter) ConvertStripRegionNRGBA64(ctx context.Context, prev, curr, next StripRegion, y int, dst []byte) error {
	if ctx == nil {
		ctx = context.Background()
	}
	neighbors, err := c.resolveStripRegionNeighbors(prev, curr, next)
	if err != nil {
		return wrapJXRError("ColorConverter.ConvertStripRegionNRGBA64", err)
	}
	if err := c.convertStripNeighborsNRGBA64(ctx, neighbors, curr.Raster, y, dst); err != nil {
		return wrapJXRError("ColorConverter.ConvertStripRegionNRGBA64", err)
	}
	return nil
}

// ConvertStripRegionLinear 按显示区域几何自动识别正序水平行带、倒序水平行带与转置竖直列带的上下或左右邻域，将当前带局部行y转换为未裁剪D65线性scRGB浮点扫描行
// 支持DecodeStrips输出的全部八种方向条带无缝色度重采样，零值StripRegion表示图像边界
// 入参: ctx Context，nil采用Background, prev 回调序前一邻带（可零值）, curr 当前条带, next 回调序后一邻带（可零值）, y 当前带局部行坐标, dst 目标线性scRGB浮点切片
// 返回: error 参数、区域几何、坐标、色彩、数值、变换或取消错误
func (c *ColorConverter) ConvertStripRegionLinear(ctx context.Context, prev, curr, next StripRegion, y int, dst []float64) error {
	if ctx == nil {
		ctx = context.Background()
	}
	neighbors, err := c.resolveStripRegionNeighbors(prev, curr, next)
	if err != nil {
		return wrapJXRError("ColorConverter.ConvertStripRegionLinear", err)
	}
	if err := c.convertStripNeighborsLinear(ctx, neighbors, curr.Raster, y, dst); err != nil {
		return wrapJXRError("ColorConverter.ConvertStripRegionLinear", err)
	}
	return nil
}

// ConvertStripRegionXYZ 按显示区域几何自动识别正序水平行带、倒序水平行带与转置竖直列带的上下或左右邻域，将当前带局部行y转换为D50 PCS XYZ与原透明度扫描行
// 支持DecodeStrips输出的全部八种方向条带无缝色度重采样，零值StripRegion表示图像边界
// 入参: ctx Context，nil采用Background, prev 回调序前一邻带（可零值）, curr 当前条带, next 回调序后一邻带（可零值）, y 当前带局部行坐标, dst 目标D50 XYZ与Alpha浮点切片
// 返回: error 参数、区域几何、坐标、色彩、数值、变换或取消错误
func (c *ColorConverter) ConvertStripRegionXYZ(ctx context.Context, prev, curr, next StripRegion, y int, dst []float64) error {
	if ctx == nil {
		ctx = context.Background()
	}
	neighbors, err := c.resolveStripRegionNeighbors(prev, curr, next)
	if err != nil {
		return wrapJXRError("ColorConverter.ConvertStripRegionXYZ", err)
	}
	if err := c.convertStripNeighborsXYZ(ctx, neighbors, curr.Raster, y, dst); err != nil {
		return wrapJXRError("ColorConverter.ConvertStripRegionXYZ", err)
	}
	return nil
}

// checkSource 校验源图像或单条行带与转换器元数据在颜色空间、通道及分量编码上严格一致
// 入参: src 待转换图像或行带
// 返回: error 不兼容或无效参数错误
func (c *ColorConverter) checkSource(src *Raster) error {
	if c == nil {
		return fmt.Errorf("%w: nil color converter", ErrInvalid)
	}
	if src == nil || src.Bounds().Empty() {
		return fmt.Errorf("%w: color converter raster", ErrInvalid)
	}
	info := src.info
	if info.ColorSpace != c.info.ColorSpace || info.Channels != c.info.Channels || info.Alpha != c.info.Alpha || info.Premultiplied != c.info.Premultiplied || info.Linear != c.info.Linear || len(info.Components) != len(c.info.Components) {
		return fmt.Errorf("%w: color converter source mismatch", ErrInvalid)
	}
	for index, comp := range info.Components {
		want := c.info.Components[index]
		if !jxrSameSampleEncoding(comp, want) || comp.XStep != want.XStep || comp.YStep != want.YStep {
			return fmt.Errorf("%w: color converter component mismatch", ErrInvalid)
		}
	}
	return nil
}

// checkStripNeighbors 校验当前行带与可选相邻上下行带的兼容性、分量行宽一致、YStep对齐及一致色度相位
// 入参: prev 上方行带, curr 当前行带, next 下方行带
// 返回: error 不兼容或无效参数错误
func (c *ColorConverter) checkStripNeighbors(prev, curr, next *Raster) error {
	if err := c.checkSource(curr); err != nil {
		return err
	}
	width, height := curr.Bounds().Dx(), curr.Bounds().Dy()
	hasNeighbor := prev != nil || next != nil
	if hasNeighbor && !c.info.Bounds.Empty() && width != c.info.Bounds.Dx() {
		return fmt.Errorf("%w: color converter horizontal strip width mismatch", ErrInvalid)
	}
	for _, comp := range curr.info.Components {
		if comp.Bounds.Dx() <= 0 || comp.Bounds.Dy() <= 0 {
			return fmt.Errorf("%w: color converter strip component bounds", ErrInvalid)
		}
		if hasNeighbor && (height%int(comp.YStep) != 0 || comp.Bounds.Dy() != height/int(comp.YStep)) {
			return fmt.Errorf("%w: color converter strip vertical step alignment", ErrInvalid)
		}
	}
	for _, neighbor := range [2]*Raster{prev, next} {
		if neighbor == nil {
			continue
		}
		if err := c.checkSource(neighbor); err != nil {
			return err
		}
		if neighbor.Bounds().Dx() != width {
			return fmt.Errorf("%w: color converter strip width mismatch", ErrInvalid)
		}
		nHeight := neighbor.Bounds().Dy()
		for index, comp := range neighbor.info.Components {
			currComp := curr.info.Components[index]
			if !jxrSharedChromaPhase(comp, currComp) {
				return fmt.Errorf("%w: color converter strip chroma phase mismatch", ErrInvalid)
			}
			if comp.Bounds.Dx() != currComp.Bounds.Dx() || comp.Bounds.Dy() <= 0 {
				return fmt.Errorf("%w: color converter strip component width mismatch", ErrInvalid)
			}
			if nHeight%int(comp.YStep) != 0 || comp.Bounds.Dy() != nHeight/int(comp.YStep) {
				return fmt.Errorf("%w: color converter strip neighbor vertical step alignment", ErrInvalid)
			}
		}
	}
	return nil
}

// checkStripRegionItem 校验单个条带区域与原生样本尺寸、边界及分量采样步长对齐一致
// 入参: item 待校验条带区域
// 返回: error 条带区域、样本或步长不合法错误
func (c *ColorConverter) checkStripRegionItem(item StripRegion) error {
	if err := c.checkSource(item.Raster); err != nil {
		return err
	}
	bounds := item.Raster.Bounds()
	if item.Region.Empty() || item.Region.Min.X < 0 || item.Region.Min.Y < 0 || item.Region.Dx() != bounds.Dx() || item.Region.Dy() != bounds.Dy() {
		return fmt.Errorf("%w: color converter strip region mismatch", ErrInvalid)
	}
	if !c.info.Bounds.Empty() && !item.Region.In(c.info.Bounds) {
		return fmt.Errorf("%w: color converter strip region out of bounds", ErrInvalid)
	}
	for _, comp := range item.Raster.info.Components {
		sx, sy := int(comp.XStep), int(comp.YStep)
		if item.Region.Min.X%sx != 0 || item.Region.Min.Y%sy != 0 || item.Region.Dx()%sx != 0 || item.Region.Dy()%sy != 0 || comp.Bounds.Dx() != item.Region.Dx()/sx || comp.Bounds.Dy() != item.Region.Dy()/sy {
			return fmt.Errorf("%w: color converter strip region step alignment", ErrInvalid)
		}
	}
	return nil
}

// resolveStripRegionNeighbors 根据显示区域精确贴边关系将prev与next解析为上下或左右邻带，自动适配正倒序水平带与四类竖直列带
// 入参: prev 前一邻带, curr 当前条带, next 后一邻带
// 返回: jxrStripNeighbors 已校验的上下或左右邻带, error 几何错位、重叠或混轴错误
func (c *ColorConverter) resolveStripRegionNeighbors(prev, curr, next StripRegion) (jxrStripNeighbors, error) {
	var neighbors jxrStripNeighbors
	if err := c.checkStripRegionItem(curr); err != nil {
		return neighbors, err
	}
	for _, item := range [2]StripRegion{prev, next} {
		if item.Raster == nil && item.Region.Empty() {
			continue
		}
		if item.Raster == nil || item.Region.Empty() {
			return jxrStripNeighbors{}, fmt.Errorf("%w: color converter incomplete strip neighbor", ErrInvalid)
		}
		if err := c.checkStripRegionItem(item); err != nil {
			return jxrStripNeighbors{}, err
		}
		for index, comp := range item.Raster.info.Components {
			if !jxrSharedChromaPhase(comp, curr.Raster.info.Components[index]) {
				return jxrStripNeighbors{}, fmt.Errorf("%w: color converter strip chroma phase mismatch", ErrInvalid)
			}
		}
		switch {
		case item.Region.Min.X == curr.Region.Min.X && item.Region.Max.X == curr.Region.Max.X && item.Region.Max.Y == curr.Region.Min.Y:
			if neighbors.top != nil {
				return jxrStripNeighbors{}, fmt.Errorf("%w: color converter duplicate top strip", ErrInvalid)
			}
			neighbors.top = item.Raster
		case item.Region.Min.X == curr.Region.Min.X && item.Region.Max.X == curr.Region.Max.X && item.Region.Min.Y == curr.Region.Max.Y:
			if neighbors.bottom != nil {
				return jxrStripNeighbors{}, fmt.Errorf("%w: color converter duplicate bottom strip", ErrInvalid)
			}
			neighbors.bottom = item.Raster
		case item.Region.Min.Y == curr.Region.Min.Y && item.Region.Max.Y == curr.Region.Max.Y && item.Region.Max.X == curr.Region.Min.X:
			if neighbors.left != nil {
				return jxrStripNeighbors{}, fmt.Errorf("%w: color converter duplicate left strip", ErrInvalid)
			}
			neighbors.left = item.Raster
		case item.Region.Min.Y == curr.Region.Min.Y && item.Region.Max.Y == curr.Region.Max.Y && item.Region.Min.X == curr.Region.Max.X:
			if neighbors.right != nil {
				return jxrStripNeighbors{}, fmt.Errorf("%w: color converter duplicate right strip", ErrInvalid)
			}
			neighbors.right = item.Raster
		default:
			return jxrStripNeighbors{}, fmt.Errorf("%w: color converter strip neighbor not adjacent", ErrInvalid)
		}
	}
	if (neighbors.top != nil || neighbors.bottom != nil) && (neighbors.left != nil || neighbors.right != nil) {
		return jxrStripNeighbors{}, fmt.Errorf("%w: color converter mixed strip neighbor axes", ErrInvalid)
	}
	return neighbors, nil
}

// convertStripRowNRGBA 执行八位非预乘sRGB RGBA逐行及上下跨带转换，含原生整数快路径
// 入参: ctx 已规范化Context, prev 上方行带, curr 当前行带, next 下方行带, y 目标行坐标, dst 目标八位RGBA缓冲
// 返回: error 参数、坐标、色彩、数值、变换或取消错误
func (c *ColorConverter) convertStripRowNRGBA(ctx context.Context, prev, curr, next *Raster, y int, dst []byte) error {
	if err := c.checkStripNeighbors(prev, curr, next); err != nil {
		return err
	}
	return c.convertStripNeighborsNRGBA(ctx, jxrStripNeighbors{top: prev, bottom: next}, curr, y, dst)
}

// convertStripNeighborsNRGBA 在已校验邻带几何上执行八位非预乘sRGB RGBA逐行及跨带转换
// 入参: ctx 已规范化Context, neighbors 上下或左右邻带, curr 当前条带, y 目标行坐标, dst 目标八位RGBA缓冲
// 返回: error 参数、坐标、色彩、数值、变换或取消错误
func (c *ColorConverter) convertStripNeighborsNRGBA(ctx context.Context, neighbors jxrStripNeighbors, curr *Raster, y int, dst []byte) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	row, width, height, err := prepareStripRowBounds(curr, y, len(dst), 4)
	if err != nil {
		return err
	}
	if c.transform == nil {
		if c.mapping.icc.fast8 != nil {
			if interleaved, ok := jxrFastICC8Layout(curr, curr.info, &c.mapping.icc); ok {
				jxrConvertICCFast8RowNRGBA(&c.mapping.icc, curr, interleaved, row, width, dst[:width*4])
				return ctx.Err()
			}
		} else if c.mapping.icc.canFastCLUTRow() {
			if precision, interleaved, ok := jxrFastICCCLUTLayout(curr, curr.info, &c.mapping.icc); ok {
				jxrConvertICCCLUTRowNRGBA(&c.mapping.icc, curr, precision, interleaved, row, width, dst[:width*4])
				return ctx.Err()
			}
		} else if c.mapping.icc.canFastMatrix16Row() {
			if interleaved, ok := jxrFastICCMatrix16Layout(curr, curr.info, &c.mapping.icc); ok {
				jxrConvertICCMatrix16RowNRGBA(&c.mapping.icc, curr, interleaved, row, width, dst[:width*4])
				return ctx.Err()
			}
		}
	}
	if c.filter == ResampleNearest && c.transform == nil && c.mapping.cicp.transfer == 0 && c.mapping.icc.channels == 0 {
		isRGBE := curr.info.ColorSpace == ColorRGB && curr.info.Components[0].Format == SampleRGBE
		if (!c.mapping.linear && !isRGBE && (curr.info.ColorSpace == ColorGray || curr.info.ColorSpace == ColorRGB)) ||
			(c.mapping.linear && isRGBE) {
			if err := curr.readRowNRGBA(y, dst); err == nil {
				return ctx.Err()
			}
		} else if !c.mapping.linear {
			if precision, interleaved, ok := canDisplayJXRDirect(curr, curr.info, c.mapping); ok && precision == 8 {
				displayJXRDirectCMYK8Row8(curr, curr.info.Alpha, interleaved, row, width, dst[:width*4])
				return ctx.Err()
			}
		}
	}
	return c.walkStripRowNeighbors(ctx, neighbors, curr, row, width, height, func(x int, values []float64, alpha float64) error {
		var r8, g8, b8 byte
		if c.transform != nil {
			red, green, blue, err := c.displayPixel(ctx, curr.info, values, alpha)
			if err != nil {
				return err
			}
			r8, g8, b8 = displayByte(red), displayByte(green), displayByte(blue)
		} else {
			var err error
			r8, g8, b8, err = c.mapping.colorBytes(ctx, curr.info, values, alpha)
			if err != nil {
				return err
			}
		}
		base := x * 4
		dst[base], dst[base+1], dst[base+2], dst[base+3] = r8, g8, b8, displayByte(alpha)
		return nil
	})
}

// convertStripRowNRGBA64 执行大端十六位非预乘sRGB RGBA逐行及上下跨带转换，含原生整数快路径
// 入参: ctx 已规范化Context, prev 上方行带, curr 当前行带, next 下方行带, y 目标行坐标, dst 目标十六位大端RGBA缓冲
// 返回: error 参数、坐标、色彩、数值、变换或取消错误
func (c *ColorConverter) convertStripRowNRGBA64(ctx context.Context, prev, curr, next *Raster, y int, dst []byte) error {
	if err := c.checkStripNeighbors(prev, curr, next); err != nil {
		return err
	}
	return c.convertStripNeighborsNRGBA64(ctx, jxrStripNeighbors{top: prev, bottom: next}, curr, y, dst)
}

// convertStripNeighborsNRGBA64 在已校验邻带几何上执行大端十六位非预乘sRGB RGBA逐行及跨带转换
// 入参: ctx 已规范化Context, neighbors 上下或左右邻带, curr 当前条带, y 目标行坐标, dst 目标十六位大端RGBA缓冲
// 返回: error 参数、坐标、色彩、数值、变换或取消错误
func (c *ColorConverter) convertStripNeighborsNRGBA64(ctx context.Context, neighbors jxrStripNeighbors, curr *Raster, y int, dst []byte) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	row, width, height, err := prepareStripRowBounds(curr, y, len(dst), 8)
	if err != nil {
		return err
	}
	if c.transform == nil {
		if c.mapping.icc.fast8 != nil {
			if interleaved, ok := jxrFastICC8Layout(curr, curr.info, &c.mapping.icc); ok {
				jxrConvertICCFast8RowNRGBA64(&c.mapping.icc, curr, interleaved, row, width, dst[:width*8])
				return ctx.Err()
			}
		} else if c.mapping.icc.canFastCLUTRow() {
			if precision, interleaved, ok := jxrFastICCCLUTLayout(curr, curr.info, &c.mapping.icc); ok {
				jxrConvertICCCLUTRowNRGBA64(&c.mapping.icc, curr, precision, interleaved, row, width, dst[:width*8])
				return ctx.Err()
			}
		} else if c.mapping.icc.canFastMatrix16Row() {
			if interleaved, ok := jxrFastICCMatrix16Layout(curr, curr.info, &c.mapping.icc); ok {
				jxrConvertICCMatrix16RowNRGBA64(&c.mapping.icc, curr, interleaved, row, width, dst[:width*8])
				return ctx.Err()
			}
		}
		if precision, interleaved, ok := canDisplayJXRDirect(curr, curr.info, c.mapping); ok {
			displayJXRDirectRow64(curr, curr.info, precision, interleaved, row, width, dst[:width*8])
			return ctx.Err()
		}
	}
	return c.walkStripRowNeighbors(ctx, neighbors, curr, row, width, height, func(x int, values []float64, alpha float64) error {
		var r16, g16, b16 uint16
		if c.transform != nil {
			red, green, blue, err := c.displayPixel(ctx, curr.info, values, alpha)
			if err != nil {
				return err
			}
			r16, g16, b16 = displayWord(red), displayWord(green), displayWord(blue)
		} else {
			var err error
			r16, g16, b16, err = c.mapping.colorWords(ctx, curr.info, values, alpha)
			if err != nil {
				return err
			}
		}
		a16 := displayWord(alpha)
		base := x * 8
		dst[base], dst[base+1], dst[base+2], dst[base+3], dst[base+4], dst[base+5], dst[base+6], dst[base+7] = byte(r16>>8), byte(r16), byte(g16>>8), byte(g16), byte(b16>>8), byte(b16), byte(a16>>8), byte(a16)
		return nil
	})
}

// convertStripRowLinear 执行未裁剪D65线性scRGB RGBA逐行及上下跨带转换
// 入参: ctx 已规范化Context, prev 上方行带, curr 当前行带, next 下方行带, y 目标行坐标, dst 目标线性scRGB浮点切片
// 返回: error 参数、坐标、色彩、数值、变换或取消错误
func (c *ColorConverter) convertStripRowLinear(ctx context.Context, prev, curr, next *Raster, y int, dst []float64) error {
	if err := c.checkStripNeighbors(prev, curr, next); err != nil {
		return err
	}
	return c.convertStripNeighborsLinear(ctx, jxrStripNeighbors{top: prev, bottom: next}, curr, y, dst)
}

// convertStripNeighborsLinear 在已校验邻带几何上执行未裁剪D65线性scRGB RGBA逐行及跨带转换
// 入参: ctx 已规范化Context, neighbors 上下或左右邻带, curr 当前条带, y 目标行坐标, dst 目标线性scRGB浮点切片
// 返回: error 参数、坐标、色彩、数值、变换或取消错误
func (c *ColorConverter) convertStripNeighborsLinear(ctx context.Context, neighbors jxrStripNeighbors, curr *Raster, y int, dst []float64) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	row, width, height, err := prepareStripRowBounds(curr, y, len(dst), 4)
	if err != nil {
		return err
	}
	if c.transform == nil {
		if c.mapping.icc.fast8 != nil {
			if interleaved, ok := jxrFastICC8Layout(curr, curr.info, &c.mapping.icc); ok {
				jxrConvertICCFast8RowLinear(&c.mapping.icc, curr, interleaved, row, width, dst[:width*4])
				return ctx.Err()
			}
		} else if c.mapping.icc.canFastCLUTRow() {
			if precision, interleaved, ok := jxrFastICCCLUTLayout(curr, curr.info, &c.mapping.icc); ok {
				jxrConvertICCCLUTRowLinear(&c.mapping.icc, curr, precision, interleaved, row, width, dst[:width*4])
				return ctx.Err()
			}
		} else if c.mapping.icc.canFastMatrix16Row() {
			if interleaved, ok := jxrFastICCMatrix16Layout(curr, curr.info, &c.mapping.icc); ok {
				jxrConvertICCMatrix16RowLinear(&c.mapping.icc, curr, interleaved, row, width, dst[:width*4])
				return ctx.Err()
			}
		}
	}
	return c.walkStripRowNeighbors(ctx, neighbors, curr, row, width, height, func(x int, values []float64, alpha float64) error {
		red, green, blue, err := c.linearPixel(ctx, curr.info, values, alpha)
		if err != nil {
			return err
		}
		base := x * 4
		dst[base], dst[base+1], dst[base+2], dst[base+3] = red, green, blue, alpha
		return nil
	})
}

// convertStripRowXYZ 执行D50 PCS XYZ与原透明度逐行及上下跨带转换
// 入参: ctx 已规范化Context, prev 上方行带, curr 当前行带, next 下方行带, y 目标行坐标, dst 目标D50 XYZ与Alpha浮点切片
// 返回: error 参数、坐标、色彩、数值、变换或取消错误
func (c *ColorConverter) convertStripRowXYZ(ctx context.Context, prev, curr, next *Raster, y int, dst []float64) error {
	if err := c.checkStripNeighbors(prev, curr, next); err != nil {
		return err
	}
	return c.convertStripNeighborsXYZ(ctx, jxrStripNeighbors{top: prev, bottom: next}, curr, y, dst)
}

// convertStripNeighborsXYZ 在已校验邻带几何上执行D50 PCS XYZ与原透明度逐行及跨带转换
// 入参: ctx 已规范化Context, neighbors 上下或左右邻带, curr 当前条带, y 目标行坐标, dst 目标D50 XYZ与Alpha浮点切片
// 返回: error 参数、坐标、色彩、数值、变换或取消错误
func (c *ColorConverter) convertStripNeighborsXYZ(ctx context.Context, neighbors jxrStripNeighbors, curr *Raster, y int, dst []float64) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	row, width, height, err := prepareStripRowBounds(curr, y, len(dst), 4)
	if err != nil {
		return err
	}
	return c.walkStripRowNeighbors(ctx, neighbors, curr, row, width, height, func(x int, values []float64, alpha float64) error {
		vx, vy, vz, err := c.xyzPixel(ctx, curr.info, values, alpha)
		if err != nil {
			return err
		}
		base := x * 4
		dst[base], dst[base+1], dst[base+2], dst[base+3] = vx, vy, vz, alpha
		return nil
	})
}

// walkStripRowNeighbors 在单行内为各分量执行零分配栈上采样并驱动逐像素输出回调，支持跨带边界读取上下或左右邻带色度
// 入参: ctx 已规范化Context, neighbors 上下或左右邻带, curr 当前条带, row 零起点行号, width,height 当前带尺寸, emit 单像素输出回调
// 返回: error 采样、色彩或取消错误
func (c *ColorConverter) walkStripRowNeighbors(ctx context.Context, neighbors jxrStripNeighbors, curr *Raster, row, width, height int, emit func(int, []float64, float64) error) error {
	count := len(curr.info.Components)
	var valueStorage [9]float64
	values := valueStorage[:]
	if count > len(valueStorage) {
		values = make([]float64, count)
	} else {
		values = values[:count]
	}
	horizontal := neighbors.left != nil || neighbors.right != nil
	firstRaster, secondRaster := neighbors.top, neighbors.bottom
	if horizontal {
		firstRaster, secondRaster = neighbors.left, neighbors.right
	}
	hasFirst, hasSecond := firstRaster != nil, secondRaster != nil
	useNearestFast := c.filter == ResampleNearest && !hasFirst && !hasSecond && curr.Bounds().Min == (image.Point{})
	var currStorage, firstStorage, secondStorage [9]Component
	var currComps, firstComps, secondComps []Component
	if !useNearestFast {
		if count > len(currStorage) {
			currComps = make([]Component, count)
			if hasFirst {
				firstComps = make([]Component, count)
			}
			if hasSecond {
				secondComps = make([]Component, count)
			}
		} else {
			currComps = currStorage[:count]
			if hasFirst {
				firstComps = firstStorage[:count]
			}
			if hasSecond {
				secondComps = secondStorage[:count]
			}
		}
		for index := range count {
			var err error
			currComps[index], err = curr.component(index)
			if err != nil {
				return err
			}
			if hasFirst {
				firstComps[index], err = firstRaster.component(index)
				if err != nil {
					return err
				}
			}
			if hasSecond {
				secondComps[index], err = secondRaster.component(index)
				if err != nil {
					return err
				}
			}
		}
	}
	for x := range width {
		if x&1023 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		if useNearestFast {
			if err := jxrDisplayNearestPixel(curr, x, row, values); err != nil {
				return err
			}
		} else {
			for index := range count {
				var firstComp, secondComp Component
				if hasFirst {
					firstComp = firstComps[index]
				}
				if hasSecond {
					secondComp = secondComps[index]
				}
				var err error
				values[index], err = displayJXRStripSampleNeighbors(firstComp, currComps[index], secondComp, hasFirst, hasSecond, horizontal, x, row, width, height, c.filter)
				if err != nil {
					return err
				}
			}
		}
		alpha := 1.0
		if curr.info.Alpha {
			alpha = values[curr.info.Channels]
		}
		if err := emit(x, values, alpha); err != nil {
			return err
		}
	}
	return ctx.Err()
}

// displayPixel 计算单个已采样像素的非预乘sRGB显示三通道值
// 入参: ctx 已规范化Context, info 源元数据, values 可复用样本切片, alpha 当前透明度
// 返回: float64 红、绿、蓝sRGB值, error 颜色、变换或取消错误
func (c *ColorConverter) displayPixel(ctx context.Context, info Info, values []float64, alpha float64) (float64, float64, float64, error) {
	if c.transform != nil {
		red, green, blue, err := c.transform(values[:info.Channels:info.Channels], alpha)
		if err != nil {
			return 0, 0, 0, jxrCallbackError{err: err}
		}
		if err := ctx.Err(); err != nil {
			return 0, 0, 0, err
		}
		return red, green, blue, nil
	}
	return c.mapping.color(ctx, info, values, alpha)
}

// linearPixel 计算单个已采样像素的未裁剪非预乘D65线性scRGB三通道值
// 入参: ctx 已规范化Context, info 源元数据, values 可复用样本切片, alpha 当前透明度
// 返回: float64 线性红、绿、蓝scRGB值, error 颜色、变换或取消错误
func (c *ColorConverter) linearPixel(ctx context.Context, info Info, values []float64, alpha float64) (float64, float64, float64, error) {
	if c.transform != nil {
		red, green, blue, err := c.transform(values[:info.Channels:info.Channels], alpha)
		if err != nil {
			return 0, 0, 0, jxrCallbackError{err: err}
		}
		if err := ctx.Err(); err != nil {
			return 0, 0, 0, err
		}
		return jxrCICPInverseTransfer(red, 13, true), jxrCICPInverseTransfer(green, 13, true), jxrCICPInverseTransfer(blue, 13, true), nil
	}
	return c.mapping.linearColor(ctx, info, values, alpha, c.mapping.linear, true)
}

// xyzPixel 计算单个已采样像素的D50 PCS XYZ三刺激值，ICC源省略末端XYZ到sRGB矩阵直出PCS XYZ
// 入参: ctx 已规范化Context, info 源元数据, values 可复用样本切片, alpha 当前透明度
// 返回: float64 D50三刺激值X、Y、Z, error 颜色、变换或取消错误
func (c *ColorConverter) xyzPixel(ctx context.Context, info Info, values []float64, alpha float64) (float64, float64, float64, error) {
	if c.transform == nil && c.mapping.icc.channels != 0 {
		if info.Premultiplied {
			if !(alpha > 0) || !geometryFinite(alpha) {
				return 0, 0, 0, nil
			}
			for index := range info.Channels {
				values[index] /= alpha
			}
		}
		return c.mapping.icc.xyzColor(ctx, values)
	}
	red, green, blue, err := c.linearPixel(ctx, info, values, alpha)
	if err != nil {
		return 0, 0, 0, err
	}
	xyz := jxrApplyColorMatrix(jxrSRGBToXYZD50, [3]float64{red, green, blue})
	return xyz[0], xyz[1], xyz[2], nil
}

// getJXRDisplayLineBuf 从复用池获取单行十六位暂存切片，减少流式色彩直出路径的临时堆分配
// 入参: n 所需元素个数
// 返回: []uint16 长度为n的工作切片, *[]uint16 归还用池句柄
func getJXRDisplayLineBuf(n int) ([]uint16, *[]uint16) {
	if cached := jxrDisplayLinePool.Get(); cached != nil {
		holder := cached.(*[]uint16)
		if cap(*holder) >= n {
			return (*holder)[:n], holder
		}
		jxrDisplayLinePool.Put(holder)
	}
	buf := make([]uint16, n)
	holder := &buf
	return buf, holder
}

// putJXRDisplayLineBuf 将有界容量的单行暂存切片归还至复用池
// 入参: holder 池句柄指针
func putJXRDisplayLineBuf(holder *[]uint16) {
	if holder == nil || cap(*holder) > 1<<20 {
		return
	}
	jxrDisplayLinePool.Put(holder)
}

// canDisplayJXRPremulDirect 检查原生图像是否满足无ICC/CICP、无线性、无子采样的预乘无符号整数直通显示条件
// 入参: raster 原生图像, info 图像元数据, mapping 已选显示映射
// 返回: uint8 分量位深, bool 是否为交织存储, bool 是否可走预乘快路径
func canDisplayJXRPremulDirect(raster *Raster, info Info, mapping jxrDisplayMapping) (uint8, bool, bool) {
	if raster == nil || mapping.linear || mapping.cicp.transfer != 0 || mapping.icc.channels != 0 || !info.Premultiplied || !info.Alpha {
		return 0, false, false
	}
	if info.ColorSpace != ColorGray && info.ColorSpace != ColorRGB {
		return 0, false, false
	}
	return jxrFastFullUnsignedLayout(raster, info)
}

// displayJXRPremulDirect 将预乘八位或十六位无符号灰度或RGB图像多核批量解预乘并输出至大端十六位NRGBA64图像
// 入参: ctx Context, raster 源原生图像, info 图像元数据, precision 分量位深, interleaved 是否交织存储, output 目标标准图像
// 返回: error 取消错误
func displayJXRPremulDirect(ctx context.Context, raster *Raster, info Info, precision uint8, interleaved bool, output *image.NRGBA64) error {
	width, height := output.Rect.Dx(), output.Rect.Dy()
	isGray := info.ColorSpace == ColorGray
	renderRow := func(y int) {
		rowBase := y * width
		dst := output.Pix[y*output.Stride : y*output.Stride+width*8]
		if isGray {
			if interleaved {
				src := raster.native.values[rowBase*2 : (rowBase+width)*2]
				displayJXRPremulRow64Slices(true, precision, src, nil, nil, src[1:], 2, width, dst)
				return
			}
			displayJXRPremulRow64Slices(true, precision, raster.planes[0].values[rowBase:rowBase+width], nil, nil, raster.planes[1].values[rowBase:rowBase+width], 1, width, dst)
			return
		}
		r0, g0, b0, a0, step := jxrExtractRGBRowSlices(raster, interleaved, y, width)
		displayJXRPremulRow64Slices(false, precision, r0, g0, b0, a0, step, width, dst)
	}
	minPixels := 32768
	if precision == 8 {
		minPixels = 131072
	}
	if height >= 32 && width*height >= minPixels {
		minRows := max(16, 32768/max(width, 1))
		workers, chunkRows, tasks := jxrMacroChunkPlan(height, minRows, normalizeJXRWorkers(0))
		if workers > 1 {
			return runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
				startY := task * chunkRows
				endY := min(startY+chunkRows, height)
				for y := startY; y < endY; y++ {
					if err := runCtx.Err(); err != nil {
						return err
					}
					renderRow(y)
				}
				return runCtx.Err()
			})
		}
	}
	for y := range height {
		if y&63 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		renderRow(y)
	}
	return ctx.Err()
}

// displayJXRPremulRow64Slices 对单行预乘无符号八位或十六位灰度或RGB样本执行与通用浮点路径逐位一致的解预乘并写入大端NRGBA64缓冲
// 入参: isGray 是否灰度, precision 分量位深, r0, g0, b0 颜色样本切片，灰度仅用r0, a0 透明度样本切片, step 像素步长, width 行宽, dst 目标大端十六位RGBA切片
func displayJXRPremulRow64Slices(isGray bool, precision uint8, r0, g0, b0, a0 []uint16, step, width int, dst []byte) {
	if width <= 0 {
		return
	}
	dst = dst[:width*8]
	_ = dst[width*8-1]
	last := (width - 1) * step
	_ = r0[last]
	_ = a0[last]
	if isGray {
		if precision == 8 {
			for x, si := 0, 0; x < width; x, si = x+1, si+step {
				a := byte(a0[si])
				if a == 0 {
					binary.BigEndian.PutUint64(dst[x*8:], 0)
					continue
				}
				c := byte(r0[si])
				var v uint64
				if a == 255 {
					v = uint64(c) * 0x0101
				} else {
					v = uint64(jxrUnpremul8To16[a][c])
				}
				av := uint64(a) * 0x0101
				binary.BigEndian.PutUint64(dst[x*8:], v<<48|v<<32|v<<16|av)
			}
			return
		}
		for x, si := 0, 0; x < width; x, si = x+1, si+step {
			a := a0[si]
			if a == 0 {
				binary.BigEndian.PutUint64(dst[x*8:], 0)
				continue
			}
			c := r0[si]
			var v uint64
			if a == 65535 {
				v = uint64(c)
			} else if c >= a {
				v = 65535
			} else if c != 0 {
				v = uint64(displayWord((float64(c) / 65535.0) / (float64(a) / 65535.0)))
			}
			binary.BigEndian.PutUint64(dst[x*8:], v<<48|v<<32|v<<16|uint64(a))
		}
		return
	}
	_ = g0[last]
	_ = b0[last]
	if precision == 8 {
		for x, si := 0, 0; x < width; x, si = x+1, si+step {
			a := byte(a0[si])
			if a == 0 {
				binary.BigEndian.PutUint64(dst[x*8:], 0)
				continue
			}
			rc, gc, bc := byte(r0[si]), byte(g0[si]), byte(b0[si])
			if a == 255 {
				rv, gv, bv := uint64(rc)*0x0101, uint64(gc)*0x0101, uint64(bc)*0x0101
				binary.BigEndian.PutUint64(dst[x*8:], rv<<48|gv<<32|bv<<16|0xffff)
				continue
			}
			tbl := &jxrUnpremul8To16[a]
			rv, gv, bv := uint64(tbl[rc]), uint64(tbl[gc]), uint64(tbl[bc])
			av := uint64(a) * 0x0101
			binary.BigEndian.PutUint64(dst[x*8:], rv<<48|gv<<32|bv<<16|av)
		}
		return
	}
	for x, si := 0, 0; x < width; x, si = x+1, si+step {
		a := a0[si]
		if a == 0 {
			binary.BigEndian.PutUint64(dst[x*8:], 0)
			continue
		}
		rc, gc, bc := r0[si], g0[si], b0[si]
		if a == 65535 {
			binary.BigEndian.PutUint64(dst[x*8:], uint64(rc)<<48|uint64(gc)<<32|uint64(bc)<<16|0xffff)
			continue
		}
		af := float64(a) / 65535.0
		var rv, gv, bv uint64
		if rc >= a {
			rv = 65535
		} else if rc != 0 {
			rv = uint64(displayWord((float64(rc) / 65535.0) / af))
		}
		if gc >= a {
			gv = 65535
		} else if gc != 0 {
			gv = uint64(displayWord((float64(gc) / 65535.0) / af))
		}
		if bc >= a {
			bv = 65535
		} else if bc != 0 {
			bv = uint64(displayWord((float64(bc) / 65535.0) / af))
		}
		binary.BigEndian.PutUint64(dst[x*8:], rv<<48|gv<<32|bv<<16|uint64(a))
	}
}

// canDisplayJXRCICPDirect 检查原生图像是否满足非HDR CICP无符号灰度或RGB整行批处理显示条件
// 入参: raster 原生图像, info 图像元数据, mapping 已选显示映射
// 返回: uint8 分量位深, bool 是否为交织存储, bool 是否可走CICP整行快路径
func canDisplayJXRCICPDirect(raster *Raster, info Info, mapping jxrDisplayMapping) (uint8, bool, bool) {
	if raster == nil || mapping.cicp.transfer == 0 || mapping.cicp.transfer == 16 || mapping.cicp.transfer == 18 || info.Premultiplied {
		return 0, false, false
	}
	if info.ColorSpace != ColorGray && info.ColorSpace != ColorRGB {
		return 0, false, false
	}
	return jxrFastFullUnsignedLayout(raster, info)
}

// buildJXRCICPFastTable 为八位无符号非HDR CICP灰度或RGB预建一维查表
// 入参: isGray 是否灰度, display CICP显示参数指针
// 返回: jxrCICPFastTable 预建一维查表
func buildJXRCICPFastTable(isGray bool, display *jxrCICPColorDisplay) jxrCICPFastTable {
	var table jxrCICPFastTable
	if isGray {
		table.directWord = true
		for i := range 256 {
			v := (jxrByteToFloat64[i] - display.offset[0]) * display.scale[0]
			if display.transfer != jxrCICPDirectSRGB {
				v = displayLinear(jxrCICPInverseTransfer(v, display.transfer, false))
			}
			table.grayWord[i] = displayWord(v)
		}
		return table
	}
	isIdent := display.matrix == [3][3]float64{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}
	if display.transfer == jxrCICPDirectSRGB {
		table.directWord = true
		for c := range 3 {
			for i := range 256 {
				v := (jxrByteToFloat64[i] - display.offset[c]) * display.scale[c]
				table.rgbWord[c][i] = displayWord(v)
			}
		}
		return table
	}
	if isIdent {
		table.directWord = true
		for c := range 3 {
			for i := range 256 {
				v := (jxrByteToFloat64[i] - display.offset[c]) * display.scale[c]
				table.rgbWord[c][i] = displayLinearWord(jxrCICPInverseTransfer(v, display.transfer, false))
			}
		}
		return table
	}
	for c := range 3 {
		for i := range 256 {
			v := (jxrByteToFloat64[i] - display.offset[c]) * display.scale[c]
			table.rgbLin[c][i] = jxrCICPInverseTransfer(v, display.transfer, false)
		}
	}
	return table
}

// displayJXRCICPDirect 对满采样无符号非HDR CICP灰度或RGB图像执行多核整行批量显示转换
// 入参: ctx 已规范化Context, raster 源图像, info 图像元数据, display CICP显示参数指针, precision 分量位深, interleaved 是否交织存储, output 目标十六位标准图像
// 返回: error 取消错误
func displayJXRCICPDirect(ctx context.Context, raster *Raster, info Info, display *jxrCICPColorDisplay, precision uint8, interleaved bool, output *image.NRGBA64) error {
	width, height := output.Rect.Dx(), output.Rect.Dy()
	isGray := info.ColorSpace == ColorGray
	var table jxrCICPFastTable
	var lut *jxrCICPFastTable
	if precision == 8 {
		table = buildJXRCICPFastTable(isGray, display)
		lut = &table
	}
	renderRow := func(y int) {
		rowBase := y * width
		dst := output.Pix[y*output.Stride : y*output.Stride+width*8]
		if isGray {
			var g0, a0 []uint16
			step := 1
			if interleaved {
				if info.Alpha {
					step = 2
				}
				src := raster.native.values[rowBase*step : (rowBase+width)*step]
				g0 = src
				if info.Alpha {
					a0 = src[1:]
				}
			} else {
				g0 = raster.planes[0].values[rowBase : rowBase+width]
				if info.Alpha {
					a0 = raster.planes[1].values[rowBase : rowBase+width]
				}
			}
			displayJXRCICPRow64Slices(true, precision, display, lut, g0, nil, nil, a0, step, width, dst)
			return
		}
		r0, g0, b0, a0, step := jxrExtractRGBRowSlices(raster, interleaved, y, width)
		displayJXRCICPRow64Slices(false, precision, display, lut, r0, g0, b0, a0, step, width, dst)
	}
	minPixels := 16384
	if lut != nil && lut.directWord {
		minPixels = 262144
	}
	if height >= 32 && width*height >= minPixels {
		minRows := max(16, 16384/max(width, 1))
		workers, chunkRows, tasks := jxrMacroChunkPlan(height, minRows, normalizeJXRWorkers(0))
		if workers > 1 {
			return runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
				startY := task * chunkRows
				endY := min(startY+chunkRows, height)
				for y := startY; y < endY; y++ {
					if err := runCtx.Err(); err != nil {
						return err
					}
					renderRow(y)
				}
				return runCtx.Err()
			})
		}
	}
	for y := range height {
		if y&31 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		renderRow(y)
	}
	return ctx.Err()
}

// displayJXRCICPRow64Slices 将单行无符号八位或十六位非HDR CICP灰度或RGB批量转换为大端十六位NRGBA64字节
// 入参: isGray 是否灰度, precision 分量位深, display CICP显示参数指针, lut 八位预建查表指针, r0, g0, b0 颜色样本切片，灰度仅用r0, a0 可选透明度样本切片, step 像素步长, width 行宽, dst 目标大端十六位RGBA切片
func displayJXRCICPRow64Slices(isGray bool, precision uint8, display *jxrCICPColorDisplay, lut *jxrCICPFastTable, r0, g0, b0, a0 []uint16, step, width int, dst []byte) {
	if width <= 0 {
		return
	}
	dst = dst[:width*8]
	_ = dst[width*8-1]
	last := (width - 1) * step
	_ = r0[last]
	if a0 != nil {
		_ = a0[last]
	}
	if isGray {
		if precision == 8 && lut != nil {
			if a0 == nil {
				for x, si := 0, 0; x < width; x, si = x+1, si+step {
					v := uint64(lut.grayWord[byte(r0[si])])
					binary.BigEndian.PutUint64(dst[x*8:], v<<48|v<<32|v<<16|0xffff)
				}
				return
			}
			for x, si := 0, 0; x < width; x, si = x+1, si+step {
				v := uint64(lut.grayWord[byte(r0[si])])
				av := uint64(byte(a0[si])) * 0x0101
				binary.BigEndian.PutUint64(dst[x*8:], v<<48|v<<32|v<<16|av)
			}
			return
		}
		off0, sc0, tr := display.offset[0], display.scale[0], display.transfer
		for x, si := 0, 0; x < width; x, si = x+1, si+step {
			v := (float64(r0[si])/65535.0 - off0) * sc0
			var w uint64
			if tr == jxrCICPDirectSRGB {
				w = uint64(displayWord(v))
			} else {
				w = uint64(displayLinearWord(jxrCICPInverseTransfer(v, tr, false)))
			}
			av := uint64(0xffff)
			if a0 != nil {
				av = uint64(a0[si])
			}
			binary.BigEndian.PutUint64(dst[x*8:], w<<48|w<<32|w<<16|av)
		}
		return
	}
	_ = g0[last]
	_ = b0[last]
	if precision == 8 && lut != nil && lut.directWord {
		if a0 == nil {
			for x, si := 0, 0; x < width; x, si = x+1, si+step {
				rv, gv, bv := uint64(lut.rgbWord[0][byte(r0[si])]), uint64(lut.rgbWord[1][byte(g0[si])]), uint64(lut.rgbWord[2][byte(b0[si])])
				binary.BigEndian.PutUint64(dst[x*8:], rv<<48|gv<<32|bv<<16|0xffff)
			}
			return
		}
		for x, si := 0, 0; x < width; x, si = x+1, si+step {
			rv, gv, bv := uint64(lut.rgbWord[0][byte(r0[si])]), uint64(lut.rgbWord[1][byte(g0[si])]), uint64(lut.rgbWord[2][byte(b0[si])])
			av := uint64(byte(a0[si])) * 0x0101
			binary.BigEndian.PutUint64(dst[x*8:], rv<<48|gv<<32|bv<<16|av)
		}
		return
	}
	var cx, cy, cz [jxrICCRowChunk]float64
	tr := display.transfer
	off0, off1, off2 := display.offset[0], display.offset[1], display.offset[2]
	sc0, sc1, sc2 := display.scale[0], display.scale[1], display.scale[2]
	is8 := precision == 8
	for start := 0; start < width; start += jxrICCRowChunk {
		n := min(jxrICCRowChunk, width-start)
		if is8 && lut != nil {
			for i := range n {
				si := (start + i) * step
				cx[i] = lut.rgbLin[0][byte(r0[si])]
				cy[i] = lut.rgbLin[1][byte(g0[si])]
				cz[i] = lut.rgbLin[2][byte(b0[si])]
			}
		} else if tr == jxrCICPDirectSRGB {
			for i := range n {
				si := (start + i) * step
				rv := uint64(displayWord((float64(r0[si])/65535.0 - off0) * sc0))
				gv := uint64(displayWord((float64(g0[si])/65535.0 - off1) * sc1))
				bv := uint64(displayWord((float64(b0[si])/65535.0 - off2) * sc2))
				av := uint64(0xffff)
				if a0 != nil {
					av = uint64(a0[si])
				}
				binary.BigEndian.PutUint64(dst[(start+i)*8:], rv<<48|gv<<32|bv<<16|av)
			}
			continue
		} else {
			for i := range n {
				si := (start + i) * step
				cx[i] = jxrCICPInverseTransfer((float64(r0[si])/65535.0-off0)*sc0, tr, false)
				cy[i] = jxrCICPInverseTransfer((float64(g0[si])/65535.0-off1)*sc1, tr, false)
				cz[i] = jxrCICPInverseTransfer((float64(b0[si])/65535.0-off2)*sc2, tr, false)
			}
		}
		jxrMat3RowF64(cx[:n], cy[:n], cz[:n], &display.matrix, n)
		if a0 == nil {
			for i := range n {
				rv, gv, bv := uint64(displayLinearWord(cx[i])), uint64(displayLinearWord(cy[i])), uint64(displayLinearWord(cz[i]))
				binary.BigEndian.PutUint64(dst[(start+i)*8:], rv<<48|gv<<32|bv<<16|0xffff)
			}
		} else if is8 {
			for i := range n {
				rv, gv, bv := uint64(displayLinearWord(cx[i])), uint64(displayLinearWord(cy[i])), uint64(displayLinearWord(cz[i]))
				av := uint64(byte(a0[(start+i)*step])) * 0x0101
				binary.BigEndian.PutUint64(dst[(start+i)*8:], rv<<48|gv<<32|bv<<16|av)
			}
		} else {
			for i := range n {
				rv, gv, bv := uint64(displayLinearWord(cx[i])), uint64(displayLinearWord(cy[i])), uint64(displayLinearWord(cz[i]))
				av := uint64(a0[(start+i)*step])
				binary.BigEndian.PutUint64(dst[(start+i)*8:], rv<<48|gv<<32|bv<<16|av)
			}
		}
	}
}

// decodeDisplayDirect 在满足无旋转条件时跳过中间Raster直接重建为紧凑八位或十六位标准图像，支持预乘、独立透明度、ICC与非HDR CICP
// 入参: ctx 已规范化Context, mapping 已选显示映射, target 目标图像格式常量
// 返回: image.Image 独立显示图像, bool 是否已由直出快路径完成, error 数据、数值或取消错误
func (d *Decoder) decodeDisplayDirect(ctx context.Context, mapping jxrDisplayMapping, target uint8) (image.Image, bool, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed {
		return nil, false, ErrClosed
	}
	if err := ctx.Err(); err != nil {
		return nil, false, err
	}
	if len(d.data) == 0 || d.source.container.uncompressed || d.source.container.transform != 0 {
		return nil, false, nil
	}
	info := d.info
	bounds := info.Bounds
	if bounds.Empty() || bounds.Min != (image.Point{}) {
		return nil, false, nil
	}
	stride := info.Channels
	if info.Alpha {
		stride++
	}
	if len(info.Components) != stride {
		return nil, false, nil
	}
	c := &d.source.container
	h, p := &d.source.primary.header, &d.source.primary.primary
	mode := 0
	directMode := jxrDirectModeNone
	prec := info.Components[0].Precision
	if mapping.icc.channels != 0 {
		if info.Premultiplied || c.format.number != jxrUnsigned || (h.depth != 1 && (h.depth != 2 || p.shift != 0)) {
			return nil, false, nil
		}
		if mapping.icc.fast8 != nil && info.ColorSpace == ColorRGB && info.Channels == 3 && h.color == 7 && (p.color == 3 || p.color == 1 || p.color == 2) && p.channels == 3 && h.depth == 1 && prec == 8 {
			mode, directMode = 1, jxrDirectModeICCFast8
		} else if mapping.icc.canFastCLUTRow() && mapping.icc.channels == info.Channels && (prec == 8 || prec == 16) {
			if info.ColorSpace == ColorRGB && h.color == 7 && (p.color == 3 || p.color == 1 || p.color == 2) && p.channels == 3 {
				mode, directMode = 1, jxrDirectModeICCCLUT
			} else if (info.ColorSpace == ColorCMYK || info.ColorSpace == ColorCMYKDirect) && (h.color == 4 || h.color == 5) && p.color == 4 && p.channels == 4 {
				mode, directMode = 1, jxrDirectModeICCCLUT
			}
		} else if mapping.icc.canFastMatrix16Row() && info.ColorSpace == ColorRGB && info.Channels == 3 && h.color == 7 && (p.color == 3 || p.color == 1 || p.color == 2) && p.channels == 3 && prec == 16 {
			mode, directMode = 1, jxrDirectModeICCMatrix16
		}
	} else if mapping.cicp.transfer != 0 {
		if mapping.cicp.transfer == 16 || mapping.cicp.transfer == 18 || info.Premultiplied || c.format.number != jxrUnsigned || (h.depth != 1 && (h.depth != 2 || p.shift != 0)) {
			return nil, false, nil
		}
		if info.ColorSpace == ColorGray && h.color == 0 && p.color == 0 && p.channels == 1 && info.Channels == 1 && (prec == 8 || prec == 16) {
			mode, directMode = 1, jxrDirectModeCICP
		} else if info.ColorSpace == ColorRGB && h.color == 7 && (p.color == 3 || p.color == 1 || p.color == 2) && p.channels == 3 && info.Channels == 3 && (prec == 8 || prec == 16) {
			mode, directMode = 1, jxrDirectModeCICP
		}
	} else if info.Premultiplied {
		if mapping.linear || !info.Alpha || c.format.number != jxrUnsigned || (h.depth != 1 && (h.depth != 2 || p.shift != 0)) {
			return nil, false, nil
		}
		if info.ColorSpace == ColorGray && h.color == 0 && p.color == 0 && p.channels == 1 && info.Channels == 1 && (prec == 8 || prec == 16) {
			mode, directMode = 1, jxrDirectModePremul
		} else if info.ColorSpace == ColorRGB && h.color == 7 && (p.color == 3 || p.color == 1 || p.color == 2) && p.channels == 3 && info.Channels == 3 && (prec == 8 || prec == 16) {
			mode, directMode = 1, jxrDirectModePremul
		}
	} else if !mapping.linear && c.format.number == jxrUnsigned && (h.depth == 1 || (h.depth == 2 && p.shift == 0)) {
		switch info.ColorSpace {
		case ColorGray:
			if h.color == 0 && p.color == 0 && p.channels == 1 && info.Channels == 1 && (prec == 8 || prec == 16) {
				mode = 1
			}
		case ColorRGB:
			if h.color == 7 && (p.color == 3 || p.color == 1 || p.color == 2) && p.channels == 3 && info.Channels == 3 && (prec == 8 || prec == 16) {
				mode = 1
			}
		case ColorCMYK, ColorCMYKDirect:
			if (h.color == 4 || h.color == 5) && p.color == 4 && p.channels == 4 && info.Channels == 4 && h.depth == 1 && prec == 8 {
				mode = 1
			}
		}
	} else if c.format.number == jxrFloat && h.depth == 7 && p.mantissa <= 23 && prec == 32 {
		switch info.ColorSpace {
		case ColorGray:
			if h.color == 0 && p.color == 0 && p.channels == 1 && info.Channels == 1 {
				mode = 2
			}
		case ColorRGB:
			if h.color == 7 && p.color == 3 && p.channels == 3 && info.Channels == 3 {
				mode = 2
			}
		}
	}
	if mode == 0 {
		return nil, false, nil
	}
	if mode == 1 {
		for _, comp := range info.Components {
			if comp.Format != SampleUnsigned || comp.Inverted || comp.Precision != prec ||
				comp.XStep != 1 || comp.YStep != 1 ||
				jxrEffectiveOffset(comp.XOffset, comp.XStep, comp.XPositionKnown) != 0 ||
				jxrEffectiveOffset(comp.YOffset, comp.YStep, comp.YPositionKnown) != 0 ||
				comp.Bounds != bounds {
				return nil, false, nil
			}
		}
	} else if mode == 2 {
		for _, comp := range info.Components {
			if comp.Format != SampleFloat || comp.Inverted || comp.Precision != 32 ||
				comp.XStep != 1 || comp.YStep != 1 ||
				jxrEffectiveOffset(comp.XOffset, comp.XStep, comp.XPositionKnown) != 0 ||
				jxrEffectiveOffset(comp.YOffset, comp.YStep, comp.YPositionKnown) != 0 ||
				comp.Bounds != bounds {
				return nil, false, nil
			}
		}
	}
	if directMode != jxrDirectModeNone {
		target = jxrDisplayTargetNRGBA64
	}
	coeffWork := d.source.primary.coefficientWork()
	alphaWork := uint64(0)
	if d.source.alpha != nil {
		alphaWork = d.source.alpha.coefficientWork()
	}
	if coeffWork == ^uint64(0) || (d.source.alpha != nil && (alphaWork == ^uint64(0) || alphaWork > ^uint64(0)-coeffWork)) || coeffWork+alphaWork > jxrFullParallelMaxCoeffWork {
		if mode == 1 {
			return d.decodeDisplayDirectStreaming(ctx, &mapping, target, directMode, prec)
		}
		return nil, false, nil
	}
	d.bindInputContext(ctx)
	defer d.bindInputContext(nil)
	state, views, alphaView, alphaState, alphaHeader, alphaPlane, err := decodeJXRSeparateStreamsParallel(ctx, &d.source.primary, d.source.alpha, c.image, c.alpha, d.workers)
	if err != nil {
		return nil, true, err
	}
	defer state.release()
	if alphaState != nil {
		defer alphaState.release()
	}
	if info.Alpha != (alphaView != nil) {
		return nil, false, nil
	}
	if mode == 1 {
		if directMode != jxrDirectModeNone {
			return d.decodeDisplayDirectMapped(ctx, state, views, alphaView, alphaHeader, alphaPlane, &mapping, directMode, prec)
		}
		if target != jxrDisplayTargetNRGBA64 {
			return d.decodeDisplayDirect8(ctx, state, views, alphaView, alphaHeader, alphaPlane, target)
		}
		return d.decodeDisplayDirectUnsigned(ctx, state, views, alphaView, alphaHeader, alphaPlane, prec == 8)
	}
	return d.decodeDisplayDirectFloat32(ctx, state, views, alphaView, alphaHeader, alphaPlane, mapping.linear)
}

// decodeDisplayDirectMapped 将已重建的无符号整数系数视图经L1行级缓冲直接完成预乘、ICC或非HDR CICP转换并输出为*image.NRGBA64
// 入参: ctx Context, state 主码流重建状态, views 主分量视图, alphaView 可选透明度视图, alphaHeader 透明度头, alphaPlane 透明度平面, mapping 色彩映射, directMode 色彩直出模式, prec 分量位深
// 返回: *image.NRGBA64 目标显示图像, bool 是否已由直出路径完成, error 数值范围或取消错误
func (d *Decoder) decodeDisplayDirectMapped(ctx context.Context, state *jxrCoefficientImage, views []jxrComponentView, alphaView *jxrComponentView, alphaHeader *jxrHeader, alphaPlane *jxrCoefficients, mapping *jxrDisplayMapping, directMode, prec uint8) (*image.NRGBA64, bool, error) {
	c := &d.source.container
	h, p := &state.header, &state.primary.plane
	w, ht := int(c.width), int(c.height)
	left, top := int(h.left), int(h.top)
	upsampled := h.color == 7 && (p.color == 1 || p.color == 2)
	var layout jxrUnsignedViewLayout
	var spec jxrUnsignedFastSpec
	var uLayout jxrUpsampledViewLayout
	if upsampled {
		var ok bool
		uLayout, ok = checkJXRUpsampledFast(h, p, jxrUnsigned, 3, views, left, top, w, ht)
		if !ok {
			return nil, false, nil
		}
	} else {
		var specOK, viewOK bool
		spec, specOK = makeJXRUnsignedFastSpec(h, p, jxrUnsigned, c.format.channels, false)
		layout, viewOK = checkJXRUnsignedViews(views, spec.inChannels, left, top, w, ht)
		if !specOK || !viewOK {
			return nil, false, nil
		}
	}
	var aLayout jxrUnsignedViewLayout
	var aSpec jxrUnsignedFastSpec
	aLeft, aTop := 0, 0
	hasAlpha := alphaView != nil
	if hasAlpha {
		if alphaPlane == nil || alphaPlane.plane.color != 0 || alphaPlane.plane.channels != 1 {
			return nil, false, nil
		}
		if alphaHeader.depth != 1 && (alphaHeader.depth != 2 || alphaPlane.plane.shift != 0) {
			return nil, false, nil
		}
		aLeft, aTop = int(alphaHeader.left), int(alphaHeader.top)
		var aSpecOK, aViewOK bool
		aSpec, aSpecOK = makeJXRUnsignedFastSpec(alphaHeader, &alphaPlane.plane, jxrUnsigned, 1, true)
		aLayout, aViewOK = checkJXRUnsignedViews([]jxrComponentView{*alphaView}, 1, aLeft, aTop, w, ht)
		if !aSpecOK || !aViewOK {
			return nil, false, nil
		}
	}
	var cicpTable jxrCICPFastTable
	var cicpLUT *jxrCICPFastTable
	if directMode == jxrDirectModeCICP && prec == 8 {
		cicpTable = buildJXRCICPFastTable(h.color == 0, &mapping.cicp)
		cicpLUT = &cicpTable
	}
	outCh := c.format.channels
	bufPlanes := outCh
	if hasAlpha {
		bufPlanes++
	}
	output := image.NewNRGBA64(image.Rect(0, 0, w, ht))
	scale8 := prec == 8
	isGray := h.color == 0
	runRows := func(runCtx context.Context, startY, endY int) error {
		lineBuf, holder := getJXRDisplayLineBuf(w * bufPlanes)
		defer putJXRDisplayLineBuf(holder)
		c0 := lineBuf[:w]
		var c1, c2, c3, aRow []uint16
		if outCh > 1 {
			c1 = lineBuf[w : 2*w]
		}
		if outCh > 2 {
			c2 = lineBuf[2*w : 3*w]
		}
		if outCh > 3 {
			c3 = lineBuf[3*w : 4*w]
		}
		if hasAlpha {
			aRow = lineBuf[outCh*w : (outCh+1)*w]
		}
		for y := startY; y < endY; y++ {
			if err := runCtx.Err(); err != nil {
				return err
			}
			for start := 0; start < w; start += 1024 {
				if start > 0 {
					if err := runCtx.Err(); err != nil {
						return err
					}
				}
				seg := min(1024, w-start)
				if upsampled {
					if err := jxrWriteUpsampledPlanarRow(&uLayout, y+top, left+start, seg, start, 1, c0, c1, c2); err != nil {
						return err
					}
				} else {
					var d1, d2, d3 []uint16
					if c1 != nil {
						d1 = c1[start:]
					}
					if c2 != nil {
						d2 = c2[start:]
					}
					if c3 != nil {
						d3 = c3[start:]
					}
					if err := jxrWriteUnsignedPlanarRow(&spec, layout, y+top, left+start, seg, c0[start:], d1, d2, d3); err != nil {
						return err
					}
				}
				if hasAlpha {
					if err := jxrWriteUnsignedPlanarRow(&aSpec, aLayout, y+aTop, aLeft+start, seg, aRow[start:], nil, nil, nil); err != nil {
						return err
					}
				}
			}
			pixRow := output.Pix[y*output.Stride : y*output.Stride+w*8]
			switch directMode {
			case jxrDirectModePremul:
				displayJXRPremulRow64Slices(isGray, prec, c0, c1, c2, aRow, 1, w, pixRow)
			case jxrDirectModeICCFast8:
				mapping.icc.convertRowNRGBA64(c0, c1, c2, aRow, 1, w, pixRow)
			case jxrDirectModeICCCLUT:
				mapping.icc.convertRowCLUTNRGBA64(c0, c1, c2, c3, aRow, 1, w, scale8, pixRow)
			case jxrDirectModeICCMatrix16:
				mapping.icc.convertRowMatrix16NRGBA64(c0, c1, c2, aRow, 1, w, pixRow)
			case jxrDirectModeCICP:
				displayJXRCICPRow64Slices(isGray, prec, &mapping.cicp, cicpLUT, c0, c1, c2, aRow, 1, w, pixRow)
			}
		}
		return runCtx.Err()
	}
	var err error
	if d.workers > 1 && ht >= 32 && w*ht >= 16384 {
		workers, chunkRows, tasks := jxrMacroChunkPlan(ht, 16, d.workers)
		err = runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
			startY := task * chunkRows
			return runRows(runCtx, startY, min(startY+chunkRows, ht))
		})
	} else {
		err = runRows(ctx, 0, ht)
	}
	if err != nil {
		return nil, true, err
	}
	return output, true, ctx.Err()
}

// decodeDisplayDirect8 将已重建的八位无符号整数系数视图直接融合输出为*image.Gray、*image.RGBA或*image.NRGBA图像
// 入参: ctx Context, state 主码流重建状态, views 主分量视图, alphaView 可选透明度视图, alphaHeader 透明度头, alphaPlane 透明度平面, target 目标八位格式常量
// 返回: image.Image 紧凑八位标准图像, bool 是否已由直出快路径完成, error 数值范围或取消错误
func (d *Decoder) decodeDisplayDirect8(ctx context.Context, state *jxrCoefficientImage, views []jxrComponentView, alphaView *jxrComponentView, alphaHeader *jxrHeader, alphaPlane *jxrCoefficients, target uint8) (image.Image, bool, error) {
	c := &d.source.container
	h, p := &state.header, &state.primary.plane
	if h.color == 7 && (p.color == 1 || p.color == 2) {
		return d.decodeDisplayDirect8Upsampled(ctx, state, views, alphaView, alphaHeader, alphaPlane, target)
	}
	w, ht := int(c.width), int(c.height)
	left, top := int(h.left), int(h.top)
	layout, ok := checkJXRUnsignedViews(views, p.channels, left, top, w, ht)
	if !ok {
		return nil, false, nil
	}
	var aLayout jxrUnsignedViewLayout
	var aLeft, aTop int
	var aOff, aRound, aHigh int64
	var aScale uint8
	if alphaView != nil {
		if alphaPlane == nil || alphaHeader.depth != 1 || alphaPlane.plane.color != 0 || alphaPlane.plane.channels != 1 {
			return nil, false, nil
		}
		aLeft, aTop = int(alphaHeader.left), int(alphaHeader.top)
		var aOK bool
		aLayout, aOK = checkJXRUnsignedViews([]jxrComponentView{*alphaView}, 1, aLeft, aTop, w, ht)
		if !aOK {
			return nil, false, nil
		}
		aOff, _, aRound, aHigh, aScale = jxrUnsignedFastParams(1, alphaPlane.plane.scaled)
	}
	off, _, round, high, scale := jxrUnsignedFastParams(1, p.scaled)
	data, vStride, vCols, vOffset := layout.data, layout.stride, layout.cols, layout.offset
	aData, aStride, aCols, aOffset := aLayout.data, aLayout.stride, aLayout.cols, aLayout.offset
	rect := image.Rect(0, 0, w, ht)
	var output image.Image
	var pix []byte
	var rowStride int
	switch target {
	case jxrDisplayTargetGray8:
		out := image.NewGray(rect)
		output, pix, rowStride = out, out.Pix, out.Stride
	case jxrDisplayTargetRGBA8:
		out := image.NewRGBA(rect)
		output, pix, rowStride = out, out.Pix, out.Stride
	default:
		out := image.NewNRGBA(rect)
		output, pix, rowStride = out, out.Pix, out.Stride
	}
	alignedAlpha := alphaView != nil && left&7 == aLeft&7
	runRows := func(runCtx context.Context, startY, endY int) error {
		for y := startY; y < endY; y++ {
			if err := runCtx.Err(); err != nil {
				return err
			}
			sy := y + top
			rowBase := (sy>>4)*vCols*vStride + vOffset + (sy&12)<<4 + (sy&3)<<2
			aRowBase := 0
			if alphaView != nil {
				ay := y + aTop
				aRowBase = (ay>>4)*aCols*aStride + aOffset + (ay&12)<<4 + (ay&3)<<2
			}
			rowBytes := w * 4
			if target == jxrDisplayTargetGray8 {
				rowBytes = w
			}
			pixRow := pix[y*rowStride : y*rowStride+rowBytes]
			if err := jxrWriteDirect8Row(runCtx, h.color, target, data, vStride, rowBase, left, w, off, round, high, scale, alphaView != nil, alignedAlpha, aData, aStride, aRowBase, aLeft, aOff, aRound, aHigh, aScale, pixRow); err != nil {
				return err
			}
		}
		return runCtx.Err()
	}
	var err error
	if d.workers > 1 && ht >= 32 && w*ht >= 16384 {
		workers, chunkRows, tasks := jxrMacroChunkPlan(ht, 16, d.workers)
		err = runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
			startY := task * chunkRows
			return runRows(runCtx, startY, min(startY+chunkRows, ht))
		})
	} else {
		err = runRows(ctx, 0, ht)
	}
	if err != nil {
		return nil, true, err
	}
	if err := ctx.Err(); err != nil {
		return nil, true, err
	}
	return output, true, nil
}

// decodeDisplayDirectUnsigned 将已重建的无符号整数系数视图直接融合输出为十六位大端NRGBA64图像
// 入参: ctx Context, state 主码流重建状态, views 主分量视图, alphaView 可选透明度视图, alphaHeader 透明度头, alphaPlane 透明度平面, scale8 是否八位输入
// 返回: *image.NRGBA64 目标显示图像, bool 是否已由直出快路径完成, error 数值范围或取消错误
func (d *Decoder) decodeDisplayDirectUnsigned(ctx context.Context, state *jxrCoefficientImage, views []jxrComponentView, alphaView *jxrComponentView, alphaHeader *jxrHeader, alphaPlane *jxrCoefficients, scale8 bool) (*image.NRGBA64, bool, error) {
	c := &d.source.container
	h, p := &state.header, &state.primary.plane
	if h.color == 7 && (p.color == 1 || p.color == 2) {
		return d.decodeDisplayDirectUnsignedUpsampled(ctx, state, views, alphaView, alphaHeader, alphaPlane, scale8)
	}
	w, ht := int(c.width), int(c.height)
	left, top := int(h.left), int(h.top)
	layout, ok := checkJXRUnsignedViews(views, p.channels, left, top, w, ht)
	if !ok {
		return nil, false, nil
	}
	var aLayout jxrUnsignedViewLayout
	var aLeft, aTop int
	var aOff, aRound, aHigh int64
	var aScale uint8
	if alphaView != nil {
		if alphaPlane == nil || alphaPlane.plane.color != 0 || alphaPlane.plane.channels != 1 {
			return nil, false, nil
		}
		if alphaHeader.depth != 1 && (alphaHeader.depth != 2 || alphaPlane.plane.shift != 0) {
			return nil, false, nil
		}
		aLeft, aTop = int(alphaHeader.left), int(alphaHeader.top)
		var aOK bool
		aLayout, aOK = checkJXRUnsignedViews([]jxrComponentView{*alphaView}, 1, aLeft, aTop, w, ht)
		if !aOK {
			return nil, false, nil
		}
		aOff, _, aRound, aHigh, aScale = jxrUnsignedFastParams(alphaHeader.depth, alphaPlane.plane.scaled)
	}
	off, halfOff, round, high, scale := jxrUnsignedFastParams(h.depth, p.scaled)
	offRound32, posOff32, negOff32, high32 := int32(off+round), int32(halfOff+round), int32(round-halfOff), int32(high)
	aOffRound32, aHigh32 := int32(aOff+aRound), int32(aHigh)
	data, vStride, vCols, vOffset := layout.data, layout.stride, layout.cols, layout.offset
	aData, aStride, aCols, aOffset := aLayout.data, aLayout.stride, aLayout.cols, aLayout.offset
	output := image.NewNRGBA64(image.Rect(0, 0, w, ht))
	runRows := func(runCtx context.Context, startY, endY int) error {
		for y := startY; y < endY; y++ {
			if err := runCtx.Err(); err != nil {
				return err
			}
			sy := y + top
			rowBase := (sy>>4)*vCols*vStride + vOffset + (sy&12)<<4 + (sy&3)<<2
			aRowBase := 0
			if alphaView != nil {
				ay := y + aTop
				aRowBase = (ay>>4)*aCols*aStride + aOffset + (ay&12)<<4 + (ay&3)<<2
			}
			pixRow := output.Pix[y*output.Stride : y*output.Stride+w*8]
			if h.color == 0 || h.color == 7 {
				if err := jxrWriteDirect64Row(runCtx, h.color, data, vStride, rowBase, left, w, off, round, high, scale, scale8, alphaView != nil, aData, aStride, aRowBase, aLeft, aOff, aRound, aHigh, aScale, pixRow); err != nil {
					return err
				}
				continue
			}
			for start := 0; start < w; start += 1024 {
				if start > 0 {
					if err := runCtx.Err(); err != nil {
						return err
					}
				}
				end := min(start+1024, w)
				n := end - start
				dst := pixRow[start*8 : end*8]
				_ = dst[n*8-1]
				xBase := start + left
				switch h.color {
				case 4:
					i := 0
					for ; i < n && (xBase+i)&3 != 0; i++ {
						sx := xBase + i
						idx := rowBase + (sx>>4)*vStride + (sx&12)<<2 + (sx & 3)
						cv, mv, yv, kv, ok := jxrFastUnsignedCMYK4(int64(data[idx]), int64(data[idx+256]), int64(data[idx+512]), int64(data[idx+768]), halfOff, round, high, scale)
						if !ok {
							return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
						}
						wf := (255 - uint32(kv)) * 257
						r16, g16, b16 := (255-uint32(cv))*wf/255, (255-uint32(mv))*wf/255, (255-uint32(yv))*wf/255
						di := i * 8
						dst[di], dst[di+1], dst[di+2], dst[di+3], dst[di+4], dst[di+5], dst[di+6], dst[di+7] = byte(r16>>8), byte(r16), byte(g16>>8), byte(g16), byte(b16>>8), byte(b16), 0xff, 0xff
					}
					for i+4 <= n {
						sx := xBase + i
						idx := rowBase + (sx>>4)*vStride + (sx&12)<<2
						if (jxrUseAVX2 || jxrUseNEON) && sx&7 == 0 && i+8 <= n && jxrPackCMYK8NRGBA64(data[idx:], dst[i*8:i*8+64], int32(halfOff), int32(round), scale) {
							i += 8
							continue
						}
						s0, s1, s2, s3 := data[idx:idx+4], data[idx+256:idx+260], data[idx+512:idx+516], data[idx+768:idx+772]
						acc := (uint32(s0[0]) + jxrSafePixelInt32Limit) | (uint32(s0[1]) + jxrSafePixelInt32Limit) | (uint32(s0[2]) + jxrSafePixelInt32Limit) | (uint32(s0[3]) + jxrSafePixelInt32Limit) |
							(uint32(s1[0]) + jxrSafePixelInt32Limit) | (uint32(s1[1]) + jxrSafePixelInt32Limit) | (uint32(s1[2]) + jxrSafePixelInt32Limit) | (uint32(s1[3]) + jxrSafePixelInt32Limit) |
							(uint32(s2[0]) + jxrSafePixelInt32Limit) | (uint32(s2[1]) + jxrSafePixelInt32Limit) | (uint32(s2[2]) + jxrSafePixelInt32Limit) | (uint32(s2[3]) + jxrSafePixelInt32Limit) |
							(uint32(s3[0]) + jxrSafePixelInt32Limit) | (uint32(s3[1]) + jxrSafePixelInt32Limit) | (uint32(s3[2]) + jxrSafePixelInt32Limit) | (uint32(s3[3]) + jxrSafePixelInt32Limit)
						if acc < jxrSafePixelInt32Limit<<1 {
							d := dst[i*8 : i*8+32]
							for k := range 4 {
								v0, v1, v2, v3 := s0[k], s1[k], s2[k], s3[k]
								kv := v3 + (v0 >> 1)
								mv := kv - v0 - (v1 >> 1)
								cv := v1 + mv + (v2 >> 1)
								yv := cv - v2
								c8 := uint32(min(high32, max(0, (cv+posOff32)>>scale)))
								m8 := uint32(min(high32, max(0, (mv+posOff32)>>scale)))
								y8 := uint32(min(high32, max(0, (yv+posOff32)>>scale)))
								k8 := uint32(min(high32, max(0, (kv+negOff32)>>scale)))
								wf := (255 - k8) * 257
								r16, g16, b16 := (255-c8)*wf/255, (255-m8)*wf/255, (255-y8)*wf/255
								di := k * 8
								d[di], d[di+1], d[di+2], d[di+3], d[di+4], d[di+5], d[di+6], d[di+7] = byte(r16>>8), byte(r16), byte(g16>>8), byte(g16), byte(b16>>8), byte(b16), 0xff, 0xff
							}
							i += 4
							continue
						}
						for k := range 4 {
							cv, mv, yv, kv, ok := jxrFastUnsignedCMYK4(int64(s0[k]), int64(s1[k]), int64(s2[k]), int64(s3[k]), halfOff, round, high, scale)
							if !ok {
								return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
							}
							wf := (255 - uint32(kv)) * 257
							r16, g16, b16 := (255-uint32(cv))*wf/255, (255-uint32(mv))*wf/255, (255-uint32(yv))*wf/255
							di := (i + k) * 8
							dst[di], dst[di+1], dst[di+2], dst[di+3], dst[di+4], dst[di+5], dst[di+6], dst[di+7] = byte(r16>>8), byte(r16), byte(g16>>8), byte(g16), byte(b16>>8), byte(b16), 0xff, 0xff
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
						wf := (255 - uint32(kv)) * 257
						r16, g16, b16 := (255-uint32(cv))*wf/255, (255-uint32(mv))*wf/255, (255-uint32(yv))*wf/255
						di := i * 8
						dst[di], dst[di+1], dst[di+2], dst[di+3], dst[di+4], dst[di+5], dst[di+6], dst[di+7] = byte(r16>>8), byte(r16), byte(g16>>8), byte(g16), byte(b16>>8), byte(b16), 0xff, 0xff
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
						wf := (255 - uint32(kv)) * 257
						r16, g16, b16 := (255-uint32(cv))*wf/255, (255-uint32(mv))*wf/255, (255-uint32(yv))*wf/255
						di := i * 8
						dst[di], dst[di+1], dst[di+2], dst[di+3], dst[di+4], dst[di+5], dst[di+6], dst[di+7] = byte(r16>>8), byte(r16), byte(g16>>8), byte(g16), byte(b16>>8), byte(b16), 0xff, 0xff
					}
					for ; i+4 <= n; i += 4 {
						sx := xBase + i
						idx := rowBase + (sx>>4)*vStride + (sx&12)<<2
						s0, s1, s2, s3 := data[idx:idx+4], data[idx+256:idx+260], data[idx+512:idx+516], data[idx+768:idx+772]
						acc := (uint32(s0[0]) + jxrSafePixelInt32Limit) | (uint32(s0[1]) + jxrSafePixelInt32Limit) | (uint32(s0[2]) + jxrSafePixelInt32Limit) | (uint32(s0[3]) + jxrSafePixelInt32Limit) |
							(uint32(s1[0]) + jxrSafePixelInt32Limit) | (uint32(s1[1]) + jxrSafePixelInt32Limit) | (uint32(s1[2]) + jxrSafePixelInt32Limit) | (uint32(s1[3]) + jxrSafePixelInt32Limit) |
							(uint32(s2[0]) + jxrSafePixelInt32Limit) | (uint32(s2[1]) + jxrSafePixelInt32Limit) | (uint32(s2[2]) + jxrSafePixelInt32Limit) | (uint32(s2[3]) + jxrSafePixelInt32Limit) |
							(uint32(s3[0]) + jxrSafePixelInt32Limit) | (uint32(s3[1]) + jxrSafePixelInt32Limit) | (uint32(s3[2]) + jxrSafePixelInt32Limit) | (uint32(s3[3]) + jxrSafePixelInt32Limit)
						if acc < jxrSafePixelInt32Limit<<1 {
							d := dst[i*8 : i*8+32]
							for k := range 4 {
								c8 := uint32(min(high32, max(0, (s1[k]+offRound32)>>scale)))
								m8 := uint32(min(high32, max(0, (s2[k]+offRound32)>>scale)))
								y8 := uint32(min(high32, max(0, (s3[k]+offRound32)>>scale)))
								k8 := uint32(min(high32, max(0, (s0[k]+offRound32)>>scale)))
								wf := (255 - k8) * 257
								r16, g16, b16 := (255-c8)*wf/255, (255-m8)*wf/255, (255-y8)*wf/255
								di := k * 8
								d[di], d[di+1], d[di+2], d[di+3], d[di+4], d[di+5], d[di+6], d[di+7] = byte(r16>>8), byte(r16), byte(g16>>8), byte(g16), byte(b16>>8), byte(b16), 0xff, 0xff
							}
							continue
						}
						for k := range 4 {
							cv, mv, yv, kv, ok := jxrFastUnsignedCMYKDirect4(int64(s0[k]), int64(s1[k]), int64(s2[k]), int64(s3[k]), off, round, high, scale)
							if !ok {
								return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
							}
							wf := (255 - uint32(kv)) * 257
							r16, g16, b16 := (255-uint32(cv))*wf/255, (255-uint32(mv))*wf/255, (255-uint32(yv))*wf/255
							di := (i + k) * 8
							dst[di], dst[di+1], dst[di+2], dst[di+3], dst[di+4], dst[di+5], dst[di+6], dst[di+7] = byte(r16>>8), byte(r16), byte(g16>>8), byte(g16), byte(b16>>8), byte(b16), 0xff, 0xff
						}
					}
					for ; i < n; i++ {
						sx := xBase + i
						idx := rowBase + (sx>>4)*vStride + (sx&12)<<2 + (sx & 3)
						cv, mv, yv, kv, ok := jxrFastUnsignedCMYKDirect4(int64(data[idx]), int64(data[idx+256]), int64(data[idx+512]), int64(data[idx+768]), off, round, high, scale)
						if !ok {
							return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
						}
						wf := (255 - uint32(kv)) * 257
						r16, g16, b16 := (255-uint32(cv))*wf/255, (255-uint32(mv))*wf/255, (255-uint32(yv))*wf/255
						di := i * 8
						dst[di], dst[di+1], dst[di+2], dst[di+3], dst[di+4], dst[di+5], dst[di+6], dst[di+7] = byte(r16>>8), byte(r16), byte(g16>>8), byte(g16), byte(b16>>8), byte(b16), 0xff, 0xff
					}
				}
				if alphaView != nil {
					axBase := start + aLeft
					i := 0
					for ; i < n && (axBase+i)&3 != 0; i++ {
						ax := axBase + i
						y0 := int64(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)]) + aOff
						if (uint64(y0)+jxrInt32Bias)>>32 != 0 {
							return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
						}
						ah, al := jxrDirectExpand16(uint16(min(aHigh, max(0, (y0+aRound)>>aScale))), scale8)
						di := i * 8
						dst[di+6], dst[di+7] = ah, al
					}
					for ; i+4 <= n; i += 4 {
						ax := axBase + i
						idx := aRowBase + (ax>>4)*aStride + (ax&12)<<2
						s := aData[idx : idx+4]
						a0, a1, a2, a3 := s[0], s[1], s[2], s[3]
						if ((uint32(a0) + jxrSafePixelInt32Limit) | (uint32(a1) + jxrSafePixelInt32Limit) | (uint32(a2) + jxrSafePixelInt32Limit) | (uint32(a3) + jxrSafePixelInt32Limit)) < jxrSafePixelInt32Limit<<1 {
							d := dst[i*8 : i*8+32]
							if scale8 {
								b0 := byte(min(aHigh32, max(0, (a0+aOffRound32)>>aScale)))
								b1 := byte(min(aHigh32, max(0, (a1+aOffRound32)>>aScale)))
								b2 := byte(min(aHigh32, max(0, (a2+aOffRound32)>>aScale)))
								b3 := byte(min(aHigh32, max(0, (a3+aOffRound32)>>aScale)))
								d[6], d[7], d[14], d[15], d[22], d[23], d[30], d[31] = b0, b0, b1, b1, b2, b2, b3, b3
							} else {
								for k := range 4 {
									aw := uint16(min(aHigh32, max(0, (s[k]+aOffRound32)>>aScale)))
									di := k * 8
									d[di+6], d[di+7] = byte(aw>>8), byte(aw)
								}
							}
							continue
						}
						for k := range 4 {
							y0 := int64(s[k]) + aOff
							if (uint64(y0)+jxrInt32Bias)>>32 != 0 {
								return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
							}
							ah, al := jxrDirectExpand16(uint16(min(aHigh, max(0, (y0+aRound)>>aScale))), scale8)
							di := (i + k) * 8
							dst[di+6], dst[di+7] = ah, al
						}
					}
					for ; i < n; i++ {
						ax := axBase + i
						y0 := int64(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)]) + aOff
						if (uint64(y0)+jxrInt32Bias)>>32 != 0 {
							return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
						}
						ah, al := jxrDirectExpand16(uint16(min(aHigh, max(0, (y0+aRound)>>aScale))), scale8)
						di := i * 8
						dst[di+6], dst[di+7] = ah, al
					}
				}
			}
		}
		return runCtx.Err()
	}
	var err error
	if d.workers > 1 && ht >= 32 && w*ht >= 16384 {
		workers, chunkRows, tasks := jxrMacroChunkPlan(ht, 16, d.workers)
		err = runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
			startY := task * chunkRows
			return runRows(runCtx, startY, min(startY+chunkRows, ht))
		})
	} else {
		err = runRows(ctx, 0, ht)
	}
	if err != nil {
		return nil, true, err
	}
	return output, true, ctx.Err()
}

// decodeDisplayDirectFloat32 将已重建的三十二位浮点系数视图直接融合输出为十六位大端NRGBA64图像
// 入参: ctx Context, state 主码流重建状态, views 主分量视图, alphaView 可选透明度视图, alphaHeader 透明度头, alphaPlane 透明度平面, linear 是否执行线性到sRGB转换
// 返回: *image.NRGBA64 目标显示图像, bool 是否已由直出快路径完成, error 数值范围或取消错误
func (d *Decoder) decodeDisplayDirectFloat32(ctx context.Context, state *jxrCoefficientImage, views []jxrComponentView, alphaView *jxrComponentView, alphaHeader *jxrHeader, alphaPlane *jxrCoefficients, linear bool) (*image.NRGBA64, bool, error) {
	c := &d.source.container
	h, p := &state.header, &state.primary.plane
	w, ht := int(c.width), int(c.height)
	left, top := int(h.left), int(h.top)
	layout, ok := checkJXRUnsignedViews(views, p.channels, left, top, w, ht)
	if !ok {
		return nil, false, nil
	}
	var aLayout jxrUnsignedViewLayout
	var aLeft, aTop int
	var aMantissa, aBias uint8
	var aScaled bool
	if alphaView != nil {
		if alphaPlane == nil || alphaHeader.depth != 7 || alphaPlane.plane.color != 0 || alphaPlane.plane.channels != 1 || alphaPlane.plane.mantissa > 23 {
			return nil, false, nil
		}
		aLeft, aTop = int(alphaHeader.left), int(alphaHeader.top)
		var aOK bool
		aLayout, aOK = checkJXRUnsignedViews([]jxrComponentView{*alphaView}, 1, aLeft, aTop, w, ht)
		if !aOK {
			return nil, false, nil
		}
		aMantissa, aBias, aScaled = alphaPlane.plane.mantissa, alphaPlane.plane.exponent, alphaPlane.plane.scaled
	}
	mantissa, bias, scaled := p.mantissa, p.exponent, p.scaled
	f32Params := makeJXRFloat32PackParams(mantissa, bias, scaled, aMantissa, aBias, aScaled)
	f32AlphaParams := makeJXRFloat32PackParams(aMantissa, aBias, aScaled, 0, 0, false)
	data, vStride, vCols, vOffset := layout.data, layout.stride, layout.cols, layout.offset
	aData, aStride, aCols, aOffset := aLayout.data, aLayout.stride, aLayout.cols, aLayout.offset
	output := image.NewNRGBA64(image.Rect(0, 0, w, ht))
	runRows := func(runCtx context.Context, startY, endY int) error {
		var f32R, f32G, f32B, f32A [8]uint32
		var wR, wG, wB, wA [8]uint16
		for y := startY; y < endY; y++ {
			if err := runCtx.Err(); err != nil {
				return err
			}
			sy := y + top
			rowBase := (sy>>4)*vCols*vStride + vOffset + (sy&12)<<4 + (sy&3)<<2
			aRowBase := 0
			if alphaView != nil {
				ay := y + aTop
				aRowBase = (ay>>4)*aCols*aStride + aOffset + (ay&12)<<4 + (ay&3)<<2
			}
			pixRow := output.Pix[y*output.Stride : y*output.Stride+w*8]
			for start := 0; start < w; start += 1024 {
				if start > 0 {
					if err := runCtx.Err(); err != nil {
						return err
					}
				}
				end := min(start+1024, w)
				n := end - start
				dst := pixRow[start*8 : end*8]
				_ = dst[n*8-1]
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
						gw := displayFloat32Word(jxrFloat32BitsFast(v, mantissa, bias), linear)
						aw := uint16(0xffff)
						if fusedAlpha {
							ax := axBase + i
							av := int64(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)])
							if aScaled {
								av = (av + 3) >> 3
							}
							if av == -1<<31 {
								return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
							}
							aw = displayFloat32Word(jxrFloat32BitsFast(av, aMantissa, aBias), false)
						}
						gw64 := uint64(gw)
						binary.BigEndian.PutUint64(dst[i*8:], gw64<<48|gw64<<32|gw64<<16|uint64(aw))
					}
					for i+4 <= n {
						sx := xBase + i
						idx := rowBase + (sx>>4)*vStride + (sx&12)<<2
						if sx&7 == 0 && i+8 <= n {
							if jxrPackFloat32Gray8(data[idx:], f32G[:], &f32Params) {
								jxrDisplayFloat32ToWord8(f32G[:], wG[:], linear)
								if fusedAlpha {
									ax := axBase + i
									aIdx := aRowBase + (ax>>4)*aStride + (ax&12)<<2
									if jxrPackFloat32Gray8(aData[aIdx:], f32A[:], &f32AlphaParams) {
										jxrDisplayFloat32ToWord8(f32A[:], wA[:], false)
									} else {
										for k := range 8 {
											ak := ax + k
											av := int64(aData[aRowBase+(ak>>4)*aStride+(ak&12)<<2+(ak&3)])
											if aScaled {
												av = (av + 3) >> 3
											}
											if av == -1<<31 {
												return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
											}
											wA[k] = displayFloat32Word(jxrFloat32BitsFast(av, aMantissa, aBias), false)
										}
									}
									d := dst[i*8 : i*8+64]
									for k := range 8 {
										gw64 := uint64(wG[k])
										binary.BigEndian.PutUint64(d[k*8:], gw64<<48|gw64<<32|gw64<<16|uint64(wA[k]))
									}
								} else {
									d := dst[i*8 : i*8+64]
									for k := range 8 {
										gw64 := uint64(wG[k])
										binary.BigEndian.PutUint64(d[k*8:], gw64<<48|gw64<<32|gw64<<16|0xffff)
									}
								}
								i += 8
								continue
							}
						}
						s := data[idx : idx+4]
						d := dst[i*8 : i*8+32]
						for k := range 4 {
							v := int64(s[k])
							if scaled {
								v = (v + 3) >> 3
							}
							if v == -1<<31 {
								return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
							}
							gw := displayFloat32Word(jxrFloat32BitsFast(v, mantissa, bias), linear)
							aw := uint16(0xffff)
							if fusedAlpha {
								ak := axBase + i + k
								av := int64(aData[aRowBase+(ak>>4)*aStride+(ak&12)<<2+(ak&3)])
								if aScaled {
									av = (av + 3) >> 3
								}
								if av == -1<<31 {
									return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
								}
								aw = displayFloat32Word(jxrFloat32BitsFast(av, aMantissa, aBias), false)
							}
							gw64 := uint64(gw)
							binary.BigEndian.PutUint64(d[k*8:], gw64<<48|gw64<<32|gw64<<16|uint64(aw))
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
						gw := displayFloat32Word(jxrFloat32BitsFast(v, mantissa, bias), linear)
						aw := uint16(0xffff)
						if fusedAlpha {
							ax := axBase + i
							av := int64(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)])
							if aScaled {
								av = (av + 3) >> 3
							}
							if av == -1<<31 {
								return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
							}
							aw = displayFloat32Word(jxrFloat32BitsFast(av, aMantissa, aBias), false)
						}
						gw64 := uint64(gw)
						binary.BigEndian.PutUint64(dst[i*8:], gw64<<48|gw64<<32|gw64<<16|uint64(aw))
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
						rw := displayFloat32Word(jxrFloat32BitsFast(r, mantissa, bias), linear)
						gw := displayFloat32Word(jxrFloat32BitsFast(g, mantissa, bias), linear)
						bw := displayFloat32Word(jxrFloat32BitsFast(b, mantissa, bias), linear)
						aw := uint16(0xffff)
						if fusedAlpha {
							ax := axBase + i
							av := int64(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)])
							if aScaled {
								av = (av + 3) >> 3
							}
							if av == -1<<31 {
								return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
							}
							aw = displayFloat32Word(jxrFloat32BitsFast(av, aMantissa, aBias), false)
						}
						binary.BigEndian.PutUint64(dst[i*8:], uint64(rw)<<48|uint64(gw)<<32|uint64(bw)<<16|uint64(aw))
					}
					for i+4 <= n {
						sx := xBase + i
						idx := rowBase + (sx>>4)*vStride + (sx&12)<<2
						if sx&7 == 0 && i+8 <= n {
							if jxrPackFloat32PlanarRGB8(data[idx:], f32R[:], f32G[:], f32B[:], &f32Params) {
								jxrDisplayFloat32ToWord8(f32R[:], wR[:], linear)
								jxrDisplayFloat32ToWord8(f32G[:], wG[:], linear)
								jxrDisplayFloat32ToWord8(f32B[:], wB[:], linear)
								if fusedAlpha {
									ax := axBase + i
									aIdx := aRowBase + (ax>>4)*aStride + (ax&12)<<2
									if jxrPackFloat32Gray8(aData[aIdx:], f32A[:], &f32AlphaParams) {
										jxrDisplayFloat32ToWord8(f32A[:], wA[:], false)
									} else {
										for k := range 8 {
											ak := ax + k
											av := int64(aData[aRowBase+(ak>>4)*aStride+(ak&12)<<2+(ak&3)])
											if aScaled {
												av = (av + 3) >> 3
											}
											if av == -1<<31 {
												return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
											}
											wA[k] = displayFloat32Word(jxrFloat32BitsFast(av, aMantissa, aBias), false)
										}
									}
									d := dst[i*8 : i*8+64]
									for k := range 8 {
										binary.BigEndian.PutUint64(d[k*8:], uint64(wR[k])<<48|uint64(wG[k])<<32|uint64(wB[k])<<16|uint64(wA[k]))
									}
								} else {
									d := dst[i*8 : i*8+64]
									for k := range 8 {
										binary.BigEndian.PutUint64(d[k*8:], uint64(wR[k])<<48|uint64(wG[k])<<32|uint64(wB[k])<<16|0xffff)
									}
								}
								i += 8
								continue
							}
						}
						s0, s1, s2 := data[idx:idx+4], data[idx+256:idx+260], data[idx+512:idx+516]
						d := dst[i*8 : i*8+32]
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
							rw := displayFloat32Word(jxrFloat32BitsFast(r, mantissa, bias), linear)
							gw := displayFloat32Word(jxrFloat32BitsFast(g, mantissa, bias), linear)
							bw := displayFloat32Word(jxrFloat32BitsFast(b, mantissa, bias), linear)
							aw := uint16(0xffff)
							if fusedAlpha {
								ak := axBase + i + k
								av := int64(aData[aRowBase+(ak>>4)*aStride+(ak&12)<<2+(ak&3)])
								if aScaled {
									av = (av + 3) >> 3
								}
								if av == -1<<31 {
									return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
								}
								aw = displayFloat32Word(jxrFloat32BitsFast(av, aMantissa, aBias), false)
							}
							binary.BigEndian.PutUint64(d[k*8:], uint64(rw)<<48|uint64(gw)<<32|uint64(bw)<<16|uint64(aw))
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
						rw := displayFloat32Word(jxrFloat32BitsFast(r, mantissa, bias), linear)
						gw := displayFloat32Word(jxrFloat32BitsFast(g, mantissa, bias), linear)
						bw := displayFloat32Word(jxrFloat32BitsFast(b, mantissa, bias), linear)
						aw := uint16(0xffff)
						if fusedAlpha {
							ax := axBase + i
							av := int64(aData[aRowBase+(ax>>4)*aStride+(ax&12)<<2+(ax&3)])
							if aScaled {
								av = (av + 3) >> 3
							}
							if av == -1<<31 {
								return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
							}
							aw = displayFloat32Word(jxrFloat32BitsFast(av, aMantissa, aBias), false)
						}
						binary.BigEndian.PutUint64(dst[i*8:], uint64(rw)<<48|uint64(gw)<<32|uint64(bw)<<16|uint64(aw))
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
						aw := displayFloat32Word(jxrFloat32BitsFast(v, aMantissa, aBias), false)
						di := i * 8
						dst[di+6], dst[di+7] = byte(aw>>8), byte(aw)
					}
				}
			}
		}
		return runCtx.Err()
	}
	var err error
	if d.workers > 1 && ht >= 32 && w*ht >= 16384 {
		workers, chunkRows, tasks := jxrMacroChunkPlan(ht, 16, d.workers)
		err = runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
			startY := task * chunkRows
			return runRows(runCtx, startY, min(startY+chunkRows, ht))
		})
	} else {
		err = runRows(ctx, 0, ht)
	}
	if err != nil {
		return nil, true, err
	}
	return output, true, ctx.Err()
}

// decodeDisplayDirect8Upsampled 将已重建的四二零或四二二八位RGB系数视图融合直出为*image.RGBA或*image.NRGBA图像
// 入参: ctx Context, state 主码流重建状态, views 主分量视图, alphaView 可选透明度视图, alphaHeader 透明度头, alphaPlane 透明度平面, target 目标八位格式常量
// 返回: image.Image 紧凑八位标准图像, bool 是否已由直出快路径完成, error 数值范围或取消错误
func (d *Decoder) decodeDisplayDirect8Upsampled(ctx context.Context, state *jxrCoefficientImage, views []jxrComponentView, alphaView *jxrComponentView, alphaHeader *jxrHeader, alphaPlane *jxrCoefficients, target uint8) (image.Image, bool, error) {
	c := &d.source.container
	h, p := &state.header, &state.primary.plane
	w, ht := int(c.width), int(c.height)
	left, top := int(h.left), int(h.top)
	uLayout, ok := checkJXRUpsampledFast(h, p, jxrUnsigned, 3, views, left, top, w, ht)
	if !ok {
		return nil, false, nil
	}
	var aLayout jxrUnsignedViewLayout
	var aRing uint8
	var aRingRows [3]uint8
	var aLeft, aTop int
	var aOff, aRound, aHigh int64
	var aScale uint8
	if alphaView != nil {
		if alphaPlane == nil || alphaHeader.depth != 1 || alphaPlane.plane.color != 0 || alphaPlane.plane.channels != 1 {
			return nil, false, nil
		}
		aLeft, aTop = int(alphaHeader.left), int(alphaHeader.top)
		var aOK bool
		aLayout, aRing, aRingRows, aOK = jxrCheckAlphaViewRing(alphaView, aLeft, aTop, w, ht)
		if !aOK {
			return nil, false, nil
		}
		aOff, _, aRound, aHigh, aScale = jxrUnsignedFastParams(1, alphaPlane.plane.scaled)
	}
	rect := image.Rect(0, 0, w, ht)
	var output image.Image
	var pix []byte
	var rowStride int
	if target == jxrDisplayTargetRGBA8 {
		out := image.NewRGBA(rect)
		output, pix, rowStride = out, out.Pix, out.Stride
	} else {
		out := image.NewNRGBA(rect)
		output, pix, rowStride = out, out.Pix, out.Stride
	}
	hasAlpha := alphaView != nil
	alignedAlpha := hasAlpha && left&15 == aLeft&15
	runRows := func(runCtx context.Context, startY, endY int) error {
		for y := startY; y < endY; y++ {
			if err := runCtx.Err(); err != nil {
				return err
			}
			aRowBase := 0
			if hasAlpha {
				ay := y + aTop
				aMacroRow := ay >> 4
				if aRing != 0 {
					aMacroRow = int(aRingRows[aMacroRow])
				}
				aRowBase = aMacroRow*aLayout.cols*aLayout.stride + aLayout.offset + (ay&12)<<4 + (ay&3)<<2
			}
			pixRow := pix[y*rowStride : y*rowStride+w*4]
			if err := jxrWriteUpsampledDirect8Row(runCtx, &uLayout, y+top, left, w, hasAlpha, alignedAlpha, aLayout.data, aRowBase, aLayout.stride, aLeft, aOff, aRound, aHigh, aScale, pixRow); err != nil {
				return err
			}
		}
		return runCtx.Err()
	}
	var err error
	if d.workers > 1 && ht >= 32 && w*ht >= 16384 {
		workers, chunkRows, tasks := jxrMacroChunkPlan(ht, 16, d.workers)
		err = runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
			startY := task * chunkRows
			return runRows(runCtx, startY, min(startY+chunkRows, ht))
		})
	} else {
		err = runRows(ctx, 0, ht)
	}
	if err != nil {
		return nil, true, err
	}
	return output, true, ctx.Err()
}

// decodeDisplayDirectUnsignedUpsampled 将已重建的四二零或四二二无符号RGB系数视图融合直出为*image.NRGBA64图像
// 入参: ctx Context, state 主码流重建状态, views 主分量视图, alphaView 可选透明度视图, alphaHeader 透明度头, alphaPlane 透明度平面, scale8 是否八位输入
// 返回: *image.NRGBA64 目标显示图像, bool 是否已由直出快路径完成, error 数值范围或取消错误
func (d *Decoder) decodeDisplayDirectUnsignedUpsampled(ctx context.Context, state *jxrCoefficientImage, views []jxrComponentView, alphaView *jxrComponentView, alphaHeader *jxrHeader, alphaPlane *jxrCoefficients, scale8 bool) (*image.NRGBA64, bool, error) {
	c := &d.source.container
	h, p := &state.header, &state.primary.plane
	w, ht := int(c.width), int(c.height)
	left, top := int(h.left), int(h.top)
	uLayout, ok := checkJXRUpsampledFast(h, p, jxrUnsigned, 3, views, left, top, w, ht)
	if !ok {
		return nil, false, nil
	}
	var aLayout jxrUnsignedViewLayout
	var aRing uint8
	var aRingRows [3]uint8
	var aLeft, aTop int
	var aOff, aRound, aHigh int64
	var aScale uint8
	if alphaView != nil {
		if alphaPlane == nil || alphaPlane.plane.color != 0 || alphaPlane.plane.channels != 1 {
			return nil, false, nil
		}
		if alphaHeader.depth != 1 && (alphaHeader.depth != 2 || alphaPlane.plane.shift != 0) {
			return nil, false, nil
		}
		aLeft, aTop = int(alphaHeader.left), int(alphaHeader.top)
		var aOK bool
		aLayout, aRing, aRingRows, aOK = jxrCheckAlphaViewRing(alphaView, aLeft, aTop, w, ht)
		if !aOK {
			return nil, false, nil
		}
		aOff, _, aRound, aHigh, aScale = jxrUnsignedFastParams(alphaHeader.depth, alphaPlane.plane.scaled)
	}
	output := image.NewNRGBA64(image.Rect(0, 0, w, ht))
	hasAlpha := alphaView != nil
	runRows := func(runCtx context.Context, startY, endY int) error {
		for y := startY; y < endY; y++ {
			if err := runCtx.Err(); err != nil {
				return err
			}
			aRowBase := 0
			if hasAlpha {
				ay := y + aTop
				aMacroRow := ay >> 4
				if aRing != 0 {
					aMacroRow = int(aRingRows[aMacroRow])
				}
				aRowBase = aMacroRow*aLayout.cols*aLayout.stride + aLayout.offset + (ay&12)<<4 + (ay&3)<<2
			}
			pixRow := output.Pix[y*output.Stride : y*output.Stride+w*8]
			if err := jxrWriteUpsampledDirect64Row(runCtx, &uLayout, y+top, left, w, scale8, hasAlpha, aLayout.data, aRowBase, aLayout.stride, aLeft, aOff, aRound, aHigh, aScale, pixRow); err != nil {
				return err
			}
		}
		return runCtx.Err()
	}
	var err error
	if d.workers > 1 && ht >= 32 && w*ht >= 16384 {
		workers, chunkRows, tasks := jxrMacroChunkPlan(ht, 16, d.workers)
		err = runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
			startY := task * chunkRows
			return runRows(runCtx, startY, min(startY+chunkRows, ht))
		})
	} else {
		err = runRows(ctx, 0, ht)
	}
	if err != nil {
		return nil, true, err
	}
	return output, true, ctx.Err()
}

// decodeDisplayDirectStreaming 在整图系数较大时流式多宏块行并行重建并直接融合写入标准显示图像，跳过中间uint16 Raster分配
// 入参: ctx 已规范化Context, mapping 色彩显示映射指针, target 目标显示图像格式常量, directMode 色彩直出模式, prec 分量位深
// 返回: image.Image 独立显示图像, bool 是否已由流式直出路径完成, error 数据、数值或取消错误
func (d *Decoder) decodeDisplayDirectStreaming(ctx context.Context, mapping *jxrDisplayMapping, target, directMode, prec uint8) (image.Image, bool, error) {
	c := &d.source.container
	s := &d.source.primary
	h, p := &s.header, &s.primary
	if c.format.number != jxrUnsigned || (h.depth != 1 && (h.depth != 2 || p.shift != 0)) {
		return nil, false, nil
	}
	isGray := h.color == 0 && p.color == 0 && p.channels == 1
	isRGB444 := h.color == 7 && p.color == 3 && p.channels == 3
	isUpsampled := h.color == 7 && (p.color == 1 || p.color == 2) && p.channels == 3
	isCMYK := (h.color == 4 || h.color == 5) && p.color == 4 && p.channels == 4
	if !isGray && !isRGB444 && !isUpsampled && !isCMYK {
		return nil, false, nil
	}
	if isCMYK && directMode == jxrDirectModeNone && (h.depth != 1 || prec != 8) {
		return nil, false, nil
	}
	scale8 := prec == 8
	hasAlpha := s.alpha != nil || d.source.alpha != nil
	var aHeader *jxrHeader
	var aPlane *jxrPlane
	if d.source.alpha != nil {
		if s.alpha != nil {
			return nil, false, nil
		}
		aHeader = &d.source.alpha.header
		aPlane = d.source.alpha.separateAlphaPlane()
		if aPlane == nil || aPlane.color != 0 || aPlane.channels != 1 || (aHeader.depth != 1 && (aHeader.depth != 2 || aPlane.shift != 0)) {
			return nil, false, nil
		}
		if aHeader.top != h.top || aHeader.height != h.height {
			return nil, false, nil
		}
	} else if s.alpha != nil {
		aHeader = h
		aPlane = s.alpha
		if aPlane.color != 0 || aPlane.channels != 1 || (h.depth == 2 && aPlane.shift != 0) {
			return nil, false, nil
		}
	}
	if target != jxrDisplayTargetNRGBA64 {
		if directMode != jxrDirectModeNone || h.depth != 1 || (aHeader != nil && aHeader.depth != 1) || isCMYK {
			return nil, false, nil
		}
		if target == jxrDisplayTargetGray8 && (!isGray || hasAlpha) {
			return nil, false, nil
		}
		if target == jxrDisplayTargetRGBA8 && (isGray || hasAlpha) {
			return nil, false, nil
		}
	}
	var spec jxrUnsignedFastSpec
	if !isUpsampled {
		var ok bool
		spec, ok = makeJXRUnsignedFastSpec(h, p, jxrUnsigned, c.format.channels, false)
		if !ok {
			return nil, false, nil
		}
	}
	var aSpec jxrUnsignedFastSpec
	var aOff, aRound, aHigh int64
	var aScale uint8
	aLeft := int(h.left)
	if hasAlpha {
		var ok bool
		aSpec, ok = makeJXRUnsignedFastSpec(aHeader, aPlane, jxrUnsigned, 1, true)
		if !ok {
			return nil, false, nil
		}
		aOff, _, aRound, aHigh, aScale = jxrUnsignedFastParams(aHeader.depth, aPlane.scaled)
		aLeft = int(aHeader.left)
	}
	var cicpTable jxrCICPFastTable
	var cicpLUT *jxrCICPFastTable
	if directMode == jxrDirectModeCICP && scale8 {
		cicpTable = buildJXRCICPFastTable(isGray, &mapping.cicp)
		cicpLUT = &cicpTable
	}
	frame := jxrRowReconstructionStream(s)
	upWork := jxrUpsampleRowWork(&frame)
	workers := 1
	mbCount := uint64(h.columns[len(h.columns)-1]) * uint64(h.rows[len(h.rows)-1])
	if d.workers > 1 && mbCount >= 256 {
		workers = d.workers
	}
	w, ht := int(c.width), int(c.height)
	rect := image.Rect(0, 0, w, ht)
	var output image.Image
	var pix []byte
	var rowStride int
	switch target {
	case jxrDisplayTargetGray8:
		out := image.NewGray(rect)
		output, pix, rowStride = out, out.Pix, out.Stride
	case jxrDisplayTargetRGBA8:
		out := image.NewRGBA(rect)
		output, pix, rowStride = out, out.Pix, out.Stride
	case jxrDisplayTargetNRGBA8:
		out := image.NewNRGBA(rect)
		output, pix, rowStride = out, out.Pix, out.Stride
	default:
		out := image.NewNRGBA64(rect)
		output, pix, rowStride = out, out.Pix, out.Stride
	}
	off, _, round, high, scale := jxrUnsignedFastParams(h.depth, p.scaled)
	sink := jxrDisplayStreamOutput{
		source:     &d.source,
		mapping:    mapping,
		cicpLUT:    cicpLUT,
		pix:        pix,
		rowStride:  rowStride,
		w:          w,
		ht:         ht,
		aLeft:      aLeft,
		inChannels: c.format.channels,
		target:     target,
		directMode: directMode,
		precision:  prec,
		hColor:     h.color,
		pColor:     p.color,
		scale8:     scale8,
		off:        off,
		round:      round,
		high:       high,
		scale:      scale,
		aOff:       aOff,
		aRound:     aRound,
		aHigh:      aHigh,
		aScale:     aScale,
		spec:       spec,
		aSpec:      aSpec,
		hasAlpha:   hasAlpha,
		workers:    workers,
	}
	d.bindInputContext(ctx)
	defer d.bindInputContext(nil)
	dualAlpha := d.source.alpha == nil || jxrCanDualBandStream(s, d.source.alpha)
	emitBand := func(runCtx context.Context, rowHeader *jxrHeader, views []jxrComponentView, alpha *jxrComponentView, macroY, rowWorkers int) error {
		return sink.copyRow(runCtx, rowHeader, views, alpha, macroY, rowWorkers)
	}
	if workers > 1 && !h.hardTiles && h.overlap != 0 && (h.index || len(h.columns) == 2 && len(h.rows) == 2) && upWork == 0 && dualAlpha {
		if done, err := decodeSoftTilesParallelCore(ctx, s, d.source.alpha, c.image, c.alpha, &frame, workers, emitBand); err != nil {
			return nil, true, err
		} else if done {
			return output, true, ctx.Err()
		}
	}
	if workers > 1 && h.overlap == 0 && upWork == 0 && dualAlpha {
		if done, err := decodeStreamBandParallelCore(ctx, s, d.source.alpha, c.image, c.alpha, &frame, workers, emitBand); err != nil {
			return nil, true, err
		} else if done {
			return output, true, ctx.Err()
		}
	}
	reader, err := newJXRStreamRows(ctx, c.image, s)
	if err != nil {
		return nil, true, err
	}
	defer releaseJXRRowReader(reader)
	if tileRows, ok := reader.(*jxrTileRows); ok {
		tileRows.workers = workers
	}
	rows, err := newJXRReconstructedRows(ctx, s, reader)
	if err != nil {
		return nil, true, err
	}
	defer rows.release()
	rows.workers = workers
	if rows.pipeline != nil {
		rows.pipeline.workers = workers
	}
	var alphaRows *jxrReconstructedRows
	if d.source.alpha != nil {
		if d.source.alpha.header.rows[len(d.source.alpha.header.rows)-1] != h.rows[len(h.rows)-1] {
			return nil, false, nil
		}
		alphaReader, err := newJXRStreamRows(ctx, c.alpha, d.source.alpha)
		if err != nil {
			return nil, true, err
		}
		defer releaseJXRRowReader(alphaReader)
		if tileRows, ok := alphaReader.(*jxrTileRows); ok {
			tileRows.workers = workers
		}
		alphaRows, err = newJXRReconstructedRows(ctx, d.source.alpha, alphaReader)
		if err != nil {
			return nil, true, err
		}
		defer alphaRows.release()
		alphaRows.workers = workers
		if alphaRows.pipeline != nil {
			alphaRows.pipeline.workers = workers
		}
	}
	var upRows *jxrUpsampleRows
	if upWork != 0 {
		upRows, err = newJXRUpsampleRows(ctx, &frame)
		if err != nil {
			return nil, true, err
		}
		defer upRows.release()
	}
	for rows.nextRow < rows.height {
		row, macroY, err := rows.next(ctx)
		if err != nil {
			return nil, true, err
		}
		views := row.primary.componentViewsStorage(&row.header, true, rows.views[:16:16])
		var alpha *jxrComponentView
		if alphaRows != nil {
			aRowState, aMacroY, err := alphaRows.next(ctx)
			if err != nil {
				return nil, true, err
			}
			if aMacroY != macroY {
				return nil, true, fmt.Errorf("%w: JPEG XR separate alpha display row alignment", ErrInvalid)
			}
			aTarget := aRowState.alpha
			if aTarget == nil {
				aTarget = &aRowState.primary
			}
			alphaViews := aTarget.componentViewsStorage(&aRowState.header, true, rows.views[16:17:17])
			alpha = &alphaViews[0]
		} else if row.alpha != nil {
			alphaViews := row.alpha.componentViewsStorage(&row.header, true, rows.views[16:17:17])
			alpha = &alphaViews[0]
		}
		if upRows != nil {
			if err := upRows.accept(ctx, jxrSampleRowOutput{display: &sink}, &row.header, views, alpha, macroY); err != nil {
				return nil, true, err
			}
		} else if err := sink.copyRow(ctx, &row.header, views, alpha, macroY, workers); err != nil {
			return nil, true, err
		}
	}
	if upRows != nil {
		if err := upRows.finish(ctx, jxrSampleRowOutput{display: &sink}); err != nil {
			return nil, true, err
		}
	}
	return output, true, ctx.Err()
}

// copy 按默认行内并发度将流式单宏块行样本直接融合打包写入目标显示图像行缓冲
// 入参: ctx Context, h 当前样本窗口头, views 主分量样本视图, alpha 可选透明度视图, macroY 原始宏块行号
// 返回: error 数值范围或取消错误
func (o *jxrDisplayStreamOutput) copy(ctx context.Context, h *jxrHeader, views []jxrComponentView, alpha *jxrComponentView, macroY int) error {
	return o.copyRow(ctx, h, views, alpha, macroY, o.workers)
}

// copyRow 将流式单宏块行全分辨率或子采样样本直接融合打包写入目标显示图像行缓冲，支持预乘、ICC与非HDR CICP
// 入参: ctx Context, h 当前样本窗口头, views 主分量样本视图, alpha 可选透明度视图, macroY 原始宏块行号, rowWorkers 行内并发度
// 返回: error 数值范围或取消错误
func (o *jxrDisplayStreamOutput) copyRow(ctx context.Context, h *jxrHeader, views []jxrComponentView, alpha *jxrComponentView, macroY, rowWorkers int) error {
	s := &o.source.primary
	y0 := max(0, int(s.header.top)-macroY*16)
	y1 := min(16, int(s.header.top)+o.ht-macroY*16)
	if y0 >= y1 {
		return ctx.Err()
	}
	left := int(s.header.left)
	hTop := int(h.top)
	var aLayout jxrUnsignedViewLayout
	var aRing uint8
	var aRingRows [3]uint8
	if o.hasAlpha {
		var aOK bool
		aLayout, aRing, aRingRows, aOK = jxrCheckAlphaViewRing(alpha, o.aLeft, hTop+y0, o.w, y1-y0)
		if !aOK {
			return fmt.Errorf("%w: JPEG XR alpha display stream layout", ErrInvalid)
		}
	}
	if o.directMode != jxrDirectModeNone || o.pColor == 4 {
		return o.copyMappedRow(ctx, h, views, aLayout, aRing, aRingRows, left, hTop, macroY, y0, y1, rowWorkers)
	}
	if o.pColor == 0 || o.pColor == 3 {
		layout, ok := checkJXRUnsignedViews(views, s.primary.channels, left, hTop+y0, o.w, y1-y0)
		if !ok {
			return fmt.Errorf("%w: JPEG XR direct display stream layout", ErrInvalid)
		}
		alignedAlpha := o.hasAlpha && left&7 == o.aLeft&7
		emitLine := func(runCtx context.Context, dy int) error {
			py := macroY*16 + dy - int(s.header.top)
			sy := hTop + dy
			rowBase := (sy>>4)*layout.cols*layout.stride + layout.offset + (sy&12)<<4 + (sy&3)<<2
			aRowBase := 0
			if o.hasAlpha {
				aMacroRow := sy >> 4
				if aRing != 0 {
					aMacroRow = int(aRingRows[aMacroRow])
				}
				aRowBase = aMacroRow*aLayout.cols*aLayout.stride + aLayout.offset + (sy&12)<<4 + (sy&3)<<2
			}
			if o.target != jxrDisplayTargetNRGBA64 {
				rowBytes := o.w * 4
				if o.target == jxrDisplayTargetGray8 {
					rowBytes = o.w
				}
				pixRow := o.pix[py*o.rowStride : py*o.rowStride+rowBytes]
				return jxrWriteDirect8Row(runCtx, o.hColor, o.target, layout.data, layout.stride, rowBase, left, o.w, o.off, o.round, o.high, o.scale, o.hasAlpha, alignedAlpha, aLayout.data, aLayout.stride, aRowBase, o.aLeft, o.aOff, o.aRound, o.aHigh, o.aScale, pixRow)
			}
			pixRow := o.pix[py*o.rowStride : py*o.rowStride+o.w*8]
			return jxrWriteDirect64Row(runCtx, o.hColor, layout.data, layout.stride, rowBase, left, o.w, o.off, o.round, o.high, o.scale, o.scale8, o.hasAlpha, aLayout.data, aLayout.stride, aRowBase, o.aLeft, o.aOff, o.aRound, o.aHigh, o.aScale, pixRow)
		}
		lineCount := y1 - y0
		if rowWorkers > 1 && lineCount >= 4 && o.w*lineCount >= 16384 {
			return runJXRWorkers(ctx, min(rowWorkers, lineCount), lineCount, func(runCtx context.Context, idx int) error {
				return emitLine(runCtx, y0+idx)
			})
		}
		for dy := y0; dy < y1; dy++ {
			if err := ctx.Err(); err != nil {
				return err
			}
			if err := emitLine(ctx, dy); err != nil {
				return err
			}
		}
		return ctx.Err()
	}
	uLayout, ok := checkJXRUpsampledFast(h, &s.primary, jxrUnsigned, 3, views, left, hTop+y0, o.w, y1-y0)
	if !ok {
		return fmt.Errorf("%w: JPEG XR upsampled display stream layout", ErrInvalid)
	}
	alignedAlpha := o.hasAlpha && left&15 == o.aLeft&15
	for dy := y0; dy < y1; dy++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		py := macroY*16 + dy - int(s.header.top)
		sy := hTop + dy
		aRowBase := 0
		if o.hasAlpha {
			aMacroRow := sy >> 4
			if aRing != 0 {
				aMacroRow = int(aRingRows[aMacroRow])
			}
			aRowBase = aMacroRow*aLayout.cols*aLayout.stride + aLayout.offset + (sy&12)<<4 + (sy&3)<<2
		}
		if o.target != jxrDisplayTargetNRGBA64 {
			pixRow := o.pix[py*o.rowStride : py*o.rowStride+o.w*4]
			if err := jxrWriteUpsampledDirect8Row(ctx, &uLayout, sy, left, o.w, o.hasAlpha, alignedAlpha, aLayout.data, aRowBase, aLayout.stride, o.aLeft, o.aOff, o.aRound, o.aHigh, o.aScale, pixRow); err != nil {
				return err
			}
			continue
		}
		pixRow := o.pix[py*o.rowStride : py*o.rowStride+o.w*8]
		if err := jxrWriteUpsampledDirect64Row(ctx, &uLayout, sy, left, o.w, o.scale8, o.hasAlpha, aLayout.data, aRowBase, aLayout.stride, o.aLeft, o.aOff, o.aRound, o.aHigh, o.aScale, pixRow); err != nil {
			return err
		}
	}
	return ctx.Err()
}

// copyMappedRow 复用L1级单行十六位缓冲将流式宏块行样本直接执行CMYK、预乘、ICC或非HDR CICP转换并写入大端NRGBA64
// 入参: ctx Context, h 当前样本窗口头, views 主分量样本视图, aLayout 透明度布局, aRing 透明度环标志, aRingRows 透明度环槽映射, left 源左偏移, hTop 窗口顶偏移, macroY 宏块行号, y0, y1 有效行范围, rowWorkers 行内并发度
// 返回: error 数值范围或取消错误
func (o *jxrDisplayStreamOutput) copyMappedRow(ctx context.Context, h *jxrHeader, views []jxrComponentView, aLayout jxrUnsignedViewLayout, aRing uint8, aRingRows [3]uint8, left, hTop, macroY, y0, y1, rowWorkers int) error {
	s := &o.source.primary
	upsampled := o.pColor == 1 || o.pColor == 2
	var layout jxrUnsignedViewLayout
	var uLayout jxrUpsampledViewLayout
	if upsampled {
		var ok bool
		uLayout, ok = checkJXRUpsampledFast(h, &s.primary, jxrUnsigned, 3, views, left, hTop+y0, o.w, y1-y0)
		if !ok {
			return fmt.Errorf("%w: JPEG XR upsampled display stream layout", ErrInvalid)
		}
	} else {
		var ok bool
		layout, ok = checkJXRUnsignedViews(views, o.spec.inChannels, left, hTop+y0, o.w, y1-y0)
		if !ok {
			return fmt.Errorf("%w: JPEG XR direct display stream layout", ErrInvalid)
		}
	}
	outCh := o.inChannels
	bufPlanes := outCh
	if o.hasAlpha {
		bufPlanes++
	}
	isGray := o.hColor == 0
	emitRange := func(runCtx context.Context, startDY, endDY int) error {
		lineBuf, holder := getJXRDisplayLineBuf(o.w * bufPlanes)
		defer putJXRDisplayLineBuf(holder)
		c0 := lineBuf[:o.w]
		var c1, c2, c3, aRow []uint16
		if outCh > 1 {
			c1 = lineBuf[o.w : 2*o.w]
		}
		if outCh > 2 {
			c2 = lineBuf[2*o.w : 3*o.w]
		}
		if outCh > 3 {
			c3 = lineBuf[3*o.w : 4*o.w]
		}
		if o.hasAlpha {
			aRow = lineBuf[outCh*o.w : (outCh+1)*o.w]
		}
		for dy := startDY; dy < endDY; dy++ {
			if err := runCtx.Err(); err != nil {
				return err
			}
			py := macroY*16 + dy - int(s.header.top)
			sy := hTop + dy
			aSy := sy
			if o.hasAlpha && aRing != 0 {
				aSy = int(aRingRows[sy>>4])*16 + (sy & 15)
			}
			for start := 0; start < o.w; start += 1024 {
				if start > 0 {
					if err := runCtx.Err(); err != nil {
						return err
					}
				}
				seg := min(1024, o.w-start)
				if upsampled {
					if err := jxrWriteUpsampledPlanarRow(&uLayout, sy, left+start, seg, start, 1, c0, c1, c2); err != nil {
						return err
					}
				} else {
					var d1, d2, d3 []uint16
					if c1 != nil {
						d1 = c1[start:]
					}
					if c2 != nil {
						d2 = c2[start:]
					}
					if c3 != nil {
						d3 = c3[start:]
					}
					if err := jxrWriteUnsignedPlanarRow(&o.spec, layout, sy, left+start, seg, c0[start:], d1, d2, d3); err != nil {
						return err
					}
				}
				if o.hasAlpha {
					if err := jxrWriteUnsignedPlanarRow(&o.aSpec, aLayout, aSy, o.aLeft+start, seg, aRow[start:], nil, nil, nil); err != nil {
						return err
					}
				}
			}
			pixRow := o.pix[py*o.rowStride : py*o.rowStride+o.w*8]
			switch o.directMode {
			case jxrDirectModeNone:
				jxrWriteDirectCMYK8Row(c0, c1, c2, c3, aRow, 1, o.w, true, pixRow)
			case jxrDirectModePremul:
				displayJXRPremulRow64Slices(isGray, o.precision, c0, c1, c2, aRow, 1, o.w, pixRow)
			case jxrDirectModeICCFast8:
				o.mapping.icc.convertRowNRGBA64(c0, c1, c2, aRow, 1, o.w, pixRow)
			case jxrDirectModeICCCLUT:
				o.mapping.icc.convertRowCLUTNRGBA64(c0, c1, c2, c3, aRow, 1, o.w, o.scale8, pixRow)
			case jxrDirectModeICCMatrix16:
				o.mapping.icc.convertRowMatrix16NRGBA64(c0, c1, c2, aRow, 1, o.w, pixRow)
			case jxrDirectModeCICP:
				displayJXRCICPRow64Slices(isGray, o.precision, &o.mapping.cicp, o.cicpLUT, c0, c1, c2, aRow, 1, o.w, pixRow)
			}
		}
		return runCtx.Err()
	}
	lineCount := y1 - y0
	if rowWorkers > 1 && lineCount >= 4 && o.w*lineCount >= 16384 {
		w := min(rowWorkers, lineCount)
		chunk := (lineCount + w - 1) / w
		tasks := (lineCount + chunk - 1) / chunk
		return runJXRWorkers(ctx, w, tasks, func(runCtx context.Context, task int) error {
			start := y0 + task*chunk
			return emitRange(runCtx, start, min(start+chunk, y1))
		})
	}
	return emitRange(ctx, y0, y1)
}
