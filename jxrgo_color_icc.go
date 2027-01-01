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
	"cmp"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"slices"
	"sort"
)

// jxrICCDisplayWork 保存ICC显示映射解析基础预算字节数
const jxrICCDisplayWork = uint64(512)

// jxrICCMaxChannels 等常量定义ICC整数查表的通道上限、网格轴上限及基础工作预算
const (
	jxrICCMaxChannels  = 15
	jxrICCMaxGridAxes  = 16
	jxrICCLUTWork      = uint64(1536)
	jxrICCMultiLUTWork = uint64(4096)
)

// jxrICCFloatWork 保存ICC浮点管线基础结构工作内存估算字节数
const jxrICCFloatWork = uint64(2048)

// jxrICCSampledSegment 标识ICC浮点分段曲线中的采样查表段类型
const jxrICCSampledSegment = uint16(3)

// jxrICCTargetXYZ 等常量标识ICC输出目标空间类别
const (
	jxrICCTargetXYZ uint8 = iota
	jxrICCTargetLab
	jxrICCTargetRGB
	jxrICCTargetGray
)

// jxrICCMinFloat32 保存ICC单精度规格化最小正数，用于对数公式段定义域保护
const jxrICCMinFloat32 = 1.1754943508222875e-38

// jxrICCMatrixFast8Work 保存三通道八位矩阵曲线预乘查找表的内存预算字节数
const jxrICCMatrixFast8Work = uint64(24576)

// jxrICCRowChunk 定义CLUT与十六位矩阵曲线整行批处理的栈上分块像素宽度
const jxrICCRowChunk = 128

// jxrICCD50White 等变量保存ICC.1规范D50白点及线性转八位sRGB精确阶跃阈值与位索引底表
var (
	jxrICCD50White                     = [3]float64{63190.0 / 65536.0, 1.0, 54061.0 / 65536.0}
	srgbLinear8Thresh, srgbLinear8Base = jxrInitSRGBLinear8Table()
)

// jxrICCTag 保存ICC目录中标签的签名及其有效负载范围
type jxrICCTag struct {
	signature uint32
	start     uint32
	length    uint32
}

// jxrICCTransform 保存媒体相对或绝对色度的矩阵曲线、整数查表或浮点管线及目标转换
type jxrICCTransform struct {
	curves       [3]jxrICCCurve
	matrix       [3][3]float64
	xyzMatrix    [3][3]float64
	pcsScale     [3]float64
	grayXYZ      [3]float64
	grayScale    [3]float64
	channels     int
	grayLab      bool
	extended     bool
	useGrayScale bool
	directOutput bool
	yccPre       *jxrYCCDecoder
	lut          *jxrICCLUT
	floating     *jxrICCFloatTransform
	fast8        *jxrICCMatrixFast8
}

// jxrICCMatrixFast8 保存三通道八位矩阵曲线ICC的预乘列查找表及数学零误差解耦与恒等标记
type jxrICCMatrixFast8 struct {
	rCol        [256][3]float64
	gCol        [256][3]float64
	bCol        [256][3]float64
	lut8        [3][256]byte
	lut16       [3][256]uint16
	decoupled8  bool
	identity8   bool
	decoupled16 bool
	identity16  bool
}

// jxrDisplayMapping 保存已选择的内建显示转换及其源数值解释
type jxrDisplayMapping struct {
	icc    jxrICCTransform
	cicp   jxrCICPColorDisplay
	linear bool
}

// jxrICCCurve 保存ICC曲线函数、预建无符号查找表或引用原配置中按大端存储的等距样本
type jxrICCCurve struct {
	function  uint16
	params    [7]float64
	threshold float64
	table     []byte
	lut       []float64
	lutScale  float64
}

// jxrICCLUT 保存到PCS或目标设备空间的查表模型，表值引用原配置
type jxrICCLUT struct {
	grid                        jxrICCGrid
	input, output               []byte
	inputMatrix                 [9]float64
	inputEntries, outputEntries int
	outputs                     int
	target                      uint8
	hasMatrix                   bool
	legacyLab                   bool
	stages                      *jxrICCStages
}

// jxrICCGrid 保存交错网格及各输入轴的字节跨度
type jxrICCGrid struct {
	data      []byte
	strides   [jxrICCMaxGridAxes]int
	points    [jxrICCMaxGridAxes]byte
	precision int
}

// jxrICCGridAxis 保存单元内的小数位置及相邻顶点的字节跨度
type jxrICCGridAxis struct {
	fraction float64
	stride   int
}

// jxrICCFloatTransform 保存DToB浮点管线各阶段定义与最大中间通道宽度，构造后不可变
type jxrICCFloatTransform struct {
	stages   []jxrICCFloatStage
	maxWidth int
	outputs  int
	target   uint8
}

// jxrICCFloatStage 保存已校验的浮点处理元素及其输出通道数
type jxrICCFloatStage struct {
	kind    string
	outputs int
	matrix  []byte
	curves  []jxrICCSegmentedCurve
	grid    *jxrICCGrid
}

// jxrICCPosition 保存嵌套ICC元素的物理范围、逻辑顺序与共享来源
type jxrICCPosition struct {
	start, end    int
	index, shared int
}

// jxrICCSegmentedCurve 保存ICC浮点曲线的有序分段
type jxrICCSegmentedCurve struct {
	segments []jxrICCFloatSegment
}

// jxrICCFloatSegment 保存分段边界及对原始公式参数或样本的引用
type jxrICCFloatSegment struct {
	lower, upper float64
	left         float64
	data         []byte
	function     uint16
}

// jxrICCStages 保存mAB查表元素的曲线与仿射矩阵
type jxrICCStages struct {
	a      [jxrICCMaxChannels]jxrICCCurve
	b, m   [3]jxrICCCurve
	matrix [12]float64
	affine bool
}

// jxrICCStageExtent 保存一个已验证元素及其对齐填充范围
type jxrICCStageExtent struct {
	start, end int
	curve      bool
}

// jxrICCStageLayout 跟踪元素范围，允许曲线数据共享
type jxrICCStageLayout struct {
	data    []byte
	extents [jxrICCMaxChannels + 8]jxrICCStageExtent
	count   int
}

// jxrReadICCTransform 在预算内按指定渲染意图读取ICC设备到PCS或目标空间的矩阵曲线、整数查表或浮点转换
// 入参: ctx 已规范化Context, profile 原始ICC, info 解码分量, maximum 活动工作内存, intent 渲染意图
// 返回: jxrICCTransform 转换, error 配置格式、转换能力、资源或取消错误
func jxrReadICCTransform(ctx context.Context, profile []byte, info Info, maximum uint64, intent RenderingIntent) (jxrICCTransform, error) {
	var result jxrICCTransform
	if err := ctx.Err(); err != nil {
		return result, err
	}
	if intent > IntentAbsolute {
		return result, fmt.Errorf("%w: ICC rendering intent", ErrInvalid)
	}
	profile, err := jxrICCProfileView(profile)
	if err != nil {
		return result, err
	}
	class, device, pcs := string(profile[12:16]), string(profile[16:20]), string(profile[20:24])
	switch class {
	case "scnr", "mntr", "prtr", "spac", "abst", "link":
	default:
		return result, fmt.Errorf("%w: ICC profile class", ErrUnsupported)
	}
	if class == "abst" && device != "XYZ " && device != "Lab " {
		return jxrICCTransform{}, fmt.Errorf("%w: ICC abstract profile colour space", ErrUnsupported)
	}
	outputs, target, ok := jxrICCTargetSpec(class, pcs)
	result.channels = jxrICCDeviceChannels(device, info)
	if !ok || result.channels == 0 || len(info.Components) < result.channels {
		return jxrICCTransform{}, fmt.Errorf("%w: ICC device channels or connection space", ErrUnsupported)
	}
	result.directOutput = target == jxrICCTargetRGB || target == jxrICCTargetGray
	unsigned := true
	for _, component := range info.Components[:result.channels] {
		if component.Format == SampleUnsigned {
			continue
		}
		if component.Format != SampleFixed && component.Format != SampleFloat {
			return jxrICCTransform{}, fmt.Errorf("%w: ICC input sample encoding", ErrUnsupported)
		}
		unsigned = false
	}
	if info.ColorSpace == ColorYCC && device == "RGB " {
		yccPre, valid := jxrNewYCCDecoder(info, info.ColorEncoding)
		if !valid {
			return jxrICCTransform{}, fmt.Errorf("%w: ICC YCC pre-conversion", ErrUnsupported)
		}
		result.yccPre = &yccPre
	}
	tags, err := jxrReadICCDirectory(ctx, profile, maximum)
	if err != nil {
		return jxrICCTransform{}, err
	}
	white := jxrICCD50White
	wtptData := jxrICCData(profile, tags, 0x77747074)
	if class != "link" || wtptData != nil {
		white, err = jxrICCXYZ(wtptData)
		if err != nil || white[0] <= 0 || white[1] <= 0 || white[2] <= 0 {
			return jxrICCTransform{}, fmt.Errorf("%w: ICC media white point", ErrInvalid)
		}
	}
	available := maximum - uint64(len(tags))*16
	baseMatrix := jxrXYZD50ToSRGB
	outMatrix := baseMatrix
	pcsScale := [3]float64{1, 1, 1}
	if intent == IntentAbsolute && class != "link" && class != "abst" && !(profile[8] == 2 && class == "mntr") {
		pcsScale = [3]float64{white[0] / jxrICCD50White[0], white[1] / jxrICCD50White[1], white[2] / jxrICCD50White[2]}
		outMatrix = jxrICCScaleMatrix(baseMatrix, pcsScale)
	}
	d2bTag, a2bPrimary, a2bFallback := jxrICCIntentTags(intent)
	if class == "link" || class == "abst" {
		d2bTag, a2bPrimary, a2bFallback = 0x44324230, 0x41324230, 0
	}
	if profile[8] == 4 {
		if intent == IntentAbsolute && class != "link" && class != "abst" {
			if data := jxrICCData(profile, tags, 0x44324233); data != nil {
				result.floating, err = jxrReadICCFloatTransformTarget(ctx, data, result.channels, outputs, target, available)
				if err == nil {
					result.matrix = baseMatrix
					result.pcsScale = [3]float64{1, 1, 1}
					return result, ctx.Err()
				}
				if !errors.Is(err, ErrUnsupported) {
					return jxrICCTransform{}, err
				}
			}
		}
		if data := jxrICCData(profile, tags, d2bTag); data != nil {
			result.floating, err = jxrReadICCFloatTransformTarget(ctx, data, result.channels, outputs, target, available)
			if err == nil {
				result.matrix = outMatrix
				result.pcsScale = pcsScale
				return result, ctx.Err()
			}
			if !errors.Is(err, ErrUnsupported) {
				return jxrICCTransform{}, err
			}
		}
	}
	for _, id := range [...]uint32{a2bPrimary, a2bFallback} {
		if id == 0 {
			continue
		}
		if data := jxrICCData(profile, tags, id); data != nil {
			result.lut, err = jxrReadICCLUTTarget(data, result.channels, outputs, target, device == "XYZ ", available)
			if err != nil {
				return jxrICCTransform{}, err
			}
			result.matrix = outMatrix
			result.pcsScale = pcsScale
			return result, ctx.Err()
		}
	}
	if class == "spac" || class == "abst" || class == "link" || device != "GRAY" && (device != "RGB " || pcs != "XYZ " || class == "prtr") {
		return jxrICCTransform{}, fmt.Errorf("%w: ICC profile transform", ErrUnsupported)
	}
	result.grayLab = pcs == "Lab "
	result.extended = !unsigned || result.yccPre != nil
	if result.channels == 1 {
		data := jxrICCData(profile, tags, 0x6b545243)
		if data == nil && !unsigned {
			return jxrICCTransform{}, fmt.Errorf("%w: ICC extended samples require a floating-point or TRC transform", ErrUnsupported)
		}
		result.curves[0], err = jxrReadICCCurve(data)
		if err != nil {
			return jxrICCTransform{}, err
		}
		if !result.extended {
			result.curves[0].buildLUT(info.Components[0].Precision, available)
		}
		result.grayXYZ = [3]float64{jxrICCD50White[0] * pcsScale[0], jxrICCD50White[1] * pcsScale[1], jxrICCD50White[2] * pcsScale[2]}
		if intent == IntentAbsolute {
			result.grayScale = jxrApplyColorMatrix(outMatrix, jxrICCD50White)
			result.useGrayScale = true
		}
		return result, ctx.Err()
	}
	for col, id := range [...]uint32{0x72545243, 0x67545243, 0x62545243} {
		data := jxrICCData(profile, tags, id)
		if data == nil && !unsigned {
			return jxrICCTransform{}, fmt.Errorf("%w: ICC extended samples require a floating-point or matrix-TRC transform", ErrUnsupported)
		}
		result.curves[col], err = jxrReadICCCurve(data)
		if err != nil {
			return jxrICCTransform{}, err
		}
	}
	rem := available
	if !result.extended {
		for col := range 3 {
			precision := info.Components[col].Precision
			shared := false
			for prev := range col {
				if info.Components[prev].Precision == precision && jxrICCCurveSame(&result.curves[prev], &result.curves[col]) {
					result.curves[col].lut = result.curves[prev].lut
					result.curves[col].lutScale = result.curves[prev].lutScale
					shared = true
					break
				}
			}
			if !shared {
				used := result.curves[col].buildLUT(precision, rem)
				rem -= used
			}
		}
	}
	colorants, err := jxrICCColorants(profile, tags)
	if err != nil {
		if !unsigned && jxrICCData(profile, tags, 0x7258595a) == nil {
			return jxrICCTransform{}, fmt.Errorf("%w: ICC extended samples require a floating-point or matrix-TRC transform", ErrUnsupported)
		}
		return jxrICCTransform{}, err
	}
	result.matrix = jxrICCMulMatrix(outMatrix, colorants)
	for row := range 3 {
		for col := range 3 {
			result.xyzMatrix[row][col] = colorants[col][row] * pcsScale[row]
		}
	}
	if !result.extended && !result.directOutput && result.yccPre == nil &&
		info.Components[0].Format == SampleUnsigned && info.Components[0].Precision == 8 && !info.Components[0].Inverted &&
		info.Components[1].Format == SampleUnsigned && info.Components[1].Precision == 8 && !info.Components[1].Inverted &&
		info.Components[2].Format == SampleUnsigned && info.Components[2].Precision == 8 && !info.Components[2].Inverted &&
		rem > jxrICCDisplayWork && jxrICCMatrixFast8Work <= rem-jxrICCDisplayWork {
		result.fast8 = buildJXRICCMatrixFast8(&result)
	}
	return result, ctx.Err()
}

// jxrInitSRGBLinear8Table 校准线性光到八位sRGB的全部二百五十五个精确跳变阈值并构建十六进制位索引桶底表
// 返回: [256]float64 单调跳变阈值表, [1664]byte 位索引桶底值表
func jxrInitSRGBLinear8Table() ([256]float64, [1664]byte) {
	var thresh [256]float64
	const linearLimit = 0.0031308 * 12.92
	for k := range 255 {
		s := (float64(k) + 0.5) / 255.0
		var t float64
		if s <= linearLimit {
			t = s / 12.92
		} else {
			t = math.Pow((s+0.055)/1.055, 2.4)
		}
		for displayByte(displayLinear(t)) <= byte(k) {
			t = math.Nextafter(t, 2)
		}
		for {
			prev := math.Nextafter(t, 0)
			if displayByte(displayLinear(prev)) <= byte(k) {
				break
			}
			t = prev
		}
		thresh[k] = t
	}
	thresh[255] = 2.0
	var base [1664]byte
	for idx := range len(base) {
		vLo := math.Float64frombits(uint64(idx+(1010<<7)) << 45)
		base[idx] = displayByte(displayLinear(vLo))
	}
	return thresh, base
}

// srgbEncodeLinear8 通过IEEE-754浮点位索引与精确单调阈值校准将线性光零误差编码为八位sRGB字节
// 入参: v 线性光分量值
// 返回: byte 八位sRGB字节
func srgbEncodeLinear8(v float64) byte {
	if !(v >= 1.0/8192.0) {
		return 0
	}
	if v >= 1 {
		return 255
	}
	q := srgbLinear8Base[(math.Float64bits(v)>>45)-(1010<<7)]
	if v >= srgbLinear8Thresh[q] {
		q++
	}
	return q
}

// buildJXRICCMatrixFast8 构建三通道八位矩阵曲线ICC的预乘列查找表，并利用区间单调极值在常数时间内严格证明解耦与恒等性
// 入参: transform 已完成曲线与矩阵构造的三通道ICC转换指针
// 返回: *jxrICCMatrixFast8 预计算快路径表，含非有限值时返回nil
func buildJXRICCMatrixFast8(transform *jxrICCTransform) *jxrICCMatrixFast8 {
	f := &jxrICCMatrixFast8{}
	var minCol, maxCol [3][3]float64
	m := &transform.matrix
	for v := range 256 {
		x := float64(v) / 255.0
		t0 := transform.curves[0].value(x)
		t1 := transform.curves[1].value(x)
		t2 := transform.curves[2].value(x)
		for row := range 3 {
			c0 := m[row][0] * t0
			c1 := m[row][1] * t1
			c2 := m[row][2] * t2
			if !geometryFinite(c0) || !geometryFinite(c1) || !geometryFinite(c2) {
				return nil
			}
			f.rCol[v][row], f.gCol[v][row], f.bCol[v][row] = c0, c1, c2
			if v == 0 {
				minCol[row][0], maxCol[row][0] = c0, c0
				minCol[row][1], maxCol[row][1] = c1, c1
				minCol[row][2], maxCol[row][2] = c2, c2
			} else {
				minCol[row][0], maxCol[row][0] = min(minCol[row][0], c0), max(maxCol[row][0], c0)
				minCol[row][1], maxCol[row][1] = min(minCol[row][1], c1), max(maxCol[row][1], c1)
				minCol[row][2], maxCol[row][2] = min(minCol[row][2], c2), max(maxCol[row][2], c2)
			}
		}
	}
	dec8, id8 := true, true
	dec16, id16 := true, true
	for v := range 256 {
		lo0 := (f.rCol[v][0] + minCol[0][1]) + minCol[0][2]
		hi0 := (f.rCol[v][0] + maxCol[0][1]) + maxCol[0][2]
		lo1 := (minCol[1][0] + f.gCol[v][1]) + minCol[1][2]
		hi1 := (maxCol[1][0] + f.gCol[v][1]) + maxCol[1][2]
		lo2 := (minCol[2][0] + minCol[2][1]) + f.bCol[v][2]
		hi2 := (maxCol[2][0] + maxCol[2][1]) + f.bCol[v][2]
		los := [3]float64{lo0, lo1, lo2}
		his := [3]float64{hi0, hi1, hi2}
		bv := byte(v)
		wv := uint16(v) * 257
		for row := range 3 {
			if dec8 {
				qLo8, qHi8 := srgbEncodeLinear8(los[row]), srgbEncodeLinear8(his[row])
				if qLo8 != qHi8 {
					dec8, id8 = false, false
				} else {
					f.lut8[row][v] = qLo8
					if qLo8 != bv {
						id8 = false
					}
				}
			}
			if dec16 {
				qLo16, qHi16 := displayLinearWord(los[row]), displayLinearWord(his[row])
				if qLo16 != qHi16 {
					dec16, id16 = false, false
				} else {
					f.lut16[row][v] = qLo16
					if qLo16 != wv {
						id16 = false
					}
				}
			}
		}
	}
	f.decoupled8, f.identity8 = dec8, dec8 && id8
	f.decoupled16, f.identity16 = dec16, dec16 && id16
	return f
}

// jxrEvalICCTableChunk 对整块双精度浮点缓冲执行传统单通道ICC查找表线性插值
// 入参: table 依次排列的单通道表, channel 表索引, entries 每表样本数, precision 每样本字节数, buf 待原地变换的分量切片, n 元素数量, needClamp 是否需要NaN保护与单位区间裁剪
func jxrEvalICCTableChunk(table []byte, channel, entries, precision int, buf []float64, n int, needClamp bool) {
	last := entries - 1
	lastF := float64(last)
	if precision == 1 {
		base := channel * entries
		tab := table[base : base+entries]
		_ = tab[last]
		if !needClamp {
			for i := range n {
				pos := float64(buf[i] * lastF)
				low := int(pos)
				hi := low + 1
				if hi > last {
					hi = last
				}
				a := jxrByteToFloat64[tab[low]]
				b := jxrByteToFloat64[tab[hi]]
				buf[i] = a + float64((b-a)*(pos-float64(low)))
			}
			return
		}
		for i := range n {
			v := buf[i]
			if math.IsNaN(v) || v < 0 {
				v = 0
			} else if v > 1 {
				v = 1
			}
			pos := float64(v * lastF)
			low := int(pos)
			hi := low + 1
			if hi > last {
				hi = last
			}
			a := jxrByteToFloat64[tab[low]]
			b := jxrByteToFloat64[tab[hi]]
			buf[i] = a + float64((b-a)*(pos-float64(low)))
		}
		return
	}
	base := channel * entries * 2
	tab := table[base : base+entries*2]
	_ = tab[entries*2-1]
	if !needClamp {
		for i := range n {
			pos := float64(buf[i] * lastF)
			low := int(pos)
			hi := low + 1
			if hi > last {
				hi = last
			}
			a := float64(binary.BigEndian.Uint16(tab[low*2:])) / 65535
			b := float64(binary.BigEndian.Uint16(tab[hi*2:])) / 65535
			buf[i] = a + float64((b-a)*(pos-float64(low)))
		}
		return
	}
	for i := range n {
		v := buf[i]
		if math.IsNaN(v) || v < 0 {
			v = 0
		} else if v > 1 {
			v = 1
		}
		pos := float64(v * lastF)
		low := int(pos)
		hi := low + 1
		if hi > last {
			hi = last
		}
		a := float64(binary.BigEndian.Uint16(tab[low*2:])) / 65535
		b := float64(binary.BigEndian.Uint16(tab[hi*2:])) / 65535
		buf[i] = a + float64((b-a)*(pos-float64(low)))
	}
}

// jxrEvalICCCurveChunk 对整块双精度缓冲原地应用ICC单通道曲线求值，恒等且无需裁剪时直接跳过
// 入参: curve ICC单通道曲线指针, buf 待原地变换的分量切片, n 元素数量, needClamp 是否可能越界需要裁剪
func jxrEvalICCCurveChunk(curve *jxrICCCurve, buf []float64, n int, needClamp bool) {
	if curve.isIdentity() {
		if !needClamp {
			return
		}
		for i := range n {
			buf[i] = colorClamp(buf[i])
		}
		return
	}
	for i := range n {
		buf[i] = curve.value(buf[i])
	}
}

// jxrPackICCChunkNRGBA8 将一段已变换的线性scRGB或直出sRGB浮点三通道与可选透明度打包为八位NRGBA字节
// 入参: out0, out1, out2 三通道浮点切片, a0 可选透明度源切片, step 透明度像素步长, n 元素数量, directOutput 是否直出sRGB值, is8 透明度是否八位无符号, dst 目标八位RGBA切片
func jxrPackICCChunkNRGBA8(out0, out1, out2 []float64, a0 []uint16, step, n int, directOutput, is8 bool, dst []byte) {
	if directOutput {
		if a0 == nil {
			for i := range n {
				di := i * 4
				dst[di], dst[di+1], dst[di+2], dst[di+3] = displayByte(out0[i]), displayByte(out1[i]), displayByte(out2[i]), 0xff
			}
			return
		}
		if is8 {
			for i, si := 0, 0; i < n; i, si = i+1, si+step {
				di := i * 4
				dst[di], dst[di+1], dst[di+2], dst[di+3] = displayByte(out0[i]), displayByte(out1[i]), displayByte(out2[i]), byte(a0[si])
			}
			return
		}
		for i, si := 0, 0; i < n; i, si = i+1, si+step {
			di := i * 4
			dst[di], dst[di+1], dst[di+2], dst[di+3] = displayByte(out0[i]), displayByte(out1[i]), displayByte(out2[i]), displayByte(float64(a0[si])/65535.0)
		}
		return
	}
	if a0 == nil {
		for i := range n {
			di := i * 4
			dst[di], dst[di+1], dst[di+2], dst[di+3] = srgbEncodeLinear8(out0[i]), srgbEncodeLinear8(out1[i]), srgbEncodeLinear8(out2[i]), 0xff
		}
		return
	}
	if is8 {
		for i, si := 0, 0; i < n; i, si = i+1, si+step {
			di := i * 4
			dst[di], dst[di+1], dst[di+2], dst[di+3] = srgbEncodeLinear8(out0[i]), srgbEncodeLinear8(out1[i]), srgbEncodeLinear8(out2[i]), byte(a0[si])
		}
		return
	}
	for i, si := 0, 0; i < n; i, si = i+1, si+step {
		di := i * 4
		dst[di], dst[di+1], dst[di+2], dst[di+3] = srgbEncodeLinear8(out0[i]), srgbEncodeLinear8(out1[i]), srgbEncodeLinear8(out2[i]), displayByte(float64(a0[si])/65535.0)
	}
}

// jxrPackICCChunkNRGBA64 将一段已变换的线性scRGB或直出sRGB浮点三通道与可选透明度打包为大端十六位NRGBA64字节
// 入参: out0, out1, out2 三通道浮点切片, a0 可选透明度源切片, step 透明度像素步长, n 元素数量, directOutput 是否直出sRGB值, is8 透明度是否八位无符号, dst 目标大端十六位RGBA切片
func jxrPackICCChunkNRGBA64(out0, out1, out2 []float64, a0 []uint16, step, n int, directOutput, is8 bool, dst []byte) {
	if directOutput {
		if a0 == nil {
			for i := range n {
				rv, gv, bv := uint64(displayWord(out0[i])), uint64(displayWord(out1[i])), uint64(displayWord(out2[i]))
				binary.BigEndian.PutUint64(dst[i*8:], rv<<48|gv<<32|bv<<16|0xffff)
			}
			return
		}
		if is8 {
			for i, si := 0, 0; i < n; i, si = i+1, si+step {
				rv, gv, bv, av := uint64(displayWord(out0[i])), uint64(displayWord(out1[i])), uint64(displayWord(out2[i])), uint64(byte(a0[si]))*0x0101
				binary.BigEndian.PutUint64(dst[i*8:], rv<<48|gv<<32|bv<<16|av)
			}
			return
		}
		for i, si := 0, 0; i < n; i, si = i+1, si+step {
			rv, gv, bv, av := uint64(displayWord(out0[i])), uint64(displayWord(out1[i])), uint64(displayWord(out2[i])), uint64(a0[si])
			binary.BigEndian.PutUint64(dst[i*8:], rv<<48|gv<<32|bv<<16|av)
		}
		return
	}
	if a0 == nil {
		for i := range n {
			rv, gv, bv := uint64(displayLinearWord(out0[i])), uint64(displayLinearWord(out1[i])), uint64(displayLinearWord(out2[i]))
			binary.BigEndian.PutUint64(dst[i*8:], rv<<48|gv<<32|bv<<16|0xffff)
		}
		return
	}
	if is8 {
		for i, si := 0, 0; i < n; i, si = i+1, si+step {
			rv, gv, bv, av := uint64(displayLinearWord(out0[i])), uint64(displayLinearWord(out1[i])), uint64(displayLinearWord(out2[i])), uint64(byte(a0[si]))*0x0101
			binary.BigEndian.PutUint64(dst[i*8:], rv<<48|gv<<32|bv<<16|av)
		}
		return
	}
	for i, si := 0, 0; i < n; i, si = i+1, si+step {
		rv, gv, bv, av := uint64(displayLinearWord(out0[i])), uint64(displayLinearWord(out1[i])), uint64(displayLinearWord(out2[i])), uint64(a0[si])
		binary.BigEndian.PutUint64(dst[i*8:], rv<<48|gv<<32|bv<<16|av)
	}
}

// jxrPackICCChunkLinear 将一段已变换的线性scRGB或直出sRGB浮点三通道与可选透明度写入线性scRGB浮点目标切片
// 入参: out0, out1, out2 三通道浮点切片, a0 可选透明度源切片, step 透明度像素步长, n 元素数量, directOutput 是否直出sRGB值, is8 透明度是否八位无符号, dst 目标线性浮点切片
func jxrPackICCChunkLinear(out0, out1, out2 []float64, a0 []uint16, step, n int, directOutput, is8 bool, dst []float64) {
	if directOutput {
		if a0 == nil {
			for i := range n {
				di := i * 4
				dst[di] = jxrCICPInverseTransfer(out0[i], 13, true)
				dst[di+1] = jxrCICPInverseTransfer(out1[i], 13, true)
				dst[di+2] = jxrCICPInverseTransfer(out2[i], 13, true)
				dst[di+3] = 1
			}
			return
		}
		if is8 {
			for i, si := 0, 0; i < n; i, si = i+1, si+step {
				di := i * 4
				dst[di] = jxrCICPInverseTransfer(out0[i], 13, true)
				dst[di+1] = jxrCICPInverseTransfer(out1[i], 13, true)
				dst[di+2] = jxrCICPInverseTransfer(out2[i], 13, true)
				dst[di+3] = jxrByteToFloat64[byte(a0[si])]
			}
			return
		}
		for i, si := 0, 0; i < n; i, si = i+1, si+step {
			di := i * 4
			dst[di] = jxrCICPInverseTransfer(out0[i], 13, true)
			dst[di+1] = jxrCICPInverseTransfer(out1[i], 13, true)
			dst[di+2] = jxrCICPInverseTransfer(out2[i], 13, true)
			dst[di+3] = float64(a0[si]) / 65535.0
		}
		return
	}
	if a0 == nil {
		for i := range n {
			di := i * 4
			dst[di], dst[di+1], dst[di+2], dst[di+3] = out0[i], out1[i], out2[i], 1
		}
		return
	}
	if is8 {
		for i, si := 0, 0; i < n; i, si = i+1, si+step {
			di := i * 4
			dst[di], dst[di+1], dst[di+2], dst[di+3] = out0[i], out1[i], out2[i], jxrByteToFloat64[byte(a0[si])]
		}
		return
	}
	for i, si := 0, 0; i < n; i, si = i+1, si+step {
		di := i * 4
		dst[di], dst[di+1], dst[di+2], dst[di+3] = out0[i], out1[i], out2[i], float64(a0[si])/65535.0
	}
}

// jxrICCTargetSpec 按配置类与PCS签名确定输出通道数和目标空间类别
// 入参: class 配置类签名, pcs 目标连接空间签名
// 返回: int 输出通道数, uint8 目标空间类别, bool 组合是否受支持
func jxrICCTargetSpec(class, pcs string) (int, uint8, bool) {
	switch pcs {
	case "XYZ ":
		return 3, jxrICCTargetXYZ, true
	case "Lab ":
		return 3, jxrICCTargetLab, true
	case "RGB ":
		if class == "link" {
			return 3, jxrICCTargetRGB, true
		}
	case "GRAY":
		if class == "link" {
			return 1, jxrICCTargetGray, true
		}
	}
	return 0, 0, false
}

// jxrICCScaleMatrix 按列缩放三阶输出矩阵，等价于矩阵右乘对角白点缩放阵
// 入参: matrix 基础三阶输出矩阵, scale 三通道白点比例因子
// 返回: [3][3]float64 缩放后的三阶矩阵
func jxrICCScaleMatrix(matrix [3][3]float64, scale [3]float64) [3][3]float64 {
	var result [3][3]float64
	for row := range 3 {
		for col := range 3 {
			result[row][col] = matrix[row][col] * scale[col]
		}
	}
	return result
}

// jxrICCIntentTags 按ICC.1规范返回渲染意图对应的D2B与A2B标签签名及回退标签
// 入参: intent 已校验的渲染意图
// 返回: uint32 D2B标签, uint32 首选A2B标签, uint32 回退A2B标签，无需回退时为零
func jxrICCIntentTags(intent RenderingIntent) (uint32, uint32, uint32) {
	switch intent {
	case IntentPerceptual:
		return 0x44324230, 0x41324230, 0
	case IntentSaturation:
		return 0x44324232, 0x41324232, 0x41324230
	default:
		return 0x44324231, 0x41324231, 0x41324230
	}
}

// jxrICCColorants 读取三个PCS XYZ色度矩阵列
// 入参: profile ICC配置字节, tags 已排序标签目录
// 返回: [3][3]float64 RGB到PCS XYZ矩阵, error 标签或数值错误
func jxrICCColorants(profile []byte, tags []jxrICCTag) ([3][3]float64, error) {
	var colorants [3][3]float64
	for col, id := range [...]uint32{0x7258595a, 0x6758595a, 0x6258595a} {
		value, err := jxrICCXYZ(jxrICCData(profile, tags, id))
		if err != nil {
			return [3][3]float64{}, err
		}
		colorants[col] = value
	}
	return colorants, nil
}

// jxrICCProfileView 校验ICC头并将读取范围限制在配置声明的大小内
// 入参: profile 原始ICC配置字节
// 返回: []byte 有效ICC配置切片, error 头部、长度或版本错误
func jxrICCProfileView(profile []byte) ([]byte, error) {
	if len(profile) < 132 || string(profile[36:40]) != "acsp" {
		return nil, fmt.Errorf("%w: ICC profile header", ErrInvalid)
	}
	size := uint64(binary.BigEndian.Uint32(profile))
	if size < 132 || size > uint64(len(profile)) {
		return nil, fmt.Errorf("%w: ICC profile size", ErrInvalid)
	}
	if profile[8] != 2 && profile[8] != 4 {
		return nil, fmt.Errorf("%w: ICC profile version", ErrUnsupported)
	}
	return profile[:size], nil
}

// jxrICCDeviceChannels 核对已知设备通道顺序及ICC xCLR的声明数量
// 入参: device ICC设备色彩签名, info 原生分量描述
// 返回: int 匹配的通道数，零表示无可用解释
func jxrICCDeviceChannels(device string, info Info) int {
	count := 0
	switch device {
	case "GRAY":
		if info.ColorSpace == ColorGray || info.ColorSpace == ColorMultiChannel {
			count = 1
		}
	case "RGB ":
		if info.ColorSpace == ColorRGB || info.ColorSpace == ColorYCC || info.ColorSpace == ColorMultiChannel {
			count = 3
		}
	case "YCbr":
		if info.ColorSpace == ColorYCC || info.ColorSpace == ColorMultiChannel {
			count = 3
		}
	case "XYZ ", "Lab ":
		if info.ColorSpace == ColorRGB || info.ColorSpace == ColorMultiChannel {
			count = 3
		}
	case "CMYK":
		if info.ColorSpace == ColorCMYK || info.ColorSpace == ColorCMYKDirect || info.ColorSpace == ColorMultiChannel {
			count = 4
		}
	default:
		if info.ColorSpace == ColorMultiChannel && device[1:] == "CLR" {
			switch prefix := device[0]; {
			case prefix >= '2' && prefix <= '9':
				count = int(prefix - '0')
			case prefix >= 'A' && prefix <= 'F':
				count = int(prefix - 'A' + 10)
			}
		}
	}
	if count != info.Channels {
		return 0
	}
	return count
}

// jxrReadICCDirectory 校验标签边界与重叠，允许多个签名引用同一完整标签
// 入参: ctx 已规范化Context, profile 已限定的ICC范围, maximum 工作额度
// 返回: []jxrICCTag 按签名排序的目录, error 格式、资源或取消错误
func jxrReadICCDirectory(ctx context.Context, profile []byte, maximum uint64) ([]jxrICCTag, error) {
	count := uint64(binary.BigEndian.Uint32(profile[128:]))
	size := uint64(len(profile))
	if count > (size-132)/12 {
		return nil, fmt.Errorf("%w: ICC tag count", ErrInvalid)
	}
	if maximum < jxrICCDisplayWork || count > (maximum-jxrICCDisplayWork)/16 || count > uint64(^uint(0)>>1)/16 {
		return nil, fmt.Errorf("%w: ICC tag directory storage", ErrLimit)
	}
	first := 132 + 12*count
	tags := make([]jxrICCTag, int(count))
	for i := range tags {
		if i&1023 == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		at := 132 + i*12
		tag := jxrICCTag{binary.BigEndian.Uint32(profile[at:]), binary.BigEndian.Uint32(profile[at+4:]), binary.BigEndian.Uint32(profile[at+8:])}
		start, length := uint64(tag.start), uint64(tag.length)
		if start%4 != 0 || start < first || start > size || length < 8 || length > size-start {
			return nil, fmt.Errorf("%w: ICC tag extent", ErrInvalid)
		}
		tags[i] = tag
	}
	slices.SortFunc(tags, func(a, b jxrICCTag) int {
		return cmp.Compare(a.start, b.start)
	})
	for i := 1; i < len(tags); i++ {
		if i&1023 == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		a, b := tags[i-1], tags[i]
		if a.start == b.start && a.length == b.length {
			continue
		}
		if uint64(a.start)+uint64(a.length) > uint64(b.start) {
			return nil, fmt.Errorf("%w: overlapping ICC tags", ErrInvalid)
		}
	}
	slices.SortFunc(tags, func(a, b jxrICCTag) int {
		return cmp.Compare(a.signature, b.signature)
	})
	for i := 1; i < len(tags); i++ {
		if tags[i-1].signature == tags[i].signature {
			return nil, fmt.Errorf("%w: duplicate ICC tag", ErrInvalid)
		}
	}
	return tags, ctx.Err()
}

// jxrICCData 查找已验证的指定标签，切片引用原始配置
// 入参: profile ICC数据, tags 已排序目录, signature 标签签名
// 返回: []byte 原始标签，缺省时为nil
func jxrICCData(profile []byte, tags []jxrICCTag, signature uint32) []byte {
	index, found := slices.BinarySearchFunc(tags, signature, func(tag jxrICCTag, value uint32) int {
		return cmp.Compare(tag.signature, value)
	})
	if !found {
		return nil
	}
	tag := tags[index]
	return profile[tag.start : uint64(tag.start)+uint64(tag.length)]
}

// jxrICCXYZ 读取一个ICC XYZType三刺激值
// 入参: data 单一XYZ标签
// 返回: [3]float64 有符号定点XYZ, error 标签格式错误
func jxrICCXYZ(data []byte) ([3]float64, error) {
	var xyz [3]float64
	if len(data) != 20 || string(data[:4]) != "XYZ " || binary.BigEndian.Uint32(data[4:]) != 0 {
		return xyz, fmt.Errorf("%w: ICC XYZ tag", ErrInvalid)
	}
	for i := range xyz {
		xyz[i] = jxrICCFixed(data[8+4*i:])
	}
	return xyz, nil
}

// jxrICCMulMatrix 将左乘输出矩阵与按列存放的源色度矩阵相乘
// 入参: left 左乘三阶输出矩阵, columns 源配置的D50 PCS色度列
// 返回: [3][3]float64 合并后的三阶线性转换矩阵
func jxrICCMulMatrix(left, columns [3][3]float64) [3][3]float64 {
	var result [3][3]float64
	for row := range 3 {
		for col := range 3 {
			for k := range 3 {
				result[row][col] += left[row][k] * columns[col][k]
			}
		}
	}
	return result
}

// jxrBasicRasterDisplay 选择原有的基本显示解释，并对无元数据YCC采用T.832默认sYCC策略
// 入参: info 原生元数据, peakNits 可选HDR峰值亮度，零值采用标准标称峰值
// 返回: jxrDisplayMapping 基本显示转换, error 颜色能力错误
func jxrBasicRasterDisplay(info Info, peakNits float64) (jxrDisplayMapping, error) {
	if len(info.ICCProfile) != 0 {
		return jxrDisplayMapping{}, fmt.Errorf("%w: display color interpretation", ErrUnsupported)
	}
	if info.ColorEncoding == nil && info.ColorHint != ColorHintUnspecified && info.ColorSpace == ColorYCC {
		if mapping, supported := jxrCICPDisplay(info, ColorEncoding{Primaries: 1, Transfer: 13, Matrix: 5, FullRange: true}, peakNits); supported {
			return mapping, nil
		}
		return jxrDisplayMapping{}, fmt.Errorf("%w: display color interpretation", ErrUnsupported)
	}
	return jxrDisplayColorEncoding(info, peakNits)
}

// jxrManagedRasterDisplay 启用支持的ICC模型，缺少ICC时沿用基本显示策略
// 入参: ctx 已规范化Context, info 原生元数据, maximum 色彩转换工作额度, peakNits 可选HDR峰值亮度, intent ICC渲染意图
// 返回: jxrDisplayMapping 显示转换, error 颜色、格式、资源或取消错误
func jxrManagedRasterDisplay(ctx context.Context, info Info, maximum uint64, peakNits float64, intent RenderingIntent) (jxrDisplayMapping, error) {
	if len(info.ICCProfile) == 0 {
		return jxrBasicRasterDisplay(info, peakNits)
	}
	icc, err := jxrReadICCTransform(ctx, info.ICCProfile, info, maximum, intent)
	return jxrDisplayMapping{icc: icc}, err
}

// jxrICCCurveSame 判断两条ICC色调曲线是否具有完全相同的定义，用于多通道共享预建查找表
// 入参: a, b 待比较曲线指针
// 返回: bool 定义完全一致时为真
func jxrICCCurveSame(a, b *jxrICCCurve) bool {
	if a.function != b.function || a.params != b.params || a.threshold != b.threshold || len(a.table) != len(b.table) {
		return false
	}
	return len(a.table) == 0 || &a.table[0] == &b.table[0]
}

// jxrICCCurveSize 确定独立或嵌入曲线的有效字节长度
// 入参: data 曲线起始位置的可用字节
// 返回: int 曲线长度, error 格式或函数能力错误
func jxrICCCurveSize(data []byte) (int, error) {
	if len(data) < 12 || binary.BigEndian.Uint32(data[4:]) != 0 {
		return 0, fmt.Errorf("%w: ICC tone curve header", ErrInvalid)
	}
	var size uint64
	switch string(data[:4]) {
	case "curv":
		size = 12 + 2*uint64(binary.BigEndian.Uint32(data[8:]))
	case "para":
		function := binary.BigEndian.Uint16(data[8:])
		if binary.BigEndian.Uint16(data[10:]) != 0 {
			return 0, fmt.Errorf("%w: ICC parametric curve reserved field", ErrInvalid)
		}
		if function > 4 {
			return 0, fmt.Errorf("%w: ICC parametric curve function", ErrUnsupported)
		}
		size = uint64(12 + 4*[...]int{1, 3, 4, 5, 7}[function])
	default:
		return 0, fmt.Errorf("%w: ICC tone curve type", ErrUnsupported)
	}
	if size > uint64(len(data)) {
		return 0, fmt.Errorf("%w: ICC tone curve extent", ErrInvalid)
	}
	return int(size), nil
}

// jxrReadICCCurve 读取ICC的curveType及parametricCurveType函数0至4
// 入参: data 指定曲线的完整标签
// 返回: jxrICCCurve 已校验曲线, error 格式或函数能力错误
func jxrReadICCCurve(data []byte) (jxrICCCurve, error) {
	var curve jxrICCCurve
	size, err := jxrICCCurveSize(data)
	if err != nil {
		return curve, err
	}
	if pad := len(data) - size; pad > (-size&3) || !jxrICCZero(data[size:]) {
		return curve, fmt.Errorf("%w: ICC tone curve extent", ErrInvalid)
	}
	if string(data[:4]) == "curv" {
		curve.params[0] = 1
		switch {
		case size == 14:
			curve.params[0] = float64(binary.BigEndian.Uint16(data[12:])) / 256
		case size == 16 && binary.BigEndian.Uint16(data[12:]) == 0 && binary.BigEndian.Uint16(data[14:]) == 65535:
		case size > 14:
			curve.table = data[12:size]
		}
		return curve, nil
	}
	curve.function = binary.BigEndian.Uint16(data[8:])
	for i := range (size - 12) / 4 {
		curve.params[i] = jxrICCFixed(data[12+4*i:])
	}
	if err := curve.checkDomain(); err != nil {
		return jxrICCCurve{}, err
	}
	return curve, nil
}

// jxrICCPowPositive 安全计算参数化曲线非负底数幂函数，防止负底数或零底数负幂产生非有限值
// 入参: base 幂函数底数, exponent 指数
// 返回: float64 有限幂值
func jxrICCPowPositive(base, exponent float64) float64 {
	if exponent == 0 {
		return 1
	}
	if base <= 0 {
		return 0
	}
	return math.Pow(base, exponent)
}

// jxrICCFixed 将ICC的s15Fixed16字段转为浮点值
// 入参: data 起始于字段的大端字节
// 返回: float64 有符号数值
func jxrICCFixed(data []byte) float64 {
	return float64(int32(binary.BigEndian.Uint32(data))) / 65536
}

// jxrReadICCLUTTarget 读取ICC整数查表模型，支持1或3输出通道、目标空间类别及XYZ输入矩阵
// 入参: data 完整标签, channels 源设备通道数, outputs 输出通道数, target 输出目标空间类别, xyzInput 输入空间是否为XYZ, maximum 查表工作额度
// 返回: *jxrICCLUT 已验证查表, error 格式、能力或额度错误
func jxrReadICCLUTTarget(data []byte, channels, outputs int, target uint8, xyzInput bool, maximum uint64) (*jxrICCLUT, error) {
	if len(data) < 12 || binary.BigEndian.Uint32(data[4:]) != 0 || int(data[8]) != channels || int(data[9]) != outputs {
		return nil, fmt.Errorf("%w: ICC lookup header or channels", ErrInvalid)
	}
	switch string(data[:4]) {
	case "mAB ":
		if maximum < jxrICCMultiLUTWork {
			return nil, fmt.Errorf("%w: ICC multi-stage lookup storage", ErrLimit)
		}
		return jxrReadICCStages(data, channels, outputs, target)
	case "mft1", "mft2":
	default:
		return nil, fmt.Errorf("%w: ICC lookup type", ErrUnsupported)
	}
	if maximum < jxrICCLUTWork {
		return nil, fmt.Errorf("%w: ICC lookup storage", ErrLimit)
	}
	return jxrReadICCLegacyLUT(data, channels, outputs, target, xyzInput)
}

// jxrReadICCLegacyLUT 校验传统输入表、网格和输出表的精度及精确字节范围
// 入参: data 完整传统标签, channels 源设备通道数, outputs 输出通道数, target 输出目标空间类别, xyzInput 输入空间是否为XYZ
// 返回: *jxrICCLUT 已验证查表, error 格式错误
func jxrReadICCLegacyLUT(data []byte, channels, outputs int, target uint8, xyzInput bool) (*jxrICCLUT, error) {
	header, precision, inputs, outEntries := 48, 1, 256, 256
	if string(data[:4]) == "mft2" {
		header, precision = 52, 2
		if len(data) < header {
			return nil, fmt.Errorf("%w: ICC 16-bit lookup header", ErrInvalid)
		}
		inputs = int(binary.BigEndian.Uint16(data[48:]))
		outEntries = int(binary.BigEndian.Uint16(data[50:]))
	}
	if len(data) < header || data[11] != 0 || inputs < 2 || inputs > 4096 || outEntries < 2 || outEntries > 4096 {
		return nil, fmt.Errorf("%w: ICC lookup table header", ErrInvalid)
	}
	var inputMatrix [9]float64
	hasMatrix := false
	if xyzInput {
		for index := range 9 {
			raw := binary.BigEndian.Uint32(data[12+4*index:])
			var expected uint32
			if index%4 == 0 {
				expected = 65536
			}
			inputMatrix[index] = jxrICCFixed(data[12+4*index:])
			if raw != expected {
				hasMatrix = true
			}
		}
	}
	inputEnd := header + channels*inputs*precision
	outputLen := outputs * outEntries * precision
	if inputEnd > len(data) || outputLen > len(data)-inputEnd {
		return nil, fmt.Errorf("%w: ICC lookup table extent", ErrInvalid)
	}
	var points [jxrICCMaxGridAxes]byte
	for index := range channels {
		points[index] = data[10]
	}
	grid, err := jxrReadICCGrid(data[inputEnd:len(data)-outputLen], points[:channels], outputs, precision)
	if err != nil {
		return nil, err
	}
	outputStart := inputEnd + len(grid.data)
	exactEnd := outputStart + outputLen
	if pad := len(data) - exactEnd; pad > (-exactEnd&3) || !jxrICCZero(data[exactEnd:]) {
		return nil, fmt.Errorf("%w: ICC lookup grid extent", ErrInvalid)
	}
	return &jxrICCLUT{
		grid: grid, input: data[header:inputEnd], output: data[outputStart:exactEnd],
		inputMatrix: inputMatrix, hasMatrix: hasMatrix,
		inputEntries: inputs, outputEntries: outEntries, outputs: outputs,
		target: target, legacyLab: target == jxrICCTargetLab && precision == 2,
	}, nil
}

// jxrReadICCGrid 从最后一轴计算跨度，每次乘法前检查表长
// 入参: data 可用网格字节, points 各轴的网格点数, outputs 输出通道数, precision 每分量的字节数
// 返回: jxrICCGrid 已验证网格, error 格式错误
func jxrReadICCGrid(data []byte, points []byte, outputs, precision int) (jxrICCGrid, error) {
	grid := jxrICCGrid{precision: precision}
	copy(grid.points[:], points)
	stride := outputs * precision
	for index := len(points) - 1; index >= 0; index-- {
		count := int(points[index])
		if count < 2 || stride > len(data)/count {
			return jxrICCGrid{}, fmt.Errorf("%w: ICC lookup grid dimensions", ErrInvalid)
		}
		grid.strides[index] = stride
		stride *= count
	}
	grid.data = data[:stride]
	return grid, nil
}

// jxrICCGridSample 读取整数或浮点网格值
// 入参: data 已校验表值, at 字节位置, precision 样本字节数
// 返回: float64 网格值
func jxrICCGridSample(data []byte, at, precision int) float64 {
	if precision == 4 {
		return jxrICCFloat32(data[at:])
	}
	return jxrICCNormalized(data, at, precision)
}

// jxrICCNormalized 按标签精度读取一个归一化整数样本
// 入参: data 已校验表值, at 样本字节位置, precision 每分量的字节数
// 返回: float64 归一化值
func jxrICCNormalized(data []byte, at, precision int) float64 {
	if precision == 1 {
		return float64(data[at]) / 255
	}
	return float64(binary.BigEndian.Uint16(data[at:])) / 65535
}

// jxrICCTableValue 按相邻均匀样本对传统单通道表进行线性插值
// 入参: table 依次排列的单通道表, channel 表索引, entries 每表样本数, precision 每样本字节数, value 单位输入值
// 返回: float64 归一化结果
func jxrICCTableValue(table []byte, channel, entries, precision int, value float64) float64 {
	if math.IsNaN(value) {
		value = 0
	}
	last := entries - 1
	position := float64(colorClamp(value) * float64(last))
	low := int(position)
	base := channel * entries
	a := jxrICCNormalized(table, (base+low)*precision, precision)
	b := jxrICCNormalized(table, (base+min(low+1, last))*precision, precision)
	return a + float64((b-a)*(position-float64(low)))
}

// jxrICCLabXYZ 将实际CIE Lab分量转换为D50 XYZ
// 入参: l,a,b 实际Lab数值
// 返回: [3]float64 未量化的D50 XYZ
func jxrICCLabXYZ(l, a, b float64) [3]float64 {
	fy := (l + 16) / 116
	fx := fy + a/500
	fz := fy - b/200
	return [3]float64{jxrICCD50White[0] * jxrICCLabInverse(fx), jxrICCD50White[1] * jxrICCLabInverse(fy), jxrICCD50White[2] * jxrICCLabInverse(fz)}
}

// jxrICCLabInverse 反演CIE Lab分段非线性
// 入参: value Lab的中间分量
// 返回: float64 相对白点的线性分量
func jxrICCLabInverse(value float64) float64 {
	const delta = 6.0 / 29.0
	if value > delta {
		return value * value * value
	}
	return 3 * delta * delta * (value - 4.0/29.0)
}

// jxrReadICCFloatTransformTarget 读取ICC多处理元素浮点管线，支持1或3输出通道及多种目标空间
// 入参: ctx Context, data 完整mpet标签, channels 设备输入数, outputs 输出通道数, target 输出目标空间类别, maximum 工作额度
// 返回: *jxrICCFloatTransform 已验证模型, error 结构、能力、资源或取消错误
func jxrReadICCFloatTransformTarget(ctx context.Context, data []byte, channels, outputs int, target uint8, maximum uint64) (*jxrICCFloatTransform, error) {
	if len(data) < 16 || string(data[:4]) != "mpet" || binary.BigEndian.Uint32(data[4:]) != 0 ||
		int(binary.BigEndian.Uint16(data[8:])) != channels || int(binary.BigEndian.Uint16(data[10:])) != outputs {
		return nil, fmt.Errorf("%w: ICC floating-point transform header", ErrInvalid)
	}
	p := jxrParser{ctx: ctx, limit: maximum}
	if err := p.reserve(jxrICCFloatWork); err != nil {
		return nil, err
	}
	count := uint64(binary.BigEndian.Uint32(data[12:]))
	positions, err := jxrReadICCPositions(&p, data, 16, count)
	if err != nil {
		return nil, err
	}
	width := channels
	for index, position := range positions {
		if index&1023 == 0 {
			if err := p.check(); err != nil {
				return nil, err
			}
		}
		element := data[position.start:position.end]
		switch string(element[:4]) {
		case "cvst", "matf", "clut", "bACS", "eACS":
		default:
			return nil, fmt.Errorf("%w: ICC floating-point element type", ErrUnsupported)
		}
		if binary.BigEndian.Uint32(element[4:]) != 0 || int(binary.BigEndian.Uint16(element[8:])) != width || binary.BigEndian.Uint16(element[10:]) == 0 {
			return nil, fmt.Errorf("%w: ICC floating-point element channels", ErrInvalid)
		}
		width = int(binary.BigEndian.Uint16(element[10:]))
	}
	if width != outputs {
		return nil, fmt.Errorf("%w: ICC floating-point output channels", ErrInvalid)
	}
	if err := p.reserve(count * 96); err != nil {
		return nil, err
	}
	stages := make([]jxrICCFloatStage, len(positions))
	width = channels
	for index, position := range positions {
		if index&1023 == 0 {
			if err := p.check(); err != nil {
				return nil, err
			}
		}
		if position.shared < index {
			stages[index] = stages[position.shared]
		} else {
			stages[index], err = jxrReadICCFloatStage(&p, data[position.start:position.end])
			if err != nil {
				return nil, err
			}
		}
		width = max(width, stages[index].outputs)
	}
	p.used -= count * 32
	if err := p.reserve(uint64(width) * 16); err != nil {
		return nil, err
	}
	return &jxrICCFloatTransform{stages: stages, maxWidth: width, outputs: outputs, target: target}, nil
}

// jxrReadICCPositions 读取位置表，按物理位置验证重叠后恢复逻辑顺序
// 入参: p 工作预算, data 含位置表及数据的元素, begin 位置表起始字节, count 元素数
// 返回: []jxrICCPosition 已验证范围, error 格式、资源或取消错误
func jxrReadICCPositions(p *jxrParser, data []byte, begin int, count uint64) ([]jxrICCPosition, error) {
	if count == 0 || count > uint64(len(data)-begin)/8 {
		return nil, fmt.Errorf("%w: ICC element position count", ErrInvalid)
	}
	if count > uint64(^uint(0)>>1)/32 {
		return nil, fmt.Errorf("%w: ICC element position storage", ErrLimit)
	}
	if err := p.reserve(count * 32); err != nil {
		return nil, err
	}
	positions := make([]jxrICCPosition, int(count))
	first := uint64(begin) + 8*count
	for index := range positions {
		if index&1023 == 0 {
			if err := p.check(); err != nil {
				return nil, err
			}
		}
		record := data[begin+8*index:]
		start := uint64(binary.BigEndian.Uint32(record))
		size := uint64(binary.BigEndian.Uint32(record[4:]))
		if start < first || start%4 != 0 || start > uint64(len(data)) || size < 12 || size > uint64(len(data))-start {
			return nil, fmt.Errorf("%w: ICC element position", ErrInvalid)
		}
		end := int(start + size)
		if !jxrICCZero(data[end : end+min(int(-size&3), len(data)-end)]) {
			return nil, fmt.Errorf("%w: ICC element padding", ErrInvalid)
		}
		positions[index] = jxrICCPosition{start: int(start), end: end, index: index, shared: index}
	}
	slices.SortFunc(positions, func(a, b jxrICCPosition) int {
		if a.start == b.start {
			return cmp.Compare(a.index, b.index)
		}
		return cmp.Compare(a.start, b.start)
	})
	for index := 1; index < len(positions); index++ {
		if index&1023 == 0 {
			if err := p.check(); err != nil {
				return nil, err
			}
		}
		previous, current := positions[index-1], &positions[index]
		if current.start == previous.start && current.end == previous.end {
			current.shared = previous.shared
		} else if current.start < previous.end {
			return nil, fmt.Errorf("%w: overlapping ICC elements", ErrInvalid)
		}
	}
	slices.SortFunc(positions, func(a, b jxrICCPosition) int { return cmp.Compare(a.index, b.index) })
	return positions, p.check()
}

// jxrReadICCFloatStage 校验一个已知浮点元素的字节范围及系数
// 入参: p 工作预算, data 单个已定位元素
// 返回: jxrICCFloatStage 已验证元素, error 格式、能力、资源或取消错误
func jxrReadICCFloatStage(p *jxrParser, data []byte) (jxrICCFloatStage, error) {
	inputs := int(binary.BigEndian.Uint16(data[8:]))
	stage := jxrICCFloatStage{kind: string(data[:4]), outputs: int(binary.BigEndian.Uint16(data[10:]))}
	switch stage.kind {
	case "cvst":
		if inputs != stage.outputs {
			return stage, fmt.Errorf("%w: ICC curve-set channels", ErrInvalid)
		}
		curves, err := jxrReadICCSegmentedCurves(p, data, inputs)
		stage.curves = curves
		return stage, err
	case "matf":
		if uint64(len(data)-12) != 4*uint64(stage.outputs)*uint64(inputs+1) {
			return stage, fmt.Errorf("%w: ICC floating-point matrix extent", ErrInvalid)
		}
		stage.matrix = data[12:]
		return stage, jxrCheckICCFloat32(p, stage.matrix)
	case "clut":
		if inputs > jxrICCMaxGridAxes || len(data) < 28 || !jxrICCZero(data[12+inputs:28]) {
			return stage, fmt.Errorf("%w: ICC floating-point grid header", ErrInvalid)
		}
		grid, err := jxrReadICCGrid(data[28:], data[12:12+inputs], stage.outputs, 4)
		if err != nil {
			return stage, err
		}
		if len(grid.data) != len(data)-28 {
			return stage, fmt.Errorf("%w: ICC floating-point grid extent", ErrInvalid)
		}
		if err := jxrCheckICCFloat32(p, grid.data); err != nil {
			return stage, err
		}
		if err := p.reserve(256); err != nil {
			return stage, err
		}
		stage.grid = &grid
	case "bACS", "eACS":
		if inputs != stage.outputs || len(data) != 16 {
			return stage, fmt.Errorf("%w: ICC placeholder element", ErrInvalid)
		}
	}
	return stage, nil
}

// jxrCheckICCFloat32 校验ICC大端单精度浮点字节并拒绝无穷大和NaN
// 入参: p 取消状态, data 对齐的IEEE二进制32位数值
// 返回: error 数值编码或取消错误
func jxrCheckICCFloat32(p *jxrParser, data []byte) error {
	for at := 0; at < len(data); at += 4 {
		if at&16383 == 0 {
			if err := p.check(); err != nil {
				return err
			}
		}
		bits := binary.BigEndian.Uint32(data[at:]) & 0x7fffffff
		if bits >= 0x7f800000 {
			return fmt.Errorf("%w: ICC float32Number", ErrInvalid)
		}
	}
	return nil
}

// jxrICCFloat32 解释一个已验证的大端ICC浮点数
// 入参: data 始于浮点数的可用字节
// 返回: float64 浮点数值
func jxrICCFloat32(data []byte) float64 {
	return float64(math.Float32frombits(binary.BigEndian.Uint32(data)))
}

// jxrReadICCSegmentedCurves 按曲线集的位置表读取各通道，复用共享曲线
// 入参: p 工作预算, data 完整cvst元素, count 曲线数
// 返回: []jxrICCSegmentedCurve 已验证曲线, error 格式、能力、资源或取消错误
func jxrReadICCSegmentedCurves(p *jxrParser, data []byte, count int) ([]jxrICCSegmentedCurve, error) {
	positions, err := jxrReadICCPositions(p, data, 12, uint64(count))
	if err != nil {
		return nil, err
	}
	defer func() { p.used -= uint64(count) * 32 }()
	if err := p.reserve(uint64(count) * 32); err != nil {
		return nil, err
	}
	curves := make([]jxrICCSegmentedCurve, count)
	for index, position := range positions {
		if index&1023 == 0 {
			if err := p.check(); err != nil {
				return nil, err
			}
		}
		if position.shared < index {
			curves[index] = curves[position.shared]
			continue
		}
		curves[index], err = jxrReadICCSegmentedCurve(p, data[position.start:position.end])
		if err != nil {
			return nil, err
		}
	}
	return curves, nil
}

// jxrReadICCSegmentedCurve 读取ICC浮点分段曲线的分段定义及隐含采样端点
// 入参: p 工作预算, data 完整curf数据
// 返回: jxrICCSegmentedCurve 已验证曲线, error 格式、能力、资源或取消错误
func jxrReadICCSegmentedCurve(p *jxrParser, data []byte) (jxrICCSegmentedCurve, error) {
	var curve jxrICCSegmentedCurve
	if len(data) < 12 || string(data[:4]) != "curf" || binary.BigEndian.Uint32(data[4:]) != 0 || binary.BigEndian.Uint16(data[10:]) != 0 {
		return curve, fmt.Errorf("%w: ICC segmented curve header", ErrInvalid)
	}
	count := int(binary.BigEndian.Uint16(data[8:]))
	if count == 0 || count > (len(data)-8)/16 {
		return curve, fmt.Errorf("%w: ICC curve segment count", ErrInvalid)
	}
	header := 8 + 4*count
	if err := jxrCheckICCFloat32(p, data[12:header]); err != nil {
		return curve, err
	}
	if err := p.reserve(uint64(count) * 64); err != nil {
		return curve, err
	}
	segments := make([]jxrICCFloatSegment, count)
	lower, at := math.Inf(-1), header
	for index := range segments {
		upper := math.Inf(1)
		if index+1 < count {
			upper = jxrICCFloat32(data[12+4*index:])
		}
		if upper < lower {
			return curve, fmt.Errorf("%w: ICC curve breakpoint order", ErrInvalid)
		}
		segment, size, err := jxrReadICCFloatSegment(p, data[at:], lower, upper)
		if err != nil {
			return curve, err
		}
		if segment.function == jxrICCSampledSegment {
			if index == 0 || index+1 == count {
				return curve, fmt.Errorf("%w: ICC curve requires formula at unbounded endpoint", ErrInvalid)
			}
			segment.left = segments[index-1].value(lower)
			if !(math.Abs(segment.left) <= math.MaxFloat32) {
				return curve, fmt.Errorf("%w: ICC sampled curve boundary value", ErrInvalid)
			}
		}
		segments[index] = segment
		lower, at = upper, at+size
	}
	if at != len(data) {
		return curve, fmt.Errorf("%w: ICC segmented curve extent", ErrInvalid)
	}
	curve.segments = segments
	return curve, nil
}

// jxrReadICCFloatSegment 读取一个公式或采样分段及其实际字节数
// 入参: p 取消状态, data 当前分段起始的字节, lower,upper 分段边界
// 返回: jxrICCFloatSegment 分段, int 字节数, error 格式、能力或取消错误
func jxrReadICCFloatSegment(p *jxrParser, data []byte, lower, upper float64) (jxrICCFloatSegment, int, error) {
	segment := jxrICCFloatSegment{lower: lower, upper: upper}
	if len(data) < 12 || binary.BigEndian.Uint32(data[4:]) != 0 {
		return segment, 0, fmt.Errorf("%w: ICC curve segment header", ErrInvalid)
	}
	var count uint64
	switch string(data[:4]) {
	case "parf":
		segment.function = binary.BigEndian.Uint16(data[8:])
		if binary.BigEndian.Uint16(data[10:]) != 0 {
			return segment, 0, fmt.Errorf("%w: ICC formula segment reserved field", ErrInvalid)
		}
		switch segment.function {
		case 0:
			count = 4
		case 1, 2:
			count = 5
		default:
			return segment, 0, fmt.Errorf("%w: ICC formula segment function", ErrUnsupported)
		}
	case "samf":
		segment.function = jxrICCSampledSegment
		count = uint64(binary.BigEndian.Uint32(data[8:]))
	default:
		return segment, 0, fmt.Errorf("%w: ICC curve segment type", ErrUnsupported)
	}
	if count == 0 || count > uint64(len(data)-12)/4 {
		return segment, 0, fmt.Errorf("%w: ICC curve segment extent", ErrInvalid)
	}
	size := 12 + 4*int(count)
	segment.data = data[12:size]
	return segment, size, jxrCheckICCFloat32(p, segment.data)
}

// jxrICCFloatPow 安全计算ICC浮点曲线幂函数，避免零负幂与负底数非整数幂产生NaN或无穷大
// 入参: base 底数, exp 指数, symmetric 负底数遇正非整数指数时是否按奇函数对称延拓
// 返回: float64 有限或待钳位的幂函数结果
func jxrICCFloatPow(base, exp float64, symmetric bool) float64 {
	switch {
	case exp == 0:
		return 1
	case base == 0:
		if exp < 0 {
			return math.MaxFloat32
		}
		return 0
	case base > 0 || math.Trunc(exp) == exp:
		return math.Pow(base, exp)
	case symmetric && exp > 0:
		return -math.Pow(-base, exp)
	default:
		return 0
	}
}

// jxrICCFloatClamp 将浮点中间结果安全钳位到ICC单精度有限范围，消除NaN与无穷大
// 入参: value 待保护的浮点值
// 返回: float64 有限单精度范围内的数值
func jxrICCFloatClamp(value float64) float64 {
	if math.IsNaN(value) {
		return 0
	}
	if value > math.MaxFloat32 {
		return math.MaxFloat32
	}
	if value < -math.MaxFloat32 {
		return -math.MaxFloat32
	}
	return value
}

// jxrReadICCStages 读取mAB的四种合法元素组合，支持1或3输出通道
// 入参: data 完整mAB标签, channels 源设备分量数, outputs 输出通道数, target 输出目标空间类别
// 返回: *jxrICCLUT 已校验模型, error 标签格式或曲线能力错误
func jxrReadICCStages(data []byte, channels, outputs int, target uint8) (*jxrICCLUT, error) {
	if len(data) < 32 || binary.BigEndian.Uint16(data[10:]) != 0 {
		return nil, fmt.Errorf("%w: ICC multi-stage lookup header", ErrInvalid)
	}
	var offsets [5]int
	for index := range offsets {
		offset := binary.BigEndian.Uint32(data[12+4*index:])
		if offset != 0 && (offset < 32 || offset%4 != 0 || uint64(offset) >= uint64(len(data))) {
			return nil, fmt.Errorf("%w: ICC lookup element offset", ErrInvalid)
		}
		offsets[index] = int(offset)
	}
	b, matrix, m, clut, a := offsets[0], offsets[1], offsets[2], offsets[3], offsets[4]
	if b == 0 || (m == 0) != (matrix == 0) || (clut == 0) != (a == 0) || clut == 0 && channels != outputs || matrix != 0 && outputs != 3 {
		return nil, fmt.Errorf("%w: ICC lookup element combination", ErrInvalid)
	}
	stages := &jxrICCStages{affine: matrix != 0}
	layout := jxrICCStageLayout{data: data}
	if err := layout.readCurves(b, stages.b[:outputs]); err != nil {
		return nil, err
	}
	if matrix != 0 {
		if _, err := layout.add(matrix, 48, false); err != nil {
			return nil, err
		}
		for index := range stages.matrix {
			stages.matrix[index] = jxrICCFixed(data[matrix+4*index:])
		}
		if err := layout.readCurves(m, stages.m[:]); err != nil {
			return nil, err
		}
	}
	lut := &jxrICCLUT{stages: stages, outputs: outputs, target: target}
	if clut != 0 {
		table := data[clut:]
		if len(table) < 20 || table[16] < 1 || table[16] > 2 || !jxrICCZero(table[channels:16]) || !jxrICCZero(table[17:20]) {
			return nil, fmt.Errorf("%w: ICC multi-stage grid header", ErrInvalid)
		}
		grid, err := jxrReadICCGrid(table[20:], table[:channels], outputs, int(table[16]))
		if err != nil {
			return nil, err
		}
		if _, err := layout.add(clut, 20+len(grid.data), false); err != nil {
			return nil, err
		}
		if err := layout.readCurves(a, stages.a[:channels]); err != nil {
			return nil, err
		}
		lut.grid = grid
	}
	return lut, nil
}

// jxrICCZero 判断保留字段或对齐填充是否全部为零
// 入参: data 已限定字节
// 返回: bool 是否为零
func jxrICCZero(data []byte) bool {
	for _, value := range data {
		if value != 0 {
			return false
		}
	}
	return true
}

// convertRowNRGBA8 使用零误差预乘列矩阵或解耦表将整行八位无符号RGB批量转换为八位非预乘NRGBA字节
// 入参: r0, g0, b0 源三通道行切片, a0 可选八位透明度行切片, step 像素步长, width 行宽, dst 目标八位RGBA字节切片
// 返回: bool 是否已由八位矩阵曲线快路径完成转换
func (transform *jxrICCTransform) convertRowNRGBA8(r0, g0, b0, a0 []uint16, step, width int, dst []byte) bool {
	f := transform.fast8
	if f == nil {
		return false
	}
	if width <= 0 {
		return true
	}
	dst = dst[:width*4]
	_ = dst[width*4-1]
	last := (width - 1) * step
	_ = r0[last]
	_ = g0[last]
	_ = b0[last]
	if a0 != nil {
		_ = a0[last]
	}
	if f.identity8 {
		if step == 1 {
			if a0 == nil {
				for x := range width {
					di := x * 4
					dst[di], dst[di+1], dst[di+2], dst[di+3] = byte(r0[x]), byte(g0[x]), byte(b0[x]), 0xff
				}
				return true
			}
			for x := range width {
				di := x * 4
				dst[di], dst[di+1], dst[di+2], dst[di+3] = byte(r0[x]), byte(g0[x]), byte(b0[x]), byte(a0[x])
			}
			return true
		}
		if a0 == nil {
			for x, si := 0, 0; x < width; x, si = x+1, si+step {
				di := x * 4
				dst[di], dst[di+1], dst[di+2], dst[di+3] = byte(r0[si]), byte(g0[si]), byte(b0[si]), 0xff
			}
			return true
		}
		for x, si := 0, 0; x < width; x, si = x+1, si+step {
			di := x * 4
			dst[di], dst[di+1], dst[di+2], dst[di+3] = byte(r0[si]), byte(g0[si]), byte(b0[si]), byte(a0[si])
		}
		return true
	}
	if f.decoupled8 {
		l0, l1, l2 := &f.lut8[0], &f.lut8[1], &f.lut8[2]
		if step == 1 {
			if a0 == nil {
				for x := range width {
					di := x * 4
					dst[di], dst[di+1], dst[di+2], dst[di+3] = l0[byte(r0[x])], l1[byte(g0[x])], l2[byte(b0[x])], 0xff
				}
				return true
			}
			for x := range width {
				di := x * 4
				dst[di], dst[di+1], dst[di+2], dst[di+3] = l0[byte(r0[x])], l1[byte(g0[x])], l2[byte(b0[x])], byte(a0[x])
			}
			return true
		}
		if a0 == nil {
			for x, si := 0, 0; x < width; x, si = x+1, si+step {
				di := x * 4
				dst[di], dst[di+1], dst[di+2], dst[di+3] = l0[byte(r0[si])], l1[byte(g0[si])], l2[byte(b0[si])], 0xff
			}
			return true
		}
		for x, si := 0, 0; x < width; x, si = x+1, si+step {
			di := x * 4
			dst[di], dst[di+1], dst[di+2], dst[di+3] = l0[byte(r0[si])], l1[byte(g0[si])], l2[byte(b0[si])], byte(a0[si])
		}
		return true
	}
	jxrICCFast8NRGBA8Row(f, r0, g0, b0, a0, step, width, dst)
	return true
}

// convertRowNRGBA64 使用零误差预乘列矩阵或解耦表将整行八位无符号RGB批量转换为大端十六位非预乘NRGBA64字节
// 入参: r0, g0, b0 源三通道行切片, a0 可选八位透明度行切片, step 像素步长, width 行宽, dst 目标十六位大端RGBA字节切片
// 返回: bool 是否已由八位矩阵曲线快路径完成转换
func (transform *jxrICCTransform) convertRowNRGBA64(r0, g0, b0, a0 []uint16, step, width int, dst []byte) bool {
	f := transform.fast8
	if f == nil {
		return false
	}
	if width <= 0 {
		return true
	}
	dst = dst[:width*8]
	_ = dst[width*8-1]
	last := (width - 1) * step
	_ = r0[last]
	_ = g0[last]
	_ = b0[last]
	if a0 != nil {
		_ = a0[last]
	}
	if f.identity16 {
		if step == 1 {
			if a0 == nil {
				for x := range width {
					rv, gv, bv := uint64(byte(r0[x]))*0x0101, uint64(byte(g0[x]))*0x0101, uint64(byte(b0[x]))*0x0101
					binary.BigEndian.PutUint64(dst[x*8:], rv<<48|gv<<32|bv<<16|0xffff)
				}
				return true
			}
			for x := range width {
				rv, gv, bv, av := uint64(byte(r0[x]))*0x0101, uint64(byte(g0[x]))*0x0101, uint64(byte(b0[x]))*0x0101, uint64(byte(a0[x]))*0x0101
				binary.BigEndian.PutUint64(dst[x*8:], rv<<48|gv<<32|bv<<16|av)
			}
			return true
		}
		if a0 == nil {
			for x, si := 0, 0; x < width; x, si = x+1, si+step {
				rv, gv, bv := uint64(byte(r0[si]))*0x0101, uint64(byte(g0[si]))*0x0101, uint64(byte(b0[si]))*0x0101
				binary.BigEndian.PutUint64(dst[x*8:], rv<<48|gv<<32|bv<<16|0xffff)
			}
			return true
		}
		for x, si := 0, 0; x < width; x, si = x+1, si+step {
			rv, gv, bv, av := uint64(byte(r0[si]))*0x0101, uint64(byte(g0[si]))*0x0101, uint64(byte(b0[si]))*0x0101, uint64(byte(a0[si]))*0x0101
			binary.BigEndian.PutUint64(dst[x*8:], rv<<48|gv<<32|bv<<16|av)
		}
		return true
	}
	if f.decoupled16 {
		l0, l1, l2 := &f.lut16[0], &f.lut16[1], &f.lut16[2]
		if step == 1 {
			if a0 == nil {
				for x := range width {
					rv, gv, bv := uint64(l0[byte(r0[x])]), uint64(l1[byte(g0[x])]), uint64(l2[byte(b0[x])])
					binary.BigEndian.PutUint64(dst[x*8:], rv<<48|gv<<32|bv<<16|0xffff)
				}
				return true
			}
			for x := range width {
				rv, gv, bv, av := uint64(l0[byte(r0[x])]), uint64(l1[byte(g0[x])]), uint64(l2[byte(b0[x])]), uint64(byte(a0[x]))*0x0101
				binary.BigEndian.PutUint64(dst[x*8:], rv<<48|gv<<32|bv<<16|av)
			}
			return true
		}
		if a0 == nil {
			for x, si := 0, 0; x < width; x, si = x+1, si+step {
				rv, gv, bv := uint64(l0[byte(r0[si])]), uint64(l1[byte(g0[si])]), uint64(l2[byte(b0[si])])
				binary.BigEndian.PutUint64(dst[x*8:], rv<<48|gv<<32|bv<<16|0xffff)
			}
			return true
		}
		for x, si := 0, 0; x < width; x, si = x+1, si+step {
			rv, gv, bv, av := uint64(l0[byte(r0[si])]), uint64(l1[byte(g0[si])]), uint64(l2[byte(b0[si])]), uint64(byte(a0[si]))*0x0101
			binary.BigEndian.PutUint64(dst[x*8:], rv<<48|gv<<32|bv<<16|av)
		}
		return true
	}
	jxrICCFast8NRGBA64Row(f, r0, g0, b0, a0, step, width, dst)
	return true
}

// convertRowLinear 使用预乘列矩阵将整行八位无符号RGB批量转换为未裁剪D65线性scRGB浮点切片
// 入参: r0, g0, b0 源三通道行切片, a0 可选八位透明度行切片, step 像素步长, width 行宽, dst 目标线性浮点切片
// 返回: bool 是否已由八位矩阵曲线快路径完成转换
func (transform *jxrICCTransform) convertRowLinear(r0, g0, b0, a0 []uint16, step, width int, dst []float64) bool {
	f := transform.fast8
	if f == nil {
		return false
	}
	if width <= 0 {
		return true
	}
	dst = dst[:width*4]
	_ = dst[width*4-1]
	last := (width - 1) * step
	_ = r0[last]
	_ = g0[last]
	_ = b0[last]
	if a0 != nil {
		_ = a0[last]
	}
	jxrICCFast8LinearRow(f, r0, g0, b0, a0, step, width, dst)
	return true
}

// isIdentity 判断ICC曲线在单位区间内是否为无变化的恒等映射
// 返回: bool 为单位区间恒等曲线时为真
func (curve *jxrICCCurve) isIdentity() bool {
	return len(curve.table) == 0 && curve.function == 0 && curve.params[0] == 1
}

// canFastCLUTRow 判断ICC转换是否支持三维或四维整数CLUT的SIMD整行批处理
// 返回: bool 满足三维或四维三输出整数CLUT整行批处理条件时为真
func (transform *jxrICCTransform) canFastCLUTRow() bool {
	if transform == nil || transform.lut == nil || transform.floating != nil || transform.yccPre != nil {
		return false
	}
	if transform.channels != 3 && transform.channels != 4 {
		return false
	}
	lut := transform.lut
	return lut.outputs == 3 && len(lut.grid.data) != 0 && (lut.grid.precision == 1 || lut.grid.precision == 2)
}

// canFastMatrix16Row 判断ICC转换是否支持十六位无符号三通道矩阵曲线的SIMD整行批处理
// 返回: bool 满足十六位三通道矩阵曲线整行批处理条件时为真
func (transform *jxrICCTransform) canFastMatrix16Row() bool {
	return transform != nil && transform.fast8 == nil && transform.lut == nil && transform.floating == nil &&
		transform.yccPre == nil && transform.channels == 3 && !transform.extended && !transform.directOutput
}

// buildCLUTInput8LUT 为八位无符号且无输入矩阵的CLUT转换在栈上构建零误差每通道256项输入映射表
// 入参: table 目标栈上通道查找表数组指针
// 返回: bool 已成功构建输入查找表时为真
func (transform *jxrICCTransform) buildCLUTInput8LUT(table *[4][256]float64) bool {
	lut := transform.lut
	if lut.stages != nil {
		for ch := range transform.channels {
			curve := &lut.stages.a[ch]
			if curve.isIdentity() {
				table[ch] = jxrByteToFloat64
				continue
			}
			for v := range 256 {
				table[ch][v] = curve.value(jxrByteToFloat64[v])
			}
		}
		return true
	}
	if lut.hasMatrix {
		return false
	}
	precision := lut.grid.precision
	for ch := range transform.channels {
		for v := range 256 {
			table[ch][v] = jxrICCTableValue(lut.input, ch, lut.inputEntries, precision, jxrByteToFloat64[v])
		}
	}
	return true
}

// finishCLUTChunk 执行三维或四维CLUT网格之后的阶段、目标空间PCS解码与可选D50到sRGB三阶矩阵乘
// 入参: out0, out1, out2 网格输出并原地覆盖的最终三通道缓冲, n 元素数量
func (transform *jxrICCTransform) finishCLUTChunk(out0, out1, out2 []float64, n int) {
	lut := transform.lut
	if lut.stages != nil {
		stages := lut.stages
		if stages.affine {
			jxrEvalICCCurveChunk(&stages.m[0], out0, n, true)
			jxrEvalICCCurveChunk(&stages.m[1], out1, n, true)
			jxrEvalICCCurveChunk(&stages.m[2], out2, n, true)
			mat := [3][3]float64{
				{stages.matrix[0], stages.matrix[1], stages.matrix[2]},
				{stages.matrix[3], stages.matrix[4], stages.matrix[5]},
				{stages.matrix[6], stages.matrix[7], stages.matrix[8]},
			}
			jxrMat3RowF64(out0, out1, out2, &mat, n)
			o0, o1, o2 := stages.matrix[9], stages.matrix[10], stages.matrix[11]
			if o0 != 0 || o1 != 0 || o2 != 0 {
				for i := range n {
					out0[i] += o0
					out1[i] += o1
					out2[i] += o2
				}
			}
		}
		jxrEvalICCCurveChunk(&stages.b[0], out0, n, true)
		jxrEvalICCCurveChunk(&stages.b[1], out1, n, true)
		jxrEvalICCCurveChunk(&stages.b[2], out2, n, true)
	} else {
		precision := lut.grid.precision
		jxrEvalICCTableChunk(lut.output, 0, lut.outputEntries, precision, out0, n, true)
		jxrEvalICCTableChunk(lut.output, 1, lut.outputEntries, precision, out1, n, true)
		jxrEvalICCTableChunk(lut.output, 2, lut.outputEntries, precision, out2, n, true)
	}
	switch lut.target {
	case jxrICCTargetRGB:
		return
	case jxrICCTargetXYZ:
		scale := 65535.0 / 32768.0
		if lut.stages == nil && lut.grid.precision == 1 {
			scale = 255.0 / 128.0
		}
		for i := range n {
			out0[i] *= scale
			out1[i] *= scale
			out2[i] *= scale
		}
	default:
		if lut.legacyLab {
			const labScale = 65535.0 / 65280.0
			for i := range n {
				out0[i] *= labScale
				out1[i] *= labScale
				out2[i] *= labScale
			}
		}
		for i := range n {
			xyz := jxrICCLabXYZ(100*out0[i], float64(255*out1[i])-128, float64(255*out2[i])-128)
			out0[i], out1[i], out2[i] = xyz[0], xyz[1], xyz[2]
		}
	}
	if !transform.directOutput {
		jxrMat3RowF64(out0, out1, out2, &transform.matrix, n)
	}
}

// evalRowCLUTChunk 对长度不超过分块上限的一段源样本执行完整的CLUT前处理、SIMD网格插值与后段变换
// 入参: c0, c1, c2, c3 源三通道或四通道行切片起点, step 像素步长, n 本段像素数, is8 是否八位无符号源, inLUT 可选八位预建输入表指针, useInLUT 是否启用预建输入表, out0, out1, out2 输出三通道缓冲
func (transform *jxrICCTransform) evalRowCLUTChunk(c0, c1, c2, c3 []uint16, step, n int, is8 bool, inLUT *[4][256]float64, useInLUT bool, out0, out1, out2 []float64) {
	var in0, in1, in2, in3 [jxrICCRowChunk]float64
	is4D := transform.channels == 4
	if useInLUT {
		l0, l1, l2 := &inLUT[0], &inLUT[1], &inLUT[2]
		if !is4D {
			if step == 1 {
				for i := range n {
					in0[i] = l0[byte(c0[i])]
					in1[i] = l1[byte(c1[i])]
					in2[i] = l2[byte(c2[i])]
				}
			} else {
				for i, si := 0, 0; i < n; i, si = i+1, si+step {
					in0[i] = l0[byte(c0[si])]
					in1[i] = l1[byte(c1[si])]
					in2[i] = l2[byte(c2[si])]
				}
			}
		} else {
			l3 := &inLUT[3]
			if step == 1 {
				for i := range n {
					in0[i] = l0[byte(c0[i])]
					in1[i] = l1[byte(c1[i])]
					in2[i] = l2[byte(c2[i])]
					in3[i] = l3[byte(c3[i])]
				}
			} else {
				for i, si := 0, 0; i < n; i, si = i+1, si+step {
					in0[i] = l0[byte(c0[si])]
					in1[i] = l1[byte(c1[si])]
					in2[i] = l2[byte(c2[si])]
					in3[i] = l3[byte(c3[si])]
				}
			}
		}
	} else {
		if is8 {
			if !is4D {
				if step == 1 {
					for i := range n {
						in0[i] = jxrByteToFloat64[byte(c0[i])]
						in1[i] = jxrByteToFloat64[byte(c1[i])]
						in2[i] = jxrByteToFloat64[byte(c2[i])]
					}
				} else {
					for i, si := 0, 0; i < n; i, si = i+1, si+step {
						in0[i] = jxrByteToFloat64[byte(c0[si])]
						in1[i] = jxrByteToFloat64[byte(c1[si])]
						in2[i] = jxrByteToFloat64[byte(c2[si])]
					}
				}
			} else {
				if step == 1 {
					for i := range n {
						in0[i] = jxrByteToFloat64[byte(c0[i])]
						in1[i] = jxrByteToFloat64[byte(c1[i])]
						in2[i] = jxrByteToFloat64[byte(c2[i])]
						in3[i] = jxrByteToFloat64[byte(c3[i])]
					}
				} else {
					for i, si := 0, 0; i < n; i, si = i+1, si+step {
						in0[i] = jxrByteToFloat64[byte(c0[si])]
						in1[i] = jxrByteToFloat64[byte(c1[si])]
						in2[i] = jxrByteToFloat64[byte(c2[si])]
						in3[i] = jxrByteToFloat64[byte(c3[si])]
					}
				}
			}
		} else {
			if !is4D {
				if step == 1 {
					for i := range n {
						in0[i] = float64(c0[i]) / 65535.0
						in1[i] = float64(c1[i]) / 65535.0
						in2[i] = float64(c2[i]) / 65535.0
					}
				} else {
					for i, si := 0, 0; i < n; i, si = i+1, si+step {
						in0[i] = float64(c0[si]) / 65535.0
						in1[i] = float64(c1[si]) / 65535.0
						in2[i] = float64(c2[si]) / 65535.0
					}
				}
			} else {
				if step == 1 {
					for i := range n {
						in0[i] = float64(c0[i]) / 65535.0
						in1[i] = float64(c1[i]) / 65535.0
						in2[i] = float64(c2[i]) / 65535.0
						in3[i] = float64(c3[i]) / 65535.0
					}
				} else {
					for i, si := 0, 0; i < n; i, si = i+1, si+step {
						in0[i] = float64(c0[si]) / 65535.0
						in1[i] = float64(c1[si]) / 65535.0
						in2[i] = float64(c2[si]) / 65535.0
						in3[i] = float64(c3[si]) / 65535.0
					}
				}
			}
		}
		lut := transform.lut
		if lut.stages != nil {
			jxrEvalICCCurveChunk(&lut.stages.a[0], in0[:n], n, false)
			jxrEvalICCCurveChunk(&lut.stages.a[1], in1[:n], n, false)
			jxrEvalICCCurveChunk(&lut.stages.a[2], in2[:n], n, false)
			if is4D {
				jxrEvalICCCurveChunk(&lut.stages.a[3], in3[:n], n, false)
			}
		} else {
			needClamp := false
			if lut.hasMatrix {
				im := &lut.inputMatrix
				mat := [3][3]float64{{im[0], im[1], im[2]}, {im[3], im[4], im[5]}, {im[6], im[7], im[8]}}
				jxrMat3RowF64(in0[:n], in1[:n], in2[:n], &mat, n)
				needClamp = true
			}
			precision := lut.grid.precision
			jxrEvalICCTableChunk(lut.input, 0, lut.inputEntries, precision, in0[:n], n, needClamp)
			jxrEvalICCTableChunk(lut.input, 1, lut.inputEntries, precision, in1[:n], n, needClamp)
			jxrEvalICCTableChunk(lut.input, 2, lut.inputEntries, precision, in2[:n], n, needClamp)
			if is4D {
				jxrEvalICCTableChunk(lut.input, 3, lut.inputEntries, precision, in3[:n], n, needClamp)
			}
		}
	}
	if !is4D {
		jxrEvalCLUT3DRow(&transform.lut.grid, in0[:n], in1[:n], in2[:n], out0[:n], out1[:n], out2[:n], n)
	} else {
		jxrEvalCLUT4DRow(&transform.lut.grid, in0[:n], in1[:n], in2[:n], in3[:n], out0[:n], out1[:n], out2[:n], n)
	}
	transform.finishCLUTChunk(out0[:n], out1[:n], out2[:n], n)
}

// convertRowCLUTNRGBA8 使用三维或四维CLUT SIMD核将满采样八位或十六位源单行批量转换为八位非预乘NRGBA字节
// 入参: c0, c1, c2, c3 源三通道或四通道行切片, a0 可选透明度行切片, step 像素步长, width 行宽, is8 是否八位无符号源, dst 目标八位RGBA字节切片
// 返回: bool 是否已由CLUT行批处理路径完成转换
func (transform *jxrICCTransform) convertRowCLUTNRGBA8(c0, c1, c2, c3, a0 []uint16, step, width int, is8 bool, dst []byte) bool {
	if !transform.canFastCLUTRow() {
		return false
	}
	if width <= 0 {
		return true
	}
	dst = dst[:width*4]
	_ = dst[width*4-1]
	last := (width - 1) * step
	_ = c0[last]
	_ = c1[last]
	_ = c2[last]
	if transform.channels == 4 {
		_ = c3[last]
	}
	if a0 != nil {
		_ = a0[last]
	}
	var inLUT [4][256]float64
	useInLUT := is8 && width >= 128 && transform.buildCLUTInput8LUT(&inLUT)
	var out0, out1, out2 [jxrICCRowChunk]float64
	for x := 0; x < width; x += jxrICCRowChunk {
		n := min(jxrICCRowChunk, width-x)
		off := x * step
		var s3, sa []uint16
		if transform.channels == 4 {
			s3 = c3[off:]
		}
		if a0 != nil {
			sa = a0[off:]
		}
		transform.evalRowCLUTChunk(c0[off:], c1[off:], c2[off:], s3, step, n, is8, &inLUT, useInLUT, out0[:n], out1[:n], out2[:n])
		jxrPackICCChunkNRGBA8(out0[:n], out1[:n], out2[:n], sa, step, n, transform.directOutput, is8, dst[x*4:(x+n)*4])
	}
	return true
}

// convertRowCLUTNRGBA64 使用三维或四维CLUT SIMD核将满采样八位或十六位源单行批量转换为大端十六位非预乘NRGBA64字节
// 入参: c0, c1, c2, c3 源三通道或四通道行切片, a0 可选透明度行切片, step 像素步长, width 行宽, is8 是否八位无符号源, dst 目标大端十六位RGBA字节切片
// 返回: bool 是否已由CLUT行批处理路径完成转换
func (transform *jxrICCTransform) convertRowCLUTNRGBA64(c0, c1, c2, c3, a0 []uint16, step, width int, is8 bool, dst []byte) bool {
	if !transform.canFastCLUTRow() {
		return false
	}
	if width <= 0 {
		return true
	}
	dst = dst[:width*8]
	_ = dst[width*8-1]
	last := (width - 1) * step
	_ = c0[last]
	_ = c1[last]
	_ = c2[last]
	if transform.channels == 4 {
		_ = c3[last]
	}
	if a0 != nil {
		_ = a0[last]
	}
	var inLUT [4][256]float64
	useInLUT := is8 && width >= 128 && transform.buildCLUTInput8LUT(&inLUT)
	var out0, out1, out2 [jxrICCRowChunk]float64
	for x := 0; x < width; x += jxrICCRowChunk {
		n := min(jxrICCRowChunk, width-x)
		off := x * step
		var s3, sa []uint16
		if transform.channels == 4 {
			s3 = c3[off:]
		}
		if a0 != nil {
			sa = a0[off:]
		}
		transform.evalRowCLUTChunk(c0[off:], c1[off:], c2[off:], s3, step, n, is8, &inLUT, useInLUT, out0[:n], out1[:n], out2[:n])
		jxrPackICCChunkNRGBA64(out0[:n], out1[:n], out2[:n], sa, step, n, transform.directOutput, is8, dst[x*8:(x+n)*8])
	}
	return true
}

// convertRowCLUTLinear 使用三维或四维CLUT SIMD核将满采样八位或十六位源单行批量转换为未裁剪D65线性scRGB浮点切片
// 入参: c0, c1, c2, c3 源三通道或四通道行切片, a0 可选透明度行切片, step 像素步长, width 行宽, is8 是否八位无符号源, dst 目标线性浮点切片
// 返回: bool 是否已由CLUT行批处理路径完成转换
func (transform *jxrICCTransform) convertRowCLUTLinear(c0, c1, c2, c3, a0 []uint16, step, width int, is8 bool, dst []float64) bool {
	if !transform.canFastCLUTRow() {
		return false
	}
	if width <= 0 {
		return true
	}
	dst = dst[:width*4]
	_ = dst[width*4-1]
	last := (width - 1) * step
	_ = c0[last]
	_ = c1[last]
	_ = c2[last]
	if transform.channels == 4 {
		_ = c3[last]
	}
	if a0 != nil {
		_ = a0[last]
	}
	var inLUT [4][256]float64
	useInLUT := is8 && width >= 128 && transform.buildCLUTInput8LUT(&inLUT)
	var out0, out1, out2 [jxrICCRowChunk]float64
	for x := 0; x < width; x += jxrICCRowChunk {
		n := min(jxrICCRowChunk, width-x)
		off := x * step
		var s3, sa []uint16
		if transform.channels == 4 {
			s3 = c3[off:]
		}
		if a0 != nil {
			sa = a0[off:]
		}
		transform.evalRowCLUTChunk(c0[off:], c1[off:], c2[off:], s3, step, n, is8, &inLUT, useInLUT, out0[:n], out1[:n], out2[:n])
		jxrPackICCChunkLinear(out0[:n], out1[:n], out2[:n], sa, step, n, transform.directOutput, is8, dst[x*4:(x+n)*4])
	}
	return true
}

// evalRowMatrix16Chunk 对一段十六位无符号RGB源样本执行三通道TRC曲线线性化及SIMD三阶矩阵乘
// 入参: r0, g0, b0 源三通道行切片起点, step 像素步长, n 本段像素数, out0, out1, out2 输出线性scRGB三通道缓冲
func (transform *jxrICCTransform) evalRowMatrix16Chunk(r0, g0, b0 []uint16, step, n int, out0, out1, out2 []float64) {
	c0, c1, c2 := &transform.curves[0], &transform.curves[1], &transform.curves[2]
	if len(c0.lut) == 65536 && len(c1.lut) == 65536 && len(c2.lut) == 65536 {
		l0, l1, l2 := c0.lut, c1.lut, c2.lut
		if step == 1 {
			for i := range n {
				out0[i] = l0[r0[i]]
				out1[i] = l1[g0[i]]
				out2[i] = l2[b0[i]]
			}
		} else {
			for i, si := 0, 0; i < n; i, si = i+1, si+step {
				out0[i] = l0[r0[si]]
				out1[i] = l1[g0[si]]
				out2[i] = l2[b0[si]]
			}
		}
	} else {
		for i, si := 0, 0; i < n; i, si = i+1, si+step {
			out0[i] = c0.value(float64(r0[si]) / 65535.0)
			out1[i] = c1.value(float64(g0[si]) / 65535.0)
			out2[i] = c2.value(float64(b0[si]) / 65535.0)
		}
	}
	jxrMat3RowF64(out0[:n], out1[:n], out2[:n], &transform.matrix, n)
}

// convertRowMatrix16NRGBA8 使用SIMD三阶矩阵核将满采样十六位无符号RGB单行批量转换为八位非预乘NRGBA字节
// 入参: r0, g0, b0 源三通道行切片, a0 可选十六位透明度行切片, step 像素步长, width 行宽, dst 目标八位RGBA字节切片
// 返回: bool 是否已由十六位矩阵曲线快路径完成转换
func (transform *jxrICCTransform) convertRowMatrix16NRGBA8(r0, g0, b0, a0 []uint16, step, width int, dst []byte) bool {
	if !transform.canFastMatrix16Row() {
		return false
	}
	if width <= 0 {
		return true
	}
	dst = dst[:width*4]
	_ = dst[width*4-1]
	last := (width - 1) * step
	_ = r0[last]
	_ = g0[last]
	_ = b0[last]
	if a0 != nil {
		_ = a0[last]
	}
	var out0, out1, out2 [jxrICCRowChunk]float64
	for x := 0; x < width; x += jxrICCRowChunk {
		n := min(jxrICCRowChunk, width-x)
		off := x * step
		var sa []uint16
		if a0 != nil {
			sa = a0[off:]
		}
		transform.evalRowMatrix16Chunk(r0[off:], g0[off:], b0[off:], step, n, out0[:n], out1[:n], out2[:n])
		jxrPackICCChunkNRGBA8(out0[:n], out1[:n], out2[:n], sa, step, n, false, false, dst[x*4:(x+n)*4])
	}
	return true
}

// convertRowMatrix16NRGBA64 使用SIMD三阶矩阵核将满采样十六位无符号RGB单行批量转换为大端十六位非预乘NRGBA64字节
// 入参: r0, g0, b0 源三通道行切片, a0 可选十六位透明度行切片, step 像素步长, width 行宽, dst 目标大端十六位RGBA字节切片
// 返回: bool 是否已由十六位矩阵曲线快路径完成转换
func (transform *jxrICCTransform) convertRowMatrix16NRGBA64(r0, g0, b0, a0 []uint16, step, width int, dst []byte) bool {
	if !transform.canFastMatrix16Row() {
		return false
	}
	if width <= 0 {
		return true
	}
	dst = dst[:width*8]
	_ = dst[width*8-1]
	last := (width - 1) * step
	_ = r0[last]
	_ = g0[last]
	_ = b0[last]
	if a0 != nil {
		_ = a0[last]
	}
	var out0, out1, out2 [jxrICCRowChunk]float64
	for x := 0; x < width; x += jxrICCRowChunk {
		n := min(jxrICCRowChunk, width-x)
		off := x * step
		var sa []uint16
		if a0 != nil {
			sa = a0[off:]
		}
		transform.evalRowMatrix16Chunk(r0[off:], g0[off:], b0[off:], step, n, out0[:n], out1[:n], out2[:n])
		jxrPackICCChunkNRGBA64(out0[:n], out1[:n], out2[:n], sa, step, n, false, false, dst[x*8:(x+n)*8])
	}
	return true
}

// convertRowMatrix16Linear 使用SIMD三阶矩阵核将满采样十六位无符号RGB单行批量转换为未裁剪D65线性scRGB浮点切片
// 入参: r0, g0, b0 源三通道行切片, a0 可选十六位透明度行切片, step 像素步长, width 行宽, dst 目标线性浮点切片
// 返回: bool 是否已由十六位矩阵曲线快路径完成转换
func (transform *jxrICCTransform) convertRowMatrix16Linear(r0, g0, b0, a0 []uint16, step, width int, dst []float64) bool {
	if !transform.canFastMatrix16Row() {
		return false
	}
	if width <= 0 {
		return true
	}
	dst = dst[:width*4]
	_ = dst[width*4-1]
	last := (width - 1) * step
	_ = r0[last]
	_ = g0[last]
	_ = b0[last]
	if a0 != nil {
		_ = a0[last]
	}
	var out0, out1, out2 [jxrICCRowChunk]float64
	for x := 0; x < width; x += jxrICCRowChunk {
		n := min(jxrICCRowChunk, width-x)
		off := x * step
		var sa []uint16
		if a0 != nil {
			sa = a0[off:]
		}
		transform.evalRowMatrix16Chunk(r0[off:], g0[off:], b0[off:], step, n, out0[:n], out1[:n], out2[:n])
		jxrPackICCChunkLinear(out0[:n], out1[:n], out2[:n], sa, step, n, false, false, dst[x*4:(x+n)*4])
	}
	return true
}

// evalOutput 执行可选YCC预处理与ICC核心模型，返回PCS或设备链接目标三通道
// 入参: ctx Context, values 已解除预乘的源通道
// 返回: [3]float64 管线输出三通道, error 数值或取消错误
func (transform *jxrICCTransform) evalOutput(ctx context.Context, values []float64) ([3]float64, error) {
	if transform.yccPre != nil {
		rgb := transform.yccPre.rgb(values)
		values = rgb[:]
	}
	var out [3]float64
	switch {
	case transform.floating != nil:
		return transform.floating.xyz(ctx, values[:transform.channels])
	case transform.lut != nil:
		return transform.lut.xyz(values[:transform.channels]), nil
	case transform.channels == 1:
		gray := transform.curves[0].eval(values[0], transform.extended)
		if transform.grayLab {
			gray = jxrICCLabInverse((100*gray + 16) / 116)
		}
		if transform.useGrayScale {
			return [3]float64{gray * transform.grayScale[0], gray * transform.grayScale[1], gray * transform.grayScale[2]}, nil
		}
		return [3]float64{gray, gray, gray}, nil
	default:
		for index := range out {
			out[index] = transform.curves[index].eval(values[index], transform.extended)
		}
		return out, nil
	}
}

// linearColor 应用ICC转换输出未裁剪的D65线性scRGB三通道
// 入参: ctx Context, values 已解除预乘的源通道
// 返回: float64 线性红、绿、蓝scRGB值, error 数值或取消错误
func (transform *jxrICCTransform) linearColor(ctx context.Context, values []float64) (float64, float64, float64, error) {
	out, err := transform.evalOutput(ctx, values)
	if err != nil {
		return 0, 0, 0, err
	}
	if transform.lut == nil && transform.floating == nil && transform.channels == 1 {
		return out[0], out[1], out[2], nil
	}
	if transform.directOutput {
		return jxrCICPInverseTransfer(out[0], 13, true), jxrCICPInverseTransfer(out[1], 13, true), jxrCICPInverseTransfer(out[2], 13, true), nil
	}
	var rgb [3]float64
	for i, row := range transform.matrix {
		rgb[i] = (float64(row[0]*out[0]) + float64(row[1]*out[1])) + float64(row[2]*out[2])
	}
	return rgb[0], rgb[1], rgb[2], nil
}

// xyzColor 应用ICC转换直接输出D50 PCS XYZ，省略末端XYZ到sRGB矩阵以避免sRGB色域裁切
// 入参: ctx Context, values 已解除预乘的源通道
// 返回: float64 D50 PCS三刺激值X、Y、Z, error 数值或取消错误
func (transform *jxrICCTransform) xyzColor(ctx context.Context, values []float64) (float64, float64, float64, error) {
	if transform.directOutput {
		red, green, blue, err := transform.linearColor(ctx, values)
		if err != nil {
			return 0, 0, 0, err
		}
		xyz := jxrApplyColorMatrix(jxrSRGBToXYZD50, [3]float64{red, green, blue})
		return xyz[0], xyz[1], xyz[2], nil
	}
	if transform.lut == nil && transform.floating == nil {
		if transform.yccPre != nil {
			rgb := transform.yccPre.rgb(values)
			values = rgb[:]
		}
		if transform.channels == 1 {
			gray := transform.curves[0].eval(values[0], transform.extended)
			if transform.grayLab {
				gray = jxrICCLabInverse((100*gray + 16) / 116)
			}
			return gray * transform.grayXYZ[0], gray * transform.grayXYZ[1], gray * transform.grayXYZ[2], nil
		}
		var trc [3]float64
		for index := range trc {
			trc[index] = transform.curves[index].eval(values[index], transform.extended)
		}
		xyz := jxrApplyColorMatrix(transform.xyzMatrix, trc)
		return xyz[0], xyz[1], xyz[2], nil
	}
	pcs, err := transform.evalOutput(ctx, values)
	if err != nil {
		return 0, 0, 0, err
	}
	return pcs[0] * transform.pcsScale[0], pcs[1] * transform.pcsScale[1], pcs[2] * transform.pcsScale[2], nil
}

// color 应用ICC转换及目标sRGB传递函数
// 入参: ctx Context, values 已解除预乘的源通道
// 返回: float64 非预乘红、绿、蓝sRGB值, error 数值或取消错误
func (transform *jxrICCTransform) color(ctx context.Context, values []float64) (float64, float64, float64, error) {
	if transform.directOutput {
		out, err := transform.evalOutput(ctx, values)
		if err != nil {
			return 0, 0, 0, err
		}
		return out[0], out[1], out[2], nil
	}
	red, green, blue, err := transform.linearColor(ctx, values)
	if err != nil {
		return 0, 0, 0, err
	}
	return displayLinear(red), displayLinear(green), displayLinear(blue), nil
}

// color 在输入设备域解除预乘，再应用ICC或已有基本显示策略
// 入参: ctx Context, info 原生描述, samples 可复用颜色工作值, alpha 原透明度
// 返回: float64 非预乘红、绿、蓝sRGB值, error 数值或取消错误
func (mapping *jxrDisplayMapping) color(ctx context.Context, info Info, samples []float64, alpha float64) (float64, float64, float64, error) {
	if mapping.cicp.transfer != 0 {
		red, green, blue := mapping.cicp.color(info, samples, alpha)
		return red, green, blue, nil
	}
	if mapping.icc.channels == 0 {
		red, green, blue := displayJXRColor(info, samples, alpha, mapping.linear)
		return red, green, blue, nil
	}
	if info.Premultiplied {
		if !(alpha > 0) || !geometryFinite(alpha) {
			return 0, 0, 0, nil
		}
		jxrUnpremultiplyDisplay(samples[:info.Channels], alpha)
	}
	return mapping.icc.color(ctx, samples)
}

// colorWords 应用显示色彩映射并复用安全查表将线性输出直接量化为十六位sRGB值，避免逐像素调用幂函数
// 入参: ctx Context, info 原生描述, samples 可复用颜色工作值, alpha 原透明度
// 返回: uint16 非预乘红、绿、蓝十六位sRGB值, error 数值或取消错误
func (mapping *jxrDisplayMapping) colorWords(ctx context.Context, info Info, samples []float64, alpha float64) (uint16, uint16, uint16, error) {
	if mapping.cicp.transfer != 0 {
		red, green, blue := mapping.cicp.color(info, samples, alpha)
		return displayWord(red), displayWord(green), displayWord(blue), nil
	}
	if mapping.icc.channels == 0 {
		if mapping.linear {
			red, green, blue := displayJXRColor(info, samples, alpha, false)
			return displayLinearWord(red), displayLinearWord(green), displayLinearWord(blue), nil
		}
		red, green, blue := displayJXRColor(info, samples, alpha, false)
		return displayWord(red), displayWord(green), displayWord(blue), nil
	}
	if info.Premultiplied {
		if !(alpha > 0) || !geometryFinite(alpha) {
			return 0, 0, 0, nil
		}
		jxrUnpremultiplyDisplay(samples[:info.Channels], alpha)
	}
	if mapping.icc.directOutput {
		red, green, blue, err := mapping.icc.color(ctx, samples)
		if err != nil {
			return 0, 0, 0, err
		}
		return displayWord(red), displayWord(green), displayWord(blue), nil
	}
	red, green, blue, err := mapping.icc.linearColor(ctx, samples)
	if err != nil {
		return 0, 0, 0, err
	}
	return displayLinearWord(red), displayLinearWord(green), displayLinearWord(blue), nil
}

// colorBytes 应用显示色彩映射并复用安全查表将线性输出直接量化为八位sRGB值，避免逐像素调用幂函数
// 入参: ctx Context, info 原生描述, samples 可复用颜色工作值, alpha 原透明度
// 返回: byte 非预乘红、绿、蓝八位sRGB值, error 数值或取消错误
func (mapping *jxrDisplayMapping) colorBytes(ctx context.Context, info Info, samples []float64, alpha float64) (byte, byte, byte, error) {
	if mapping.cicp.transfer != 0 {
		red, green, blue := mapping.cicp.color(info, samples, alpha)
		return displayByte(red), displayByte(green), displayByte(blue), nil
	}
	if mapping.icc.channels == 0 {
		if mapping.linear {
			red, green, blue := displayJXRColor(info, samples, alpha, false)
			return displayLinearByte(red), displayLinearByte(green), displayLinearByte(blue), nil
		}
		red, green, blue := displayJXRColor(info, samples, alpha, false)
		return displayByte(red), displayByte(green), displayByte(blue), nil
	}
	if info.Premultiplied {
		if !(alpha > 0) || !geometryFinite(alpha) {
			return 0, 0, 0, nil
		}
		jxrUnpremultiplyDisplay(samples[:info.Channels], alpha)
	}
	if mapping.icc.directOutput {
		red, green, blue, err := mapping.icc.color(ctx, samples)
		if err != nil {
			return 0, 0, 0, err
		}
		return displayByte(red), displayByte(green), displayByte(blue), nil
	}
	red, green, blue, err := mapping.icc.linearColor(ctx, samples)
	if err != nil {
		return 0, 0, 0, err
	}
	return displayLinearByte(red), displayLinearByte(green), displayLinearByte(blue), nil
}

// buildLUT 在预算允许时为八位、十二位或十六位无符号输入预建一维精确浮点查找表，恒等曲线或预算不足时跳过
// 入参: precision 无符号输入位深, available 当前剩余可用字节预算
// 返回: uint64 实际占用的查找表字节数
func (curve *jxrICCCurve) buildLUT(precision uint8, available uint64) uint64 {
	if precision != 8 && precision != 12 && precision != 16 {
		return 0
	}
	if len(curve.table) == 0 && curve.function == 0 && curve.params[0] == 1 {
		return 0
	}
	size := 1 << precision
	need := uint64(size) * 8
	if available <= jxrICCDisplayWork || need > available-jxrICCDisplayWork {
		return 0
	}
	lut := make([]float64, size)
	scale := float64(size - 1)
	for index := range size {
		lut[index] = curve.value(float64(index) / scale)
	}
	curve.lut = lut
	curve.lutScale = scale
	return need
}

// checkDomain 验证参数化曲线幂函数在实际输入区间中有定义
// 返回: error 参数域错误
func (curve *jxrICCCurve) checkDomain() error {
	g, a, b := curve.params[0], curve.params[1], curve.params[2]
	if curve.function == 0 {
		if g < 0 {
			return fmt.Errorf("%w: ICC negative power at zero", ErrInvalid)
		}
		return nil
	}
	if curve.function < 3 {
		if a == 0 {
			return fmt.Errorf("%w: ICC parametric curve division", ErrInvalid)
		}
		curve.threshold = -b / a
	} else {
		curve.threshold = curve.params[4]
	}
	if curve.threshold > 1 {
		return nil
	}
	start := a*max(0, curve.threshold) + b
	if curve.function < 3 && curve.threshold >= 0 {
		start = 0
	}
	base := min(start, a+b)
	if base < 0 || base == 0 && g < 0 {
		return fmt.Errorf("%w: ICC parametric curve power domain", ErrInvalid)
	}
	return nil
}

// eval 按单位区间或浮点扩展范围计算ICC曲线值，遵循ICC.1 Table 65分段连续定义
// 入参: input 设备分量, extended 是否允许未裁剪的扩展范围输入输出
// 返回: float64 曲线计算结果
func (curve *jxrICCCurve) eval(input float64, extended bool) float64 {
	if !extended {
		return curve.value(input)
	}
	if math.IsNaN(input) {
		return 0
	}
	if len(curve.table) != 0 {
		end := len(curve.table)/2 - 1
		if input >= 0 && input <= 1 {
			return curve.value(input)
		}
		if input < 0 {
			y0 := float64(binary.BigEndian.Uint16(curve.table[0:2])) / 65535
			y1 := float64(binary.BigEndian.Uint16(curve.table[2:4])) / 65535
			return y0 + (y1-y0)*float64(end)*input
		}
		y0 := float64(binary.BigEndian.Uint16(curve.table[2*(end-1):])) / 65535
		y1 := float64(binary.BigEndian.Uint16(curve.table[2*end:])) / 65535
		return y1 + (y1-y0)*float64(end)*(input-1)
	}
	p := &curve.params
	if curve.function == 0 {
		if p[0] == 0 {
			return 1
		}
		if p[0] == 1 {
			return input
		}
		return math.Copysign(math.Pow(math.Abs(input), p[0]), input)
	}
	if input < curve.threshold {
		switch curve.function {
		case 1:
			return 0
		case 2:
			return p[3]
		case 3:
			return p[3] * input
		default:
			return p[3]*input + p[6]
		}
	}
	y := jxrICCPowPositive(p[1]*input+p[2], p[0])
	switch curve.function {
	case 2:
		y += p[3]
	case 4:
		y += p[5]
	}
	return y
}

// value 按已校验的ICC函数、预建无符号查找表或一维查表解释归一化设备值
// 入参: input 已解除预乘的设备分量
// 返回: float64 裁剪到单位区间的曲线结果
func (curve *jxrICCCurve) value(input float64) float64 {
	x := colorClamp(input)
	if len(curve.lut) != 0 {
		idx := int(float64(x*curve.lutScale) + 0.5)
		if idx >= 0 && idx < len(curve.lut) && float64(idx)/curve.lutScale == x {
			return curve.lut[idx]
		}
	}
	if len(curve.table) != 0 {
		end := len(curve.table)/2 - 1
		position := float64(x * float64(end))
		lo := min(int(position), end)
		hi := min(lo+1, end)
		weight := position - float64(lo)
		a := float64(binary.BigEndian.Uint16(curve.table[2*lo:]))
		b := float64(binary.BigEndian.Uint16(curve.table[2*hi:]))
		return (a + float64((b-a)*weight)) / 65535
	}
	p := &curve.params
	if curve.function == 0 {
		if p[0] == 1 {
			return x
		}
		return math.Pow(x, p[0])
	}
	if x < curve.threshold {
		switch curve.function {
		case 1:
			return 0
		case 2:
			return colorClamp(p[3])
		case 3:
			return colorClamp(p[3] * x)
		default:
			return colorClamp(float64(p[3]*x) + p[6])
		}
	}
	y := math.Pow(max(0, float64(p[1]*x)+p[2]), p[0])
	switch curve.function {
	case 2:
		y += p[3]
	case 4:
		y += p[5]
	}
	return colorClamp(y)
}

// value 对多维网格执行分轴线性与单纯形插值并写入输出工作区
// 入参: input 已裁剪的单位设备分量, result 输出工作区
func (grid *jxrICCGrid) value(input, result []float64) {
	var axes [jxrICCMaxGridAxes]jxrICCGridAxis
	var offsets [16]int
	var weights [16]float64
	weights[0] = 1
	outer := min(4, max(0, len(input)-3))
	at, count, corners := 0, 0, 1
	for index, value := range input {
		if math.IsNaN(value) {
			value = 0
		}
		value = colorClamp(value)
		last := int(grid.points[index]) - 1
		position := float64(value * float64(last))
		base := int(position)
		stride := grid.strides[index]
		at += base * stride
		fraction := position - float64(base)
		if fraction == 0 {
			continue
		}
		if index < outer {
			for corner := range corners {
				offsets[corners+corner] = offsets[corner] + stride
				weights[corners+corner] = weights[corner] * fraction
				weights[corner] *= 1 - fraction
			}
			corners *= 2
		} else {
			axes[count] = jxrICCGridAxis{fraction: fraction, stride: stride}
			count++
		}
	}
	switch count {
	case 0, 1:
	case 2:
		if axes[0].fraction < axes[1].fraction {
			axes[0], axes[1] = axes[1], axes[0]
		}
	case 3:
		if axes[0].fraction < axes[1].fraction {
			axes[0], axes[1] = axes[1], axes[0]
		}
		if axes[1].fraction < axes[2].fraction {
			axes[1], axes[2] = axes[2], axes[1]
		}
		if axes[0].fraction < axes[1].fraction {
			axes[0], axes[1] = axes[1], axes[0]
		}
	default:
		for i := 1; i < count; i++ {
			cur := axes[i]
			j := i - 1
			for j >= 0 && axes[j].fraction < cur.fraction {
				axes[j+1] = axes[j]
				j--
			}
			axes[j+1] = cur
		}
	}
	clear(result)
	for corner := range corners {
		vertex := at + offsets[corner]
		weight := 1.0
		for _, axis := range axes[:count] {
			grid.addVertex(result, vertex, float64(weights[corner]*(weight-axis.fraction)))
			vertex += axis.stride
			weight = axis.fraction
		}
		grid.addVertex(result, vertex, float64(weights[corner]*weight))
	}
}

// addVertex 将一个网格顶点的各通道值累加到插值结果
// 入参: result 插值累加值, at 已校验顶点字节位置, weight 顶点权重
func (grid *jxrICCGrid) addVertex(result []float64, at int, weight float64) {
	for index := range result {
		result[index] += float64(weight * jxrICCGridSample(grid.data, at+index*grid.precision, grid.precision))
	}
}

// xyz 解释查表输出的PCS或设备目标编码，PCS转为D50 XYZ，目标RGB/灰度保持归一化设备值
// 入参: values 已解除预乘的源通道
// 返回: [3]float64 未量化的D50 XYZ或目标设备三通道
func (lut *jxrICCLUT) xyz(values []float64) [3]float64 {
	var pcs [3]float64
	if lut.stages != nil {
		pcs = lut.stages.value(&lut.grid, values, lut.outputs)
	} else {
		var inputs [jxrICCMaxChannels]float64
		in := values
		var mapped [3]float64
		if lut.hasMatrix {
			x, y, z := values[0], values[1], values[2]
			m := &lut.inputMatrix
			mapped = [3]float64{
				(float64(m[0]*x) + float64(m[1]*y)) + float64(m[2]*z),
				(float64(m[3]*x) + float64(m[4]*y)) + float64(m[5]*z),
				(float64(m[6]*x) + float64(m[7]*y)) + float64(m[8]*z),
			}
			in = mapped[:]
		}
		precision := lut.grid.precision
		for index, value := range in {
			inputs[index] = jxrICCTableValue(lut.input, index, lut.inputEntries, precision, value)
		}
		lut.grid.value(inputs[:len(in)], pcs[:lut.outputs])
		for index := range lut.outputs {
			pcs[index] = jxrICCTableValue(lut.output, index, lut.outputEntries, precision, pcs[index])
		}
	}
	switch lut.target {
	case jxrICCTargetGray:
		return [3]float64{pcs[0], pcs[0], pcs[0]}
	case jxrICCTargetRGB:
		return pcs
	case jxrICCTargetXYZ:
		scale := 65535.0 / 32768.0
		if lut.stages == nil && lut.grid.precision == 1 {
			scale = 255.0 / 128.0
		}
		for index := range pcs {
			pcs[index] *= scale
		}
		return pcs
	default:
		if lut.legacyLab {
			for index := range pcs {
				pcs[index] *= 65535.0 / 65280.0
			}
		}
		return jxrICCLabXYZ(100*pcs[0], float64(255*pcs[1])-128, float64(255*pcs[2])-128)
	}
}

// xyz 执行浮点元素并解释PCS或设备目标编码，PCS转为D50 XYZ，目标RGB/灰度保持归一化设备值
// 入参: ctx Context, input 解除预乘后的设备通道
// 返回: [3]float64 未量化的D50 XYZ或目标设备三通道, error 数值或取消错误
func (transform *jxrICCFloatTransform) xyz(ctx context.Context, input []float64) ([3]float64, error) {
	var xyz [3]float64
	for _, value := range input {
		if !(math.Abs(value) <= math.MaxFloat32) {
			return xyz, fmt.Errorf("%w: ICC floating-point input", ErrInvalid)
		}
	}
	var bufA, bufB [jxrICCMaxChannels]float64
	output, spare := bufA[:], bufB[:]
	if transform.maxWidth > jxrICCMaxChannels {
		buf := make([]float64, transform.maxWidth*2)
		output, spare = buf[:transform.maxWidth], buf[transform.maxWidth:]
	}
	for _, stage := range transform.stages {
		if err := ctx.Err(); err != nil {
			return xyz, err
		}
		result := output[:stage.outputs]
		switch {
		case stage.curves != nil:
			for index, curve := range stage.curves {
				if index&255 == 0 {
					if err := ctx.Err(); err != nil {
						return xyz, err
					}
				}
				result[index] = curve.value(input[index])
			}
		case stage.matrix != nil:
			matrix, offsets := stage.matrix, stage.matrix[len(input)*stage.outputs*4:]
			for row := range result {
				if row&63 == 0 {
					if err := ctx.Err(); err != nil {
						return xyz, err
					}
				}
				value := jxrICCFloat32(offsets[4*row:])
				for _, component := range input {
					value += jxrICCFloat32(matrix) * component
					matrix = matrix[4:]
				}
				result[row] = value
			}
		case stage.grid != nil:
			var normalized [jxrICCMaxGridAxes]float64
			for index, value := range input {
				normalized[index] = colorClamp(value)
			}
			stage.grid.value(normalized[:len(input)], result)
		default:
			continue
		}
		for _, value := range result {
			if !(math.Abs(value) <= math.MaxFloat32) {
				return xyz, fmt.Errorf("%w: ICC floating-point result", ErrInvalid)
			}
		}
		input, output, spare = result, spare, output
	}
	copy(xyz[:transform.outputs], input[:transform.outputs])
	switch transform.target {
	case jxrICCTargetGray:
		xyz[1], xyz[2] = xyz[0], xyz[0]
	case jxrICCTargetLab:
		xyz = jxrICCLabXYZ(xyz[0], xyz[1], xyz[2])
	}
	return xyz, nil
}

// value 查找包含输入的首个曲线分段，分段上界归前段
// 入参: input 有限输入通道
// 返回: float64 未裁剪曲线结果
func (curve jxrICCSegmentedCurve) value(input float64) float64 {
	index := sort.Search(len(curve.segments), func(index int) bool {
		return input <= curve.segments[index].upper
	})
	return curve.segments[index].value(input)
}

// value 计算公式或在含隐含左端点的均匀样本之间插值，并按ICC.1第10.14节对公式段执行定义域与溢出防护
// 入参: input 分段内的有限输入
// 返回: float64 有限分段结果
func (segment jxrICCFloatSegment) value(input float64) float64 {
	data := segment.data
	if segment.function == jxrICCSampledSegment {
		count := len(data) / 4
		if input >= segment.upper {
			return jxrICCFloat32(data[4*(count-1):])
		}
		position := (input - segment.lower) / (segment.upper - segment.lower) * float64(count)
		low := int(position)
		if low >= count {
			return jxrICCFloat32(data[4*(count-1):])
		}
		left := segment.left
		if low > 0 {
			left = jxrICCFloat32(data[4*(low-1):])
		}
		right := jxrICCFloat32(data[4*low:])
		return left + (right-left)*(position-float64(low))
	}
	a, b, c, d := jxrICCFloat32(data), jxrICCFloat32(data[4:]), jxrICCFloat32(data[8:]), jxrICCFloat32(data[12:])
	switch segment.function {
	case 0:
		return jxrICCFloatClamp(jxrICCFloatClamp(jxrICCFloatPow(b*input+c, a, true)) + d)
	case 1:
		e := jxrICCFloat32(data[16:])
		arg := c*jxrICCFloatClamp(jxrICCFloatPow(input, a, true)) + d
		if !(arg > jxrICCMinFloat32) {
			arg = jxrICCMinFloat32
		} else if math.IsInf(arg, 1) {
			arg = math.MaxFloat32
		}
		return jxrICCFloatClamp(b*math.Log10(arg) + e)
	default:
		e := jxrICCFloat32(data[16:])
		return jxrICCFloatClamp(a*jxrICCFloatClamp(jxrICCFloatPow(b, c*input+d, false)) + e)
	}
}

// add 校验元素边界和零填充，并拒绝除完整曲线共享以外的重叠
// 入参: start 元素偏移, size 实际字节数, curve 元素是否为曲线
// 返回: int 对齐后的下一元素位置, error 标签范围错误
func (layout *jxrICCStageLayout) add(start, size int, curve bool) (int, error) {
	if size > len(layout.data)-start {
		return 0, fmt.Errorf("%w: ICC lookup element extent", ErrInvalid)
	}
	end := start + size
	padding := min(-size&3, len(layout.data)-end)
	if !jxrICCZero(layout.data[end : end+padding]) {
		return 0, fmt.Errorf("%w: ICC lookup element padding", ErrInvalid)
	}
	end += padding
	for _, previous := range layout.extents[:layout.count] {
		if start == previous.start && end == previous.end && curve && previous.curve {
			return end, nil
		}
		if start < previous.end && previous.start < end {
			return 0, fmt.Errorf("%w: overlapping ICC lookup elements", ErrInvalid)
		}
	}
	layout.extents[layout.count] = jxrICCStageExtent{start, end, curve}
	layout.count++
	return end, nil
}

// readCurves 读取一组相邻且对齐的嵌入ICC曲线
// 入参: start 第一条曲线偏移, curves 已限定数量的目标曲线
// 返回: error 标签格式或曲线能力错误
func (layout *jxrICCStageLayout) readCurves(start int, curves []jxrICCCurve) error {
	for index := range curves {
		data := layout.data[start:]
		size, err := jxrICCCurveSize(data)
		if err != nil {
			return err
		}
		start, err = layout.add(start, size, true)
		if err != nil {
			return err
		}
		curves[index], err = jxrReadICCCurve(data[:size])
		if err != nil {
			return err
		}
	}
	return nil
}

// value 按A曲线、网格、M曲线、仿射矩阵、B曲线的顺序计算
// 入参: grid 可选颜色网格, values 已解除预乘的源设备分量, outputs 输出通道数
// 返回: [3]float64 归一化输出通道
func (stages *jxrICCStages) value(grid *jxrICCGrid, values []float64, outputs int) [3]float64 {
	var pcs [3]float64
	if len(grid.data) == 0 {
		copy(pcs[:outputs], values[:outputs])
	} else {
		var inputs [jxrICCMaxChannels]float64
		for index, value := range values {
			inputs[index] = stages.a[index].value(value)
		}
		grid.value(inputs[:len(values)], pcs[:outputs])
	}
	if stages.affine {
		for index := range pcs {
			pcs[index] = stages.m[index].value(pcs[index])
		}
		x, y, z := pcs[0], pcs[1], pcs[2]
		o0, o1, o2 := stages.matrix[9], stages.matrix[10], stages.matrix[11]
		hasOff := o0 != 0 || o1 != 0 || o2 != 0
		for index := range pcs {
			row := stages.matrix[3*index:]
			v := (float64(row[0]*x) + float64(row[1]*y)) + float64(row[2]*z)
			if hasOff {
				v += stages.matrix[9+index]
			}
			pcs[index] = v
		}
	}
	for index := range outputs {
		pcs[index] = stages.b[index].value(pcs[index])
	}
	return pcs
}
