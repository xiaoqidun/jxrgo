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
	"encoding/binary"
	"math"
	"math/bits"
)

// jxrSafeInt32Limit与jxrSafePixelInt32Limit限制纯三十二位逆变换、重叠滤波与像素打包快路径的安全输入上界
const (
	jxrSafeInt32Limit      = uint32(1 << 24)
	jxrSafePixelInt32Limit = uint32(1 << 26)
)

// jxrUseAVX2、jxrUseNEON与ICC浮点常量表保存当前平台SIMD能力及只读双精度阈值表
var (
	jxrUseAVX2        bool
	jxrUseNEON        bool
	jxrICCFast8Consts = [10]float64{
		0.0,
		1.0,
		1.0 / 8192.0,
		math.Nextafter(1.0, 0),
		0.0031308,
		4096.0,
		0.5,
		0.495,
		0.505,
		12.92,
	}
	jxrICCScalers  = [3]float64{255.0, 65535.0, 1.0}
	jxrICCLUT8Bias = [4]int64{1010 << 7, 1010 << 7, 1010 << 7, 1010 << 7}
	jxrRGB3Shuf    = [9][16]byte{
		{0, 1, 6, 7, 12, 13, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80},
		{0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 2, 3, 8, 9, 14, 15, 0x80, 0x80, 0x80, 0x80},
		{0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 4, 5, 10, 11},
		{2, 3, 8, 9, 14, 15, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80},
		{0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 4, 5, 10, 11, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80},
		{0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0, 1, 6, 7, 12, 13},
		{4, 5, 10, 11, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80},
		{0x80, 0x80, 0x80, 0x80, 0, 1, 6, 7, 12, 13, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80},
		{0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 2, 3, 8, 9, 14, 15},
	}
	jxrLane0Mask = [8]uint32{0, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff}
)

// jxrUpsampleRowArgs 保存子采样宏块行融合上采样与颜色打包的Go切片参数
type jxrUpsampleRowArgs struct {
	data      []int32
	aData     []int32
	dst       []byte
	dst0      []uint16
	dst1      []uint16
	dst2      []uint16
	yOff      int
	c0Off     int
	c1Off     int
	aOff      int
	stride    int
	aStride   int
	mbCount   int
	vW0       int32
	vW1       int32
	wEven0    int32
	wEven1    int32
	wOdd0     int32
	wOdd1     int32
	prevU     int32
	prevV     int32
	lastNextU int32
	lastNextV int32
	offRound  int32
	aOffRound int32
	high      int32
	scale     uint8
	aScale    uint8
	singleRow bool
	scale8    bool
}

// jxrUpsampleRowParams 保存子采样宏块行融合上采样与颜色打包汇编内核的只读参数布局
type jxrUpsampleRowParams struct {
	yBase        *int32
	c0Base       *int32
	c1Base       *int32
	aBase        *int32
	dst          *byte
	dst0         *uint16
	dst1         *uint16
	dst2         *uint16
	strideBytes  int64
	aStrideBytes int64
	mbCount      int64
	vW0          int32
	vW1          int32
	wEven0       int32
	wEven1       int32
	wOdd0        int32
	wOdd1        int32
	prevU        int32
	prevV        int32
	lastNextU    int32
	lastNextV    int32
	offRound     int32
	aOffRound    int32
	high         int32
	scale        uint32
	aScale       uint32
	flags        uint32
}

// jxrICCFast8RowParams 保存八位矩阵曲线ICC整行SIMD转换的只读指针与步长参数
type jxrICCFast8RowParams struct {
	rSrc       *uint16
	gSrc       *uint16
	bSrc       *uint16
	aSrc       *uint16
	rCol       *float64
	gCol       *float64
	bCol       *float64
	lut8Base   *byte
	lut8Thresh *float64
	wordLUT    *float64
	byteToF64  *float64
	dstBytes   *byte
	dstFloats  *float64
	slowIdx    *int32
	stepBytes  int64
	width      int64
	slowCap    int64
	slowCount  int64
}

// jxrCLUTRowParams 保存三维与四维ICC查找表整行SIMD插值的只读指针、网格与步长参数
type jxrCLUTRowParams struct {
	in0       *float64
	in1       *float64
	in2       *float64
	in3       *float64
	out0      *float64
	out1      *float64
	out2      *float64
	data      *byte
	n         int64
	p0        int64
	p1        int64
	p2        int64
	p3        int64
	s0        int64
	s1        int64
	s2        int64
	s3        int64
	precision int64
}

// jxrMat3RowF64Params 保存双精度三通道原地3x3矩阵乘SIMD参数
type jxrMat3RowF64Params struct {
	x   *float64
	y   *float64
	z   *float64
	n   int64
	mat [9]float64
}

// jxrFloat32PackParams 保存三十二位浮点向量化位组装的只读主平面与透明度位域常量
type jxrFloat32PackParams struct {
	mantissa  uint32
	fracShift uint32
	unitM1    int32
	biasA     int32
	biasB     int32
	biasBSh   int32
	scaled    uint32
	aMantissa uint32
	aFracSh   uint32
	aUnitM1   int32
	aBiasA    int32
	aBiasB    int32
	aBiasBSh  int32
	aScaled   uint32
}

// jxrLoadUnsignedParams 保存无符号八位与十六位样本去交错块装载汇编内核的只读参数布局
type jxrLoadUnsignedParams struct {
	s0             *uint16
	s1             *uint16
	s2             *uint16
	s3             *uint16
	dst            *int32
	rowStrideBytes int64
	rows           int64
	stride         uint32
	mask8          uint32
	scale          uint32
	biasScaled     int32
}

// jxrQuantHighParams 保存三十二位高通量化与块最大绝对值融合SIMD内核的只读参数布局
type jxrQuantHighParams struct {
	values   *int32
	maxAbs   *int32
	blocks   int64
	factor   int32
	inv32    uint32
	shift    uint32
	half     int32
	evenMask int32
	minQ     int32
	maxQ     int32
	limit    uint32
	isPow2   uint32
	pad      uint32
}

// makeJXRFloat32PackParams 构造三十二位浮点向量化位组装的只读位域常量表
// 入参: mantissa 主平面尾数位数, bias 主平面指数偏置, scaled 主平面是否执行右移三缩放, aMantissa 透明度尾数位数, aBias 透明度指数偏置, aScaled 透明度是否缩放
// 返回: jxrFloat32PackParams 只读位域常量表
func makeJXRFloat32PackParams(mantissa, bias uint8, scaled bool, aMantissa, aBias uint8, aScaled bool) jxrFloat32PackParams {
	unitM1 := int32((uint32(1) << mantissa) - 1)
	biasA := int32(127) - int32(bias)
	biasB := int32(1) - int32(bias) - int32(mantissa)
	aUnitM1 := int32((uint32(1) << aMantissa) - 1)
	aBiasA := int32(127) - int32(aBias)
	aBiasB := int32(1) - int32(aBias) - int32(aMantissa)
	var sc, asc uint32
	if scaled {
		sc = 1
	}
	if aScaled {
		asc = 1
	}
	return jxrFloat32PackParams{
		mantissa:  uint32(mantissa),
		fracShift: uint32(23 - mantissa),
		unitM1:    unitM1,
		biasA:     biasA,
		biasB:     biasB,
		biasBSh:   biasB << 23,
		scaled:    sc,
		aMantissa: uint32(aMantissa),
		aFracSh:   uint32(23 - aMantissa),
		aUnitM1:   aUnitM1,
		aBiasA:    aBiasA,
		aBiasB:    aBiasB,
		aBiasBSh:  aBiasB << 23,
		aScaled:   asc,
	}
}

// jxrSafeLimitInt32 返回对应字长模式的纯三十二位零溢出安全上界
// 入参: longWord 是否使用三十二位范围
// 返回: uint32 纯三十二位安全偏移上界
func jxrSafeLimitInt32(longWord bool) uint32 {
	if longWord {
		return jxrSafeInt32Limit
	}
	return uint32(jxrSafeShortLimit)
}

// jxrSafeBlock16Int32 用单次位掩码或汇总判断十六个三十二位值是否均处于纯三十二位零溢出快路径安全范围内
// 入参: v 待检查的十六个三十二位系数, longWord 是否使用三十二位范围
// 返回: bool 全部值处于安全范围内时为真
func jxrSafeBlock16Int32(v *[16]int32, longWord bool) bool {
	offset := jxrSafeLimitInt32(longWord)
	acc := (uint32(v[0]) + offset) | (uint32(v[1]) + offset) | (uint32(v[2]) + offset) | (uint32(v[3]) + offset) |
		(uint32(v[4]) + offset) | (uint32(v[5]) + offset) | (uint32(v[6]) + offset) | (uint32(v[7]) + offset) |
		(uint32(v[8]) + offset) | (uint32(v[9]) + offset) | (uint32(v[10]) + offset) | (uint32(v[11]) + offset) |
		(uint32(v[12]) + offset) | (uint32(v[13]) + offset) | (uint32(v[14]) + offset) | (uint32(v[15]) + offset)
	return acc < offset<<1
}

// jxrSafeValues4Int32 用单次位掩码或汇总判断四个三十二位值是否均处于纯三十二位零溢出快路径安全范围内
// 入参: a, b, c, d 待检查的四个三十二位值, longWord 是否使用三十二位范围
// 返回: bool 全部值处于安全范围内时为真
func jxrSafeValues4Int32(a, b, c, d int32, longWord bool) bool {
	offset := jxrSafeLimitInt32(longWord)
	return ((uint32(a) + offset) | (uint32(b) + offset) | (uint32(c) + offset) | (uint32(d) + offset)) < offset<<1
}

// jxrSafeBlock8Int32 用单次位掩码或汇总判断八个三十二位值是否均处于纯三十二位零溢出快路径安全范围内
// 入参: v 待检查的八个三十二位系数, longWord 是否使用三十二位范围
// 返回: bool 全部值处于安全范围内时为真
func jxrSafeBlock8Int32(v *[8]int32, longWord bool) bool {
	offset := jxrSafeLimitInt32(longWord)
	acc := (uint32(v[0]) + offset) | (uint32(v[1]) + offset) | (uint32(v[2]) + offset) | (uint32(v[3]) + offset) |
		(uint32(v[4]) + offset) | (uint32(v[5]) + offset) | (uint32(v[6]) + offset) | (uint32(v[7]) + offset)
	return acc < offset<<1
}

// jxrT2x2FastInt32 执行纯三十二位无校验带舍入量四点整数变换
// 入参: a, b, c, d 处于安全范围的三十二位输入值, round 零或一的舍入量
// 返回: int32 四个变换值
func jxrT2x2FastInt32(a, b, c, d, round int32) (int32, int32, int32, int32) {
	a += d
	b -= c
	t := (a - b + round) >> 1
	oldC := c
	c, d = t-d, t-oldC
	a -= d
	b += c
	return a, b, c, d
}

// jxrT2FastInt32 执行纯三十二位无校验两点整数逆变换
// 入参: a, b 处于安全范围的三十二位输入值
// 返回: int32 两个变换值
func jxrT2FastInt32(a, b int32) (int32, int32) {
	a -= (b + 1) >> 1
	b += a
	return a, b
}

// jxrForward2FastInt32 执行纯三十二位无校验两点整数正变换
// 入参: a, b 处于安全范围的三十二位输入值
// 返回: int32 两个变换值
func jxrForward2FastInt32(a, b int32) (int32, int32) {
	b -= a
	a += (b + 1) >> 1
	return a, b
}

// jxrForward4Int32Scalar 执行纯三十二位标量四乘四整数正变换，原地替换样本为系数
// 入参: values 处于安全范围的十六个三十二位样本
func jxrForward4Int32Scalar(values *[16]int32) {
	v0, v1, v2, v3 := values[0], values[1], values[2], values[3]
	v4, v5, v6, v7 := values[4], values[5], values[6], values[7]
	v8, v9, v10, v11 := values[8], values[9], values[10], values[11]
	v12, v13, v14, v15 := values[12], values[13], values[14], values[15]
	v0 += v15
	v3 -= v12
	t := (v0 - v3) >> 1
	oldC := v12
	v12, v15 = t-v15, t-oldC
	v0 -= v15
	v3 += v12
	v5 += v10
	v6 -= v9
	t = (v5 - v6) >> 1
	oldC = v9
	v9, v10 = t-v10, t-oldC
	v5 -= v10
	v6 += v9
	v1 += v14
	v2 -= v13
	t = (v1 - v2) >> 1
	oldC = v13
	v13, v14 = t-v14, t-oldC
	v1 -= v14
	v2 += v13
	v4 += v11
	v7 -= v8
	t = (v4 - v7) >> 1
	oldC = v8
	v8, v11 = t-v11, t-oldC
	v4 -= v11
	v7 += v8
	v0 += v5
	v1 -= v4
	t = (v0 - v1 + 1) >> 1
	oldC = v4
	v4, v5 = t-v5, t-oldC
	v0 -= v5
	v1 += v4
	v3 -= v6
	v2 += v7
	v6 += (v3 + 1) >> 1
	v7 = ((v2 + 1) >> 1) - v7
	v3 -= (3*v2 + 4) >> 3
	v2 += (3*v3 + 4) >> 3
	v7 -= (3*v6 + 4) >> 3
	v6 += (3*v7 + 4) >> 3
	v7 += v3 >> 1
	v6 -= (v2 + 1) >> 1
	v3 -= v7
	v2 += v6
	v12 -= v9
	v8 += v13
	v9 += (v12 + 1) >> 1
	v13 = ((v8 + 1) >> 1) - v13
	v12 -= (3*v8 + 4) >> 3
	v8 += (3*v12 + 4) >> 3
	v13 -= (3*v9 + 4) >> 3
	v9 += (3*v13 + 4) >> 3
	v13 += v12 >> 1
	v9 -= (v8 + 1) >> 1
	v12 -= v13
	v8 += v9
	v11, v14 = -v11, -v14
	v15 += v10
	v14 -= v11
	t1, t2 := v15>>1, v14>>1
	v10 -= t1
	v11 += t2
	v10 += (v11*3 + 4) >> 3
	v11 -= (v10*3 + 3) >> 2
	v10 += (v11*3 + 3) >> 3
	v11 -= t2
	v10 += t1
	v14 += v11
	v15 -= v10
	values[0], values[1], values[2], values[3] = v0, v8, v4, v13
	values[4], values[5], values[6], values[7] = v2, v15, v3, v14
	values[8], values[9], values[10], values[11] = v1, v12, v5, v9
	values[12], values[13], values[14], values[15] = v7, v11, v6, v10
}

// jxrForward4BatchScalar 按批校验并执行count个连续四乘四块的纯三十二位标量正变换，任一块超界时保持目标与直流未改并返回假
// 入参: dst 目标连续系数切片, src 源连续样本切片, dc 非空时接收各块直流并将目标块首位置零, count 批块数, longWord 是否使用三十二位范围
// 返回: bool 全部块均在安全范围内并完成写入时为真
func jxrForward4BatchScalar(dst, src, dc []int32, count int, longWord bool) bool {
	offset := jxrSafeLimitInt32(longWord)
	limit2 := offset << 1
	var acc uint32
	for b := range count {
		s := src[b*16 : b*16+16]
		acc |= (uint32(s[0]) + offset) | (uint32(s[1]) + offset) | (uint32(s[2]) + offset) | (uint32(s[3]) + offset) |
			(uint32(s[4]) + offset) | (uint32(s[5]) + offset) | (uint32(s[6]) + offset) | (uint32(s[7]) + offset) |
			(uint32(s[8]) + offset) | (uint32(s[9]) + offset) | (uint32(s[10]) + offset) | (uint32(s[11]) + offset) |
			(uint32(s[12]) + offset) | (uint32(s[13]) + offset) | (uint32(s[14]) + offset) | (uint32(s[15]) + offset)
	}
	if acc >= limit2 {
		return false
	}
	extractDC := len(dc) != 0
	for b := range count {
		s := src[b*16 : b*16+16]
		d := dst[b*16 : b*16+16]
		var block [16]int32
		copy(block[:], s)
		jxrForward4Int32Scalar(&block)
		if extractDC {
			dc[b] = block[0]
			block[0] = 0
		}
		copy(d, block[:])
	}
	return true
}

// jxrInverse4Int32Scalar 执行纯三十二位标量四乘四整数逆变换，原地替换系数
// 入参: values 处于安全范围的十六个三十二位变换系数
func jxrInverse4Int32Scalar(values *[16]int32) {
	v0, v1, v2, v3 := values[0], values[8], values[4], values[6]
	v4, v5, v6, v7 := values[2], values[10], values[14], values[12]
	v8, v9, v10, v11 := values[1], values[11], values[15], values[13]
	v12, v13, v14, v15 := values[9], values[3], values[7], values[5]
	v0 += v5
	v1 -= v4
	t := (v0 - v1 + 1) >> 1
	oldC := v4
	v4, v5 = t-v5, t-oldC
	v0 -= v5
	v1 += v4
	v3 += v7
	v2 -= v6
	v7 -= v3 >> 1
	v6 += (v2 + 1) >> 1
	v2 -= (3*v3 + 4) >> 3
	v3 += (3*v2 + 4) >> 3
	v6 -= (3*v7 + 4) >> 3
	v7 += (3*v6 + 4) >> 3
	v6 -= (v3 + 1) >> 1
	v7 = ((v2 + 1) >> 1) - v7
	v3 += v6
	v2 -= v7
	v12 += v13
	v8 -= v9
	v13 -= v12 >> 1
	v9 += (v8 + 1) >> 1
	v8 -= (3*v12 + 4) >> 3
	v12 += (3*v8 + 4) >> 3
	v9 -= (3*v13 + 4) >> 3
	v13 += (3*v9 + 4) >> 3
	v9 -= (v12 + 1) >> 1
	v13 = ((v8 + 1) >> 1) - v13
	v12 += v9
	v8 -= v13
	v15 += v10
	v14 -= v11
	t1, t2 := v15>>1, v14>>1
	v10 -= t1
	v11 += t2
	v10 -= (v11*3 + 3) >> 3
	v11 += (v10*3 + 3) >> 2
	v10 -= (v11*3 + 4) >> 3
	v11 -= t2
	v10 += t1
	v14 += v11
	v15 -= v10
	v11, v14 = -v11, -v14
	v0 += v15
	v3 -= v12
	t = (v0 - v3) >> 1
	oldC = v12
	v12, v15 = t-v15, t-oldC
	v0 -= v15
	v3 += v12
	v5 += v10
	v6 -= v9
	t = (v5 - v6) >> 1
	oldC = v9
	v9, v10 = t-v10, t-oldC
	v5 -= v10
	v6 += v9
	v1 += v14
	v2 -= v13
	t = (v1 - v2) >> 1
	oldC = v13
	v13, v14 = t-v14, t-oldC
	v1 -= v14
	v2 += v13
	v4 += v11
	v7 -= v8
	t = (v4 - v7) >> 1
	oldC = v8
	v8, v11 = t-v11, t-oldC
	v4 -= v11
	v7 += v8
	values[0], values[1], values[2], values[3] = v0, v1, v2, v3
	values[4], values[5], values[6], values[7] = v4, v5, v6, v7
	values[8], values[9], values[10], values[11] = v8, v9, v10, v11
	values[12], values[13], values[14], values[15] = v12, v13, v14, v15
}

// jxrInverse4BatchScalar 按批校验并执行count个连续四乘四块的纯三十二位标量逆变换，任一块超界时保持目标未改并返回假
// 入参: dst 目标连续样本切片, src 源连续高通切片, dc 连续低通重建切片, count 批块数, longWord 是否使用三十二位范围
// 返回: bool 全部块均在安全范围内并完成写入时为真
func jxrInverse4BatchScalar(dst, src, dc []int32, count int, longWord bool) bool {
	offset := jxrSafeLimitInt32(longWord)
	limit2 := offset << 1
	var acc uint32
	for b := range count {
		s := src[b*16 : b*16+16]
		acc |= (uint32(dc[b]) + offset) | (uint32(s[1]) + offset) | (uint32(s[2]) + offset) | (uint32(s[3]) + offset) |
			(uint32(s[4]) + offset) | (uint32(s[5]) + offset) | (uint32(s[6]) + offset) | (uint32(s[7]) + offset) |
			(uint32(s[8]) + offset) | (uint32(s[9]) + offset) | (uint32(s[10]) + offset) | (uint32(s[11]) + offset) |
			(uint32(s[12]) + offset) | (uint32(s[13]) + offset) | (uint32(s[14]) + offset) | (uint32(s[15]) + offset)
	}
	if acc >= limit2 {
		return false
	}
	for b := range count {
		s := src[b*16 : b*16+16]
		d := dst[b*16 : b*16+16]
		var block [16]int32
		block[0] = dc[b]
		copy(block[1:], s[1:])
		jxrInverse4Int32Scalar(&block)
		copy(d, block[:])
	}
	return true
}

// jxrOverlap4x4Int32Scalar 执行纯三十二位标量四乘四重叠后滤波，原地替换输入
// 入参: v 处于安全范围的十六个三十二位输入值
func jxrOverlap4x4Int32Scalar(v *[16]int32) {
	v0, v1, v2, v3 := v[0], v[1], v[2], v[3]
	v4, v5, v6, v7 := v[4], v[5], v[6], v[7]
	v8, v9, v10, v11 := v[8], v[9], v[10], v[11]
	v12, v13, v14, v15 := v[12], v[13], v[14], v[15]
	v0 += v15
	v3 -= v12
	t := (v0 - v3) >> 1
	oldC := v12
	v12, v15 = t-v15, t-oldC
	v0 -= v15
	v3 += v12
	v1 += v14
	v2 -= v13
	t = (v1 - v2) >> 1
	oldC = v13
	v13, v14 = t-v14, t-oldC
	v1 -= v14
	v2 += v13
	v4 += v11
	v7 -= v8
	t = (v4 - v7) >> 1
	oldC = v8
	v8, v11 = t-v11, t-oldC
	v4 -= v11
	v7 += v8
	v5 += v10
	v6 -= v9
	t = (v5 - v6) >> 1
	oldC = v9
	v9, v10 = t-v10, t-oldC
	v5 -= v10
	v6 += v9
	v13 -= (v12 + 1) >> 1
	v12 += (v13 + 1) >> 1
	v9 -= (v8 + 1) >> 1
	v8 += (v9 + 1) >> 1
	v7 -= (v3 + 1) >> 1
	v3 += (v7 + 1) >> 1
	v6 -= (v2 + 1) >> 1
	v2 += (v6 + 1) >> 1
	v15 += v10
	v14 -= v11
	t1, t2 := v15>>1, v14>>1
	v10 -= t1
	v11 += t2
	v10 -= (v11*3 + 6) >> 3
	v11 += (v10*3 + 2) >> 2
	v10 -= (v11*3 + 4) >> 3
	v11 -= t2
	v10 += t1
	v14 += v11
	v15 -= v10
	v0 += v15
	v15 = (v0 >> 1) - v15
	v0 += (v15 * 3) >> 3
	v15 += (v0 * 3) >> 4
	v15 += v0 >> 7
	v15 -= v0 >> 10
	v1 += v14
	v14 = (v1 >> 1) - v14
	v1 += (v14 * 3) >> 3
	v14 += (v1 * 3) >> 4
	v14 += v1 >> 7
	v14 -= v1 >> 10
	v4 += v11
	v11 = (v4 >> 1) - v11
	v4 += (v11 * 3) >> 3
	v11 += (v4 * 3) >> 4
	v11 += v4 >> 7
	v11 -= v4 >> 10
	v5 += v10
	v10 = (v5 >> 1) - v10
	v5 += (v10 * 3) >> 3
	v10 += (v5 * 3) >> 4
	v10 += v5 >> 7
	v10 -= v5 >> 10
	v3 -= v12
	v0 += (v15*3 + 4) >> 3
	v15 -= v3 >> 1
	v12 = ((v0 - v3) >> 1) - v12
	v12, v15 = v15, v12
	v0 -= v15
	v3 += v12
	v2 -= v13
	v1 += (v14*3 + 4) >> 3
	v14 -= v2 >> 1
	v13 = ((v1 - v2) >> 1) - v13
	v13, v14 = v14, v13
	v1 -= v14
	v2 += v13
	v7 -= v8
	v4 += (v11*3 + 4) >> 3
	v11 -= v7 >> 1
	v8 = ((v4 - v7) >> 1) - v8
	v8, v11 = v11, v8
	v4 -= v11
	v7 += v8
	v6 -= v9
	v5 += (v10*3 + 4) >> 3
	v10 -= v6 >> 1
	v9 = ((v5 - v6) >> 1) - v9
	v9, v10 = v10, v9
	v5 -= v10
	v6 += v9
	v[0], v[1], v[2], v[3] = v0, v1, v2, v3
	v[4], v[5], v[6], v[7] = v4, v5, v6, v7
	v[8], v[9], v[10], v[11] = v8, v9, v10, v11
	v[12], v[13], v[14], v[15] = v12, v13, v14, v15
}

// jxrOverlap4x4PatchInt32Scalar 从四个二乘二微块切片执行安全检测与纯三十二位标量重叠后滤波
// 入参: s00, s01, s10, s11 四个长度不少于六的三十二位子块切片, longWord 是否使用三十二位范围
// 返回: bool 处于安全范围内并完成原地滤波时为真
func jxrOverlap4x4PatchInt32Scalar(s00, s01, s10, s11 []int32, longWord bool) bool {
	values := [16]int32{
		s00[0], s00[1], s01[0], s01[1],
		s00[4], s00[5], s01[4], s01[5],
		s10[0], s10[1], s11[0], s11[1],
		s10[4], s10[5], s11[4], s11[5],
	}
	if !jxrSafeBlock16Int32(&values, longWord) {
		return false
	}
	jxrOverlap4x4Int32Scalar(&values)
	s00[0], s00[1], s00[4], s00[5] = values[0], values[1], values[4], values[5]
	s01[0], s01[1], s01[4], s01[5] = values[2], values[3], values[6], values[7]
	s10[0], s10[1], s10[4], s10[5] = values[8], values[9], values[12], values[13]
	s11[0], s11[1], s11[4], s11[5] = values[10], values[11], values[14], values[15]
	return true
}

// jxrOverlap4x4BandInt32Scalar 标量扫描整行四乘四重叠后滤波条带，遇超界块立即停止并返回已完成块数
// 入参: topBase 上半行首宏块起始切片, botBase 下半行首宏块起始切片, stride 宏块步长, startSub 起始子块下标, blocksPerMB 每宏块子块数, count 总块数, longWord 是否使用三十二位范围
// 返回: int 已完成的重叠块数
func jxrOverlap4x4BandInt32Scalar(topBase, botBase []int32, stride, startSub, blocksPerMB, count int, longWord bool) int {
	mb, sub := 0, startSub
	for done := range count {
		off0 := mb*stride + sub*16 + 2
		off1 := off0 + 14
		nextSub := sub + 1
		nextMB := mb
		if nextSub == blocksPerMB {
			nextSub = 0
			nextMB = mb + 1
			off1 = nextMB * stride
		}
		if !jxrOverlap4x4PatchInt32Scalar(topBase[off0:off0+6], topBase[off1:off1+6], botBase[off0:off0+6], botBase[off1:off1+6], longWord) {
			return done
		}
		mb, sub = nextMB, nextSub
	}
	return count
}

// jxrPrefilter4x4Int32Scalar 执行纯三十二位标量四乘四重叠预滤波，原地替换输入
// 入参: v 处于安全范围的十六个三十二位输入值
func jxrPrefilter4x4Int32Scalar(v *[16]int32) {
	v0, v1, v2, v3 := v[0], v[1], v[2], v[3]
	v4, v5, v6, v7 := v[4], v[5], v[6], v[7]
	v8, v9, v10, v11 := v[8], v[9], v[10], v[11]
	v12, v13, v14, v15 := v[12], v[13], v[14], v[15]
	v0 += v15
	v3 -= v12
	t1, t2 := v15, v12
	v12 = ((v0 - v3) >> 1) - t1
	v15 = t2 + (v3 >> 1)
	v3 += v12
	v0 -= (v15*3 + 4) >> 3
	v1 += v14
	v2 -= v13
	t1, t2 = v14, v13
	v13 = ((v1 - v2) >> 1) - t1
	v14 = t2 + (v2 >> 1)
	v2 += v13
	v1 -= (v14*3 + 4) >> 3
	v4 += v11
	v7 -= v8
	t1, t2 = v11, v8
	v8 = ((v4 - v7) >> 1) - t1
	v11 = t2 + (v7 >> 1)
	v7 += v8
	v4 -= (v11*3 + 4) >> 3
	v5 += v10
	v6 -= v9
	t1, t2 = v10, v9
	v9 = ((v5 - v6) >> 1) - t1
	v10 = t2 + (v6 >> 1)
	v6 += v9
	v5 -= (v10*3 + 4) >> 3
	v15 -= (v0 * 3) >> 4
	v15 -= v0 >> 7
	v15 += v0 >> 10
	v0 -= (v15 * 3) >> 3
	v15 = (v0 >> 1) - v15
	v0 -= v15
	v14 -= (v1 * 3) >> 4
	v14 -= v1 >> 7
	v14 += v1 >> 10
	v1 -= (v14 * 3) >> 3
	v14 = (v1 >> 1) - v14
	v1 -= v14
	v11 -= (v4 * 3) >> 4
	v11 -= v4 >> 7
	v11 += v4 >> 10
	v4 -= (v11 * 3) >> 3
	v11 = (v4 >> 1) - v11
	v4 -= v11
	v10 -= (v5 * 3) >> 4
	v10 -= v5 >> 7
	v10 += v5 >> 10
	v5 -= (v10 * 3) >> 3
	v10 = (v5 >> 1) - v10
	v5 -= v10
	v12 -= (v13 + 1) >> 1
	v13 += (v12 + 1) >> 1
	v8 -= (v9 + 1) >> 1
	v9 += (v8 + 1) >> 1
	v3 -= (v7 + 1) >> 1
	v7 += (v3 + 1) >> 1
	v2 -= (v6 + 1) >> 1
	v6 += (v2 + 1) >> 1
	v15 += v10
	v14 -= v11
	t1, t2 = v15>>1, v14>>1
	v10 -= t1
	v11 += t2
	v10 += (v11*3 + 4) >> 3
	v11 -= (v10*3 + 2) >> 2
	v10 += (v11*3 + 6) >> 3
	v11 -= t2
	v10 += t1
	v14 += v11
	v15 -= v10
	v0 += v15
	v12 -= v3
	t := (v0 - v12) >> 1
	oldC := v3
	v3, v15 = t-v15, t-oldC
	v0 -= v15
	v12 += v3
	v1 += v14
	v2 -= v13
	t = (v1 - v2) >> 1
	oldC = v13
	v13, v14 = t-v14, t-oldC
	v1 -= v14
	v2 += v13
	v4 += v11
	v7 -= v8
	t = (v4 - v7) >> 1
	oldC = v8
	v8, v11 = t-v11, t-oldC
	v4 -= v11
	v7 += v8
	v5 += v10
	v6 -= v9
	t = (v5 - v6) >> 1
	oldC = v9
	v9, v10 = t-v10, t-oldC
	v5 -= v10
	v6 += v9
	v[0], v[1], v[2], v[3] = v0, v1, v2, v3
	v[4], v[5], v[6], v[7] = v4, v5, v6, v7
	v[8], v[9], v[10], v[11] = v8, v9, v10, v11
	v[12], v[13], v[14], v[15] = v12, v13, v14, v15
}

// jxrPrefilter4x4PatchInt32Scalar 从四个二乘二微块切片执行安全检测与纯三十二位标量重叠预滤波
// 入参: s00, s01, s10, s11 四个长度不少于六的三十二位子块切片, longWord 是否使用三十二位范围
// 返回: bool 处于安全范围内并完成原地滤波时为真
func jxrPrefilter4x4PatchInt32Scalar(s00, s01, s10, s11 []int32, longWord bool) bool {
	values := [16]int32{
		s00[0], s00[1], s01[0], s01[1],
		s00[4], s00[5], s01[4], s01[5],
		s10[0], s10[1], s11[0], s11[1],
		s10[4], s10[5], s11[4], s11[5],
	}
	if !jxrSafeBlock16Int32(&values, longWord) {
		return false
	}
	jxrPrefilter4x4Int32Scalar(&values)
	s00[0], s00[1], s00[4], s00[5] = values[0], values[1], values[4], values[5]
	s01[0], s01[1], s01[4], s01[5] = values[2], values[3], values[6], values[7]
	s10[0], s10[1], s10[4], s10[5] = values[8], values[9], values[12], values[13]
	s11[0], s11[1], s11[4], s11[5] = values[10], values[11], values[14], values[15]
	return true
}

// jxrPrefilter4x4BandInt32Scalar 标量扫描整行四乘四重叠预滤波条带，遇超界块立即停止并返回已完成块数
// 入参: topBase 上半行首宏块起始切片, botBase 下半行首宏块起始切片, stride 宏块步长, startSub 起始子块下标, blocksPerMB 每宏块子块数, count 总块数, longWord 是否使用三十二位范围
// 返回: int 已完成的重叠块数
func jxrPrefilter4x4BandInt32Scalar(topBase, botBase []int32, stride, startSub, blocksPerMB, count int, longWord bool) int {
	mb, sub := 0, startSub
	for done := range count {
		off0 := mb*stride + sub*16 + 2
		off1 := off0 + 14
		nextSub := sub + 1
		nextMB := mb
		if nextSub == blocksPerMB {
			nextSub = 0
			nextMB = mb + 1
			off1 = nextMB * stride
		}
		if !jxrPrefilter4x4PatchInt32Scalar(topBase[off0:off0+6], topBase[off1:off1+6], botBase[off0:off0+6], botBase[off1:off1+6], longWord) {
			return done
		}
		mb, sub = nextMB, nextSub
	}
	return count
}

// jxrOverlap2x2Int32Scalar 执行纯三十二位无校验子采样色度二乘二重叠后滤波
// 入参: a, b, c, d 处于安全范围的四个三十二位输入值
// 返回: int32 四个后滤波结果
func jxrOverlap2x2Int32Scalar(a, b, c, d int32) (int32, int32, int32, int32) {
	a += d
	b += c
	d -= (a + 1) >> 1
	c -= (b + 1) >> 1
	b += (a + 2) >> 2
	a += (b + 1) >> 1
	a += b >> 5
	a += b >> 9
	a += b >> 13
	b += (a + 2) >> 2
	d += (a + 1) >> 1
	c += (b + 1) >> 1
	a -= d
	b -= c
	return a, b, c, d
}

// jxrPrefilter2x2Int32Scalar 执行纯三十二位无校验子采样色度二乘二重叠预滤波
// 入参: a, b, c, d 处于安全范围的四个三十二位输入值
// 返回: int32 四个预滤波结果
func jxrPrefilter2x2Int32Scalar(a, b, c, d int32) (int32, int32, int32, int32) {
	a += d
	b += c
	d -= (a + 1) >> 1
	c -= (b + 1) >> 1
	b -= (a + 2) >> 2
	a -= b >> 13
	a -= b >> 9
	a -= b >> 5
	a -= (b + 1) >> 1
	b -= (a + 2) >> 2
	d += (a + 1) >> 1
	c += (b + 1) >> 1
	a -= d
	b -= c
	return a, b, c, d
}

// jxrOverlap2x2BandInt32Scalar 标量扫描整行子采样色度二乘二重叠后滤波条带，遇超界块立即停止并返回已完成块数
// 入参: top 上行首宏块切片, bot 下行首宏块切片, stride 宏块步长, count 总块数, longWord 是否使用三十二位范围
// 返回: int 已完成的二乘二色度块数
func jxrOverlap2x2BandInt32Scalar(top, bot []int32, stride, count int, longWord bool) int {
	offset := jxrSafeLimitInt32(longWord)
	limit2 := offset << 1
	for done := range count {
		i0 := done*stride + 1
		i1 := (done + 1) * stride
		a, b, c, d := top[i0], top[i1], bot[i0], bot[i1]
		if ((uint32(a) + offset) | (uint32(b) + offset) | (uint32(c) + offset) | (uint32(d) + offset)) >= limit2 {
			return done
		}
		top[i0], top[i1], bot[i0], bot[i1] = jxrOverlap2x2Int32Scalar(a, b, c, d)
	}
	return count
}

// jxrPrefilter2x2BandInt32Scalar 标量扫描整行子采样色度二乘二重叠预滤波条带，遇超界块立即停止并返回已完成块数
// 入参: top 上行首宏块切片, bot 下行首宏块切片, stride 宏块步长, count 总块数, longWord 是否使用三十二位范围
// 返回: int 已完成的二乘二色度块数
func jxrPrefilter2x2BandInt32Scalar(top, bot []int32, stride, count int, longWord bool) int {
	offset := jxrSafeLimitInt32(longWord)
	limit2 := offset << 1
	for done := range count {
		i0 := done*stride + 1
		i1 := (done + 1) * stride
		a, b, c, d := top[i0], top[i1], bot[i0], bot[i1]
		if ((uint32(a) + offset) | (uint32(b) + offset) | (uint32(c) + offset) | (uint32(d) + offset)) >= limit2 {
			return done
		}
		top[i0], top[i1], bot[i0], bot[i1] = jxrPrefilter2x2Int32Scalar(a, b, c, d)
	}
	return count
}

// jxrPackGrayPlanar4Scalar 在纯三十二位安全范围内将单个四像素微块打包为单平面无符号十六位样本
// 入参: src 长度不少于四的样本切片, dst 长度不少于四的目标切片, offRound 偏置与舍入之和, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackGrayPlanar4Scalar(src []int32, dst []uint16, offRound, high int32, scale uint8) bool {
	a0, a1, a2, a3 := src[0], src[1], src[2], src[3]
	if ((uint32(a0) + jxrSafePixelInt32Limit) | (uint32(a1) + jxrSafePixelInt32Limit) | (uint32(a2) + jxrSafePixelInt32Limit) | (uint32(a3) + jxrSafePixelInt32Limit)) >= jxrSafePixelInt32Limit<<1 {
		return false
	}
	dst[0] = uint16(min(high, max(0, (a0+offRound)>>scale)))
	dst[1] = uint16(min(high, max(0, (a1+offRound)>>scale)))
	dst[2] = uint16(min(high, max(0, (a2+offRound)>>scale)))
	dst[3] = uint16(min(high, max(0, (a3+offRound)>>scale)))
	return true
}

// jxrPackRGBPlanar4Scalar 在纯三十二位安全范围内将单个四像素微块执行YCoCg到RGB逆变换并写入三平面
// 入参: s0, s1, s2 长度不少于四的三分量样本切片, d0, d1, d2 长度不少于四的目标切片, offRound 偏置与舍入之和, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGBPlanar4Scalar(s0, s1, s2 []int32, d0, d1, d2 []uint16, offRound, high int32, scale uint8) bool {
	var ov uint32
	for k := range 4 {
		ov |= (uint32(s0[k]) + jxrSafePixelInt32Limit) | (uint32(s1[k]) + jxrSafePixelInt32Limit) | (uint32(s2[k]) + jxrSafePixelInt32Limit)
	}
	if ov >= jxrSafePixelInt32Limit<<1 {
		return false
	}
	for k := range 4 {
		v0, v1, v2 := s0[k], s1[k], s2[k]
		t := -v1
		g := v0 - (t >> 1)
		r := t + g - ((v2 + 1) >> 1)
		b := v2 + r
		d0[k] = uint16(min(high, max(0, (r+offRound)>>scale)))
		d1[k] = uint16(min(high, max(0, (g+offRound)>>scale)))
		d2[k] = uint16(min(high, max(0, (b+offRound)>>scale)))
	}
	return true
}

// jxrPackCMYKPlanar4Scalar 在纯三十二位安全范围内将单个四像素微块执行YUVK到CMYK逆变换并写入四平面
// 入参: s0, s1, s2, s3 长度不少于四的四分量样本切片, d0, d1, d2, d3 长度不少于四的目标切片, halfOff 半偏置, round 舍入量, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackCMYKPlanar4Scalar(s0, s1, s2, s3 []int32, d0, d1, d2, d3 []uint16, halfOff, round, high int32, scale uint8) bool {
	var ov uint32
	for k := range 4 {
		ov |= (uint32(s0[k]) + jxrSafePixelInt32Limit) | (uint32(s1[k]) + jxrSafePixelInt32Limit) | (uint32(s2[k]) + jxrSafePixelInt32Limit) | (uint32(s3[k]) + jxrSafePixelInt32Limit)
	}
	if ov >= jxrSafePixelInt32Limit<<1 {
		return false
	}
	posOff, negOff := halfOff+round, round-halfOff
	for k := range 4 {
		v0, v1, v2, v3 := s0[k], s1[k], s2[k], s3[k]
		kv := v3 + (v0 >> 1)
		mv := kv - v0 - (v1 >> 1)
		cv := v1 + mv + (v2 >> 1)
		yv := cv - v2
		d0[k] = uint16(min(high, max(0, (cv+posOff)>>scale)))
		d1[k] = uint16(min(high, max(0, (mv+posOff)>>scale)))
		d2[k] = uint16(min(high, max(0, (yv+posOff)>>scale)))
		d3[k] = uint16(min(high, max(0, (kv+negOff)>>scale)))
	}
	return true
}

// jxrPackGrayPlanar8Scalar 在纯三十二位安全范围内将同宏块相邻两微块共八像素打包为单平面样本
// 入参: src 首微块起始切片，次微块位于偏移十六处, dst 长度不少于八的目标切片, offRound 偏置与舍入之和, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackGrayPlanar8Scalar(src []int32, dst []uint16, offRound, high int32, scale uint8) bool {
	return jxrPackGrayPlanar4Scalar(src[:4], dst[:4], offRound, high, scale) &&
		jxrPackGrayPlanar4Scalar(src[16:20], dst[4:8], offRound, high, scale)
}

// jxrPackRGBPlanar8Scalar 在纯三十二位安全范围内将同宏块相邻两微块共八像素执行YCoCg到RGB逆变换并写入三平面
// 入参: src 首微块分量零起始切片，分量一二位于偏移二百五十六与五百一十二处, d0, d1, d2 长度不少于八的目标切片, offRound 偏置与舍入之和, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGBPlanar8Scalar(src []int32, d0, d1, d2 []uint16, offRound, high int32, scale uint8) bool {
	return jxrPackRGBPlanar4Scalar(src[0:4], src[256:260], src[512:516], d0[0:4], d1[0:4], d2[0:4], offRound, high, scale) &&
		jxrPackRGBPlanar4Scalar(src[16:20], src[272:276], src[528:532], d0[4:8], d1[4:8], d2[4:8], offRound, high, scale)
}

// jxrPackCMYKPlanar8Scalar 在纯三十二位安全范围内将同宏块相邻两微块共八像素执行YUVK到CMYK逆变换并写入四平面
// 入参: src 首微块分量零起始切片，各分量间隔二百五十六, d0, d1, d2, d3 长度不少于八的目标切片, halfOff 半偏置, round 舍入量, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackCMYKPlanar8Scalar(src []int32, d0, d1, d2, d3 []uint16, halfOff, round, high int32, scale uint8) bool {
	return jxrPackCMYKPlanar4Scalar(src[0:4], src[256:260], src[512:516], src[768:772], d0[0:4], d1[0:4], d2[0:4], d3[0:4], halfOff, round, high, scale) &&
		jxrPackCMYKPlanar4Scalar(src[16:20], src[272:276], src[528:532], src[784:788], d0[4:8], d1[4:8], d2[4:8], d3[4:8], halfOff, round, high, scale)
}

// jxrPackGray4Scalar 在纯三十二位安全范围内将单个四像素微块打包为八位灰度字节
// 入参: src 长度不少于四的样本切片, dst 长度不少于四的目标字节切片, offRound 偏置与舍入之和, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackGray4Scalar(src []int32, dst []byte, offRound int32, scale uint8) bool {
	a0, a1, a2, a3 := src[0], src[1], src[2], src[3]
	if ((uint32(a0) + jxrSafePixelInt32Limit) | (uint32(a1) + jxrSafePixelInt32Limit) | (uint32(a2) + jxrSafePixelInt32Limit) | (uint32(a3) + jxrSafePixelInt32Limit)) >= jxrSafePixelInt32Limit<<1 {
		return false
	}
	dst[0] = byte(min(255, max(0, (a0+offRound)>>scale)))
	dst[1] = byte(min(255, max(0, (a1+offRound)>>scale)))
	dst[2] = byte(min(255, max(0, (a2+offRound)>>scale)))
	dst[3] = byte(min(255, max(0, (a3+offRound)>>scale)))
	return true
}

// jxrPackRGB4Scalar 在纯三十二位安全范围内将单个四像素微块执行YCoCg到RGB逆变换并交织写入八位不透明RGBA字节
// 入参: s0, s1, s2 长度不少于四的三分量样本切片, dst 长度不少于十六的目标字节切片, offRound 偏置与舍入之和, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGB4Scalar(s0, s1, s2 []int32, dst []byte, offRound int32, scale uint8) bool {
	var ov uint32
	for k := range 4 {
		ov |= (uint32(s0[k]) + jxrSafePixelInt32Limit) | (uint32(s1[k]) + jxrSafePixelInt32Limit) | (uint32(s2[k]) + jxrSafePixelInt32Limit)
	}
	if ov >= jxrSafePixelInt32Limit<<1 {
		return false
	}
	_ = dst[15]
	for k := range 4 {
		v0, v1, v2 := s0[k], s1[k], s2[k]
		t := -v1
		g := v0 - (t >> 1)
		r := t + g - ((v2 + 1) >> 1)
		b := v2 + r
		di := k * 4
		dst[di] = byte(min(255, max(0, (r+offRound)>>scale)))
		dst[di+1] = byte(min(255, max(0, (g+offRound)>>scale)))
		dst[di+2] = byte(min(255, max(0, (b+offRound)>>scale)))
		dst[di+3] = 0xff
	}
	return true
}

// jxrPackRGBA4Scalar 在纯三十二位安全范围内将单个四像素微块及透明度执行YCoCg到RGB逆变换并交织写入八位非预乘RGBA字节
// 入参: s0, s1, s2, a 长度不少于四的四分量样本切片, dst 长度不少于十六的目标字节切片, offRound 主平面偏置与舍入之和, aOffRound 透明度偏置与舍入之和, scale 主平面右移位数, aScale 透明度右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGBA4Scalar(s0, s1, s2, a []int32, dst []byte, offRound, aOffRound int32, scale, aScale uint8) bool {
	var ov uint32
	for k := range 4 {
		ov |= (uint32(s0[k]) + jxrSafePixelInt32Limit) | (uint32(s1[k]) + jxrSafePixelInt32Limit) | (uint32(s2[k]) + jxrSafePixelInt32Limit) | (uint32(a[k]) + jxrSafePixelInt32Limit)
	}
	if ov >= jxrSafePixelInt32Limit<<1 {
		return false
	}
	_ = dst[15]
	for k := range 4 {
		v0, v1, v2 := s0[k], s1[k], s2[k]
		t := -v1
		g := v0 - (t >> 1)
		r := t + g - ((v2 + 1) >> 1)
		b := v2 + r
		di := k * 4
		dst[di] = byte(min(255, max(0, (r+offRound)>>scale)))
		dst[di+1] = byte(min(255, max(0, (g+offRound)>>scale)))
		dst[di+2] = byte(min(255, max(0, (b+offRound)>>scale)))
		dst[di+3] = byte(min(255, max(0, (a[k]+aOffRound)>>aScale)))
	}
	return true
}

// jxrPackGray8Scalar 在纯三十二位安全范围内将同宏块相邻两微块共八像素打包为八位灰度字节
// 入参: src 首微块起始切片，次微块位于偏移十六处, dst 长度不少于八的目标字节切片, offRound 偏置与舍入之和, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackGray8Scalar(src []int32, dst []byte, offRound int32, scale uint8) bool {
	return jxrPackGray4Scalar(src[0:4], dst[0:4], offRound, scale) &&
		jxrPackGray4Scalar(src[16:20], dst[4:8], offRound, scale)
}

// jxrPackRGB8Scalar 在纯三十二位安全范围内将同宏块相邻两微块共八像素执行YCoCg到RGB逆变换并交织写入八位不透明RGBA字节
// 入参: src 首微块分量零起始切片，分量一二位于偏移二百五十六与五百一十二处, dst 长度不少于三十二的目标字节切片, offRound 偏置与舍入之和, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGB8Scalar(src []int32, dst []byte, offRound int32, scale uint8) bool {
	return jxrPackRGB4Scalar(src[0:4], src[256:260], src[512:516], dst[0:16], offRound, scale) &&
		jxrPackRGB4Scalar(src[16:20], src[272:276], src[528:532], dst[16:32], offRound, scale)
}

// jxrPackRGBA8Scalar 在纯三十二位安全范围内将同宏块相邻两微块共八像素及透明度执行YCoCg到RGB逆变换并交织写入八位非预乘RGBA字节
// 入参: src 主平面首微块分量零起始切片, alpha 透明度首微块起始切片, dst 长度不少于三十二的目标字节切片, offRound 主平面偏置与舍入之和, aOffRound 透明度偏置与舍入之和, scale 主平面右移位数, aScale 透明度右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGBA8Scalar(src, alpha []int32, dst []byte, offRound, aOffRound int32, scale, aScale uint8) bool {
	return jxrPackRGBA4Scalar(src[0:4], src[256:260], src[512:516], alpha[0:4], dst[0:16], offRound, aOffRound, scale, aScale) &&
		jxrPackRGBA4Scalar(src[16:20], src[272:276], src[528:532], alpha[16:20], dst[16:32], offRound, aOffRound, scale, aScale)
}

// jxrPackCMYK8NRGBA64Scalar 在纯三十二位安全范围内将同宏块相邻两微块共八像素执行YUVK到CMYK逆变换并写入大端十六位NRGBA64字节
// 入参: src 首微块分量零起始切片，各分量间隔二百五十六, dst 长度不少于六十四的目标字节切片, halfOff 半偏置, round 舍入量, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackCMYK8NRGBA64Scalar(src []int32, dst []byte, halfOff, round int32, scale uint8) bool {
	var ov uint32
	for _, base := range [2]int{0, 16} {
		for k := range 4 {
			i := base + k
			ov |= (uint32(src[i]) + jxrSafePixelInt32Limit) | (uint32(src[256+i]) + jxrSafePixelInt32Limit) | (uint32(src[512+i]) + jxrSafePixelInt32Limit) | (uint32(src[768+i]) + jxrSafePixelInt32Limit)
		}
	}
	if ov >= jxrSafePixelInt32Limit<<1 {
		return false
	}
	_ = dst[63]
	posOff, negOff := halfOff+round, round-halfOff
	outIdx := 0
	for _, base := range [2]int{0, 16} {
		for k := range 4 {
			i := base + k
			v0, v1, v2, v3 := src[i], src[256+i], src[512+i], src[768+i]
			kv := v3 + (v0 >> 1)
			mv := kv - v0 - (v1 >> 1)
			cv := v1 + mv + (v2 >> 1)
			yv := cv - v2
			c8 := uint32(min(255, max(0, (cv+posOff)>>scale)))
			m8 := uint32(min(255, max(0, (mv+posOff)>>scale)))
			y8 := uint32(min(255, max(0, (yv+posOff)>>scale)))
			k8 := uint32(min(255, max(0, (kv+negOff)>>scale)))
			wf := (255 - k8) * 257
			r16, g16, b16 := (255-c8)*wf/255, (255-m8)*wf/255, (255-y8)*wf/255
			dst[outIdx], dst[outIdx+1] = byte(r16>>8), byte(r16)
			dst[outIdx+2], dst[outIdx+3] = byte(g16>>8), byte(g16)
			dst[outIdx+4], dst[outIdx+5] = byte(b16>>8), byte(b16)
			dst[outIdx+6], dst[outIdx+7] = 0xff, 0xff
			outIdx += 8
		}
	}
	return true
}

// jxrPackRGB16NRGBA64Scalar 在纯三十二位安全范围内对同宏块相邻两微块共八像素执行YCoCg到RGB逆变换并写入大端十六位NRGBA64字节
// 入参: src 首微块分量零起始切片，各分量间隔二百五十六, dst 长度不少于六十四的目标字节切片, offRound 偏置与舍入之和, high 裁剪上限, scale 右移位数, scale8 是否按八位重复扩展至十六位
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGB16NRGBA64Scalar(src []int32, dst []byte, offRound, high int32, scale uint8, scale8 bool) bool {
	var ov uint32
	for _, base := range [2]int{0, 16} {
		for k := range 4 {
			i := base + k
			ov |= (uint32(src[i]) + jxrSafePixelInt32Limit) | (uint32(src[256+i]) + jxrSafePixelInt32Limit) | (uint32(src[512+i]) + jxrSafePixelInt32Limit)
		}
	}
	if ov >= jxrSafePixelInt32Limit<<1 {
		return false
	}
	_ = dst[63]
	outIdx := 0
	for _, base := range [2]int{0, 16} {
		for k := range 4 {
			i := base + k
			v0, v1, v2 := src[i], src[256+i], src[512+i]
			t := -v1
			g := v0 - (t >> 1)
			r := t + g - ((v2 + 1) >> 1)
			b := v2 + r
			rv := uint16(min(high, max(0, (r+offRound)>>scale)))
			gv := uint16(min(high, max(0, (g+offRound)>>scale)))
			bv := uint16(min(high, max(0, (b+offRound)>>scale)))
			if scale8 {
				rb, gb, bb := byte(rv), byte(gv), byte(bv)
				dst[outIdx], dst[outIdx+1], dst[outIdx+2], dst[outIdx+3], dst[outIdx+4], dst[outIdx+5], dst[outIdx+6], dst[outIdx+7] = rb, rb, gb, gb, bb, bb, 0xff, 0xff
			} else {
				dst[outIdx], dst[outIdx+1], dst[outIdx+2], dst[outIdx+3], dst[outIdx+4], dst[outIdx+5], dst[outIdx+6], dst[outIdx+7] = byte(rv>>8), byte(rv), byte(gv>>8), byte(gv), byte(bv>>8), byte(bv), 0xff, 0xff
			}
			outIdx += 8
		}
	}
	return true
}

// jxrUpsampleSafePairScalar 在纯三十二位安全范围内加载并水平上采样单个宏块行的十六像素亮度与色度
// 入参: args 行参数, mb 当前宏块序号, prevU, prevV 上一宏块末列色度, yOut, uOut, vOut 十六像素输出缓冲
// 返回: int32 本宏块末列U, int32 本宏块末列V, bool 全部参与样本处于安全范围内时为真
func jxrUpsampleSafePairScalar(args *jxrUpsampleRowArgs, mb int, prevU, prevV int32, yOut, uOut, vOut *[16]int32) (int32, int32, bool) {
	data, stride := args.data, args.stride
	yBase := args.yOff + mb*stride
	c0Base := args.c0Off + mb*stride
	c1Base := args.c1Off + mb*stride
	var ov uint32
	for grp := range 4 {
		o := yBase + grp*16
		y0, y1, y2, y3 := data[o], data[o+1], data[o+2], data[o+3]
		ov |= (uint32(y0) + jxrSafePixelInt32Limit) | (uint32(y1) + jxrSafePixelInt32Limit) | (uint32(y2) + jxrSafePixelInt32Limit) | (uint32(y3) + jxrSafePixelInt32Limit)
		yOut[grp*4], yOut[grp*4+1], yOut[grp*4+2], yOut[grp*4+3] = y0, y1, y2, y3
	}
	var uCur, vCur [8]int32
	if args.singleRow {
		for grp := range 2 {
			co := c0Base + grp*16
			for k := range 4 {
				u := data[co+256+k]
				v := data[co+512+k]
				ov |= (uint32(u) + jxrSafePixelInt32Limit) | (uint32(v) + jxrSafePixelInt32Limit)
				uCur[grp*4+k], vCur[grp*4+k] = u, v
			}
		}
	} else {
		vW0, vW1 := args.vW0, args.vW1
		for grp := range 2 {
			co0 := c0Base + grp*16
			co1 := c1Base + grp*16
			for k := range 4 {
				u0, u1 := data[co0+256+k], data[co1+256+k]
				v0, v1 := data[co0+512+k], data[co1+512+k]
				ov |= (uint32(u0) + jxrSafePixelInt32Limit) | (uint32(u1) + jxrSafePixelInt32Limit) | (uint32(v0) + jxrSafePixelInt32Limit) | (uint32(v1) + jxrSafePixelInt32Limit)
				uCur[grp*4+k] = (vW0*u0 + vW1*u1 + 4) >> 3
				vCur[grp*4+k] = (vW0*v0 + vW1*v1 + 4) >> 3
			}
		}
	}
	nextU, nextV := args.lastNextU, args.lastNextV
	if mb+1 < args.mbCount {
		nc0 := c0Base + stride
		if args.singleRow {
			nextU, nextV = data[nc0+256], data[nc0+512]
			ov |= (uint32(nextU) + jxrSafePixelInt32Limit) | (uint32(nextV) + jxrSafePixelInt32Limit)
		} else {
			nc1 := c1Base + stride
			nu0, nu1 := data[nc0+256], data[nc1+256]
			nv0, nv1 := data[nc0+512], data[nc1+512]
			ov |= (uint32(nu0) + jxrSafePixelInt32Limit) | (uint32(nu1) + jxrSafePixelInt32Limit) | (uint32(nv0) + jxrSafePixelInt32Limit) | (uint32(nv1) + jxrSafePixelInt32Limit)
			nextU = (args.vW0*nu0 + args.vW1*nu1 + 4) >> 3
			nextV = (args.vW0*nv0 + args.vW1*nv1 + 4) >> 3
		}
	}
	if ov >= jxrSafePixelInt32Limit<<1 {
		return 0, 0, false
	}
	wE0, wE1, wO0, wO1 := args.wEven0, args.wEven1, args.wOdd0, args.wOdd1
	pU, pV := prevU, prevV
	for k := range 8 {
		cU, cV := uCur[k], vCur[k]
		nU, nV := nextU, nextV
		if k < 7 {
			nU, nV = uCur[k+1], vCur[k+1]
		}
		uOut[k*2] = (wE0*cU + wE1*pU + 4) >> 3
		vOut[k*2] = (wE0*cV + wE1*pV + 4) >> 3
		uOut[k*2+1] = (wO0*cU + wO1*nU + 4) >> 3
		vOut[k*2+1] = (wO0*cV + wO1*nV + 4) >> 3
		pU, pV = cU, cV
	}
	return uCur[7], vCur[7], true
}

// jxrPackUpsampledRGB8RowScalar 标量融合执行子采样宏块行的色度上采样、YCoCg逆变换与不透明RGBA8打包
// 入参: args 子采样宏块行参数
// 返回: int 已安全完成的完整宏块数
func jxrPackUpsampledRGB8RowScalar(args *jxrUpsampleRowArgs) int {
	if args.mbCount <= 0 {
		return 0
	}
	prevU, prevV := args.prevU, args.prevV
	offRound, scale := args.offRound, args.scale
	dst := args.dst
	var yBuf, uBuf, vBuf [16]int32
	for mb := range args.mbCount {
		nextPrevU, nextPrevV, ok := jxrUpsampleSafePairScalar(args, mb, prevU, prevV, &yBuf, &uBuf, &vBuf)
		if !ok {
			return mb
		}
		out := dst[mb*64 : mb*64+64]
		for k := range 16 {
			t := -uBuf[k]
			g := yBuf[k] - (t >> 1)
			r := t + g - ((vBuf[k] + 1) >> 1)
			b := vBuf[k] + r
			di := k * 4
			out[di] = byte(min(255, max(0, (r+offRound)>>scale)))
			out[di+1] = byte(min(255, max(0, (g+offRound)>>scale)))
			out[di+2] = byte(min(255, max(0, (b+offRound)>>scale)))
			out[di+3] = 0xff
		}
		prevU, prevV = nextPrevU, nextPrevV
	}
	return args.mbCount
}

// jxrPackUpsampledRGBA8RowScalar 标量融合执行子采样宏块行的色度上采样、YCoCg逆变换与含透明度NRGBA8打包
// 入参: args 子采样宏块行参数
// 返回: int 已安全完成的完整宏块数
func jxrPackUpsampledRGBA8RowScalar(args *jxrUpsampleRowArgs) int {
	if args.mbCount <= 0 {
		return 0
	}
	prevU, prevV := args.prevU, args.prevV
	offRound, aOffRound, scale, aScale := args.offRound, args.aOffRound, args.scale, args.aScale
	aData, aOff, aStride, dst := args.aData, args.aOff, args.aStride, args.dst
	var yBuf, uBuf, vBuf, aBuf [16]int32
	for mb := range args.mbCount {
		var aOv uint32
		ab := aOff + mb*aStride
		for grp := range 4 {
			o := ab + grp*16
			a0, a1, a2, a3 := aData[o], aData[o+1], aData[o+2], aData[o+3]
			aOv |= (uint32(a0) + jxrSafePixelInt32Limit) | (uint32(a1) + jxrSafePixelInt32Limit) | (uint32(a2) + jxrSafePixelInt32Limit) | (uint32(a3) + jxrSafePixelInt32Limit)
			aBuf[grp*4], aBuf[grp*4+1], aBuf[grp*4+2], aBuf[grp*4+3] = a0, a1, a2, a3
		}
		if aOv >= jxrSafePixelInt32Limit<<1 {
			return mb
		}
		nextPrevU, nextPrevV, ok := jxrUpsampleSafePairScalar(args, mb, prevU, prevV, &yBuf, &uBuf, &vBuf)
		if !ok {
			return mb
		}
		out := dst[mb*64 : mb*64+64]
		for k := range 16 {
			t := -uBuf[k]
			g := yBuf[k] - (t >> 1)
			r := t + g - ((vBuf[k] + 1) >> 1)
			b := vBuf[k] + r
			di := k * 4
			out[di] = byte(min(255, max(0, (r+offRound)>>scale)))
			out[di+1] = byte(min(255, max(0, (g+offRound)>>scale)))
			out[di+2] = byte(min(255, max(0, (b+offRound)>>scale)))
			out[di+3] = byte(min(255, max(0, (aBuf[k]+aOffRound)>>aScale)))
		}
		prevU, prevV = nextPrevU, nextPrevV
	}
	return args.mbCount
}

// jxrPackUpsampledRGBPlanarRowScalar 标量融合执行子采样宏块行的色度上采样、YCoCg逆变换并写入三平面十六位切片
// 入参: args 子采样宏块行参数
// 返回: int 已安全完成的完整宏块数
func jxrPackUpsampledRGBPlanarRowScalar(args *jxrUpsampleRowArgs) int {
	if args.mbCount <= 0 {
		return 0
	}
	prevU, prevV := args.prevU, args.prevV
	offRound, high, scale := args.offRound, args.high, args.scale
	d0, d1, d2 := args.dst0, args.dst1, args.dst2
	var yBuf, uBuf, vBuf [16]int32
	for mb := range args.mbCount {
		nextPrevU, nextPrevV, ok := jxrUpsampleSafePairScalar(args, mb, prevU, prevV, &yBuf, &uBuf, &vBuf)
		if !ok {
			return mb
		}
		base := mb * 16
		o0, o1, o2 := d0[base:base+16], d1[base:base+16], d2[base:base+16]
		for k := range 16 {
			t := -uBuf[k]
			g := yBuf[k] - (t >> 1)
			r := t + g - ((vBuf[k] + 1) >> 1)
			b := vBuf[k] + r
			o0[k] = uint16(min(high, max(0, (r+offRound)>>scale)))
			o1[k] = uint16(min(high, max(0, (g+offRound)>>scale)))
			o2[k] = uint16(min(high, max(0, (b+offRound)>>scale)))
		}
		prevU, prevV = nextPrevU, nextPrevV
	}
	return args.mbCount
}

// jxrPackUpsampledRGBNRGBA64RowScalar 标量融合执行子采样宏块行的色度上采样、YCoCg逆变换与大端NRGBA64打包
// 入参: args 子采样宏块行参数
// 返回: int 已安全完成的完整宏块数
func jxrPackUpsampledRGBNRGBA64RowScalar(args *jxrUpsampleRowArgs) int {
	if args.mbCount <= 0 {
		return 0
	}
	prevU, prevV := args.prevU, args.prevV
	offRound, high, scale, scale8 := args.offRound, args.high, args.scale, args.scale8
	dst := args.dst
	var yBuf, uBuf, vBuf [16]int32
	for mb := range args.mbCount {
		nextPrevU, nextPrevV, ok := jxrUpsampleSafePairScalar(args, mb, prevU, prevV, &yBuf, &uBuf, &vBuf)
		if !ok {
			return mb
		}
		out := dst[mb*128 : mb*128+128]
		for k := range 16 {
			t := -uBuf[k]
			g := yBuf[k] - (t >> 1)
			r := t + g - ((vBuf[k] + 1) >> 1)
			b := vBuf[k] + r
			rv := uint16(min(high, max(0, (r+offRound)>>scale)))
			gv := uint16(min(high, max(0, (g+offRound)>>scale)))
			bv := uint16(min(high, max(0, (b+offRound)>>scale)))
			di := k * 8
			if scale8 {
				rb, gb, bb := byte(rv), byte(gv), byte(bv)
				out[di], out[di+1], out[di+2], out[di+3], out[di+4], out[di+5], out[di+6], out[di+7] = rb, rb, gb, gb, bb, bb, 0xff, 0xff
			} else {
				out[di], out[di+1], out[di+2], out[di+3], out[di+4], out[di+5], out[di+6], out[di+7] = byte(rv>>8), byte(rv), byte(gv>>8), byte(gv), byte(bv>>8), byte(bv), 0xff, 0xff
			}
		}
		prevU, prevV = nextPrevU, nextPrevV
	}
	return args.mbCount
}

// jxrBuildUpsampleRowParams 校验切片边界并构造传给汇编内核的子采样融合行参数
// 入参: args Go切片参数, mode 输出模式常量（0为RGBA8，1为NRGBA8，2为Planar16，3为NRGBA64）
// 返回: jxrUpsampleRowParams 汇编只读参数, bool 是否满足全部内存边界条件
func jxrBuildUpsampleRowParams(args *jxrUpsampleRowArgs, mode int) (jxrUpsampleRowParams, bool) {
	var p jxrUpsampleRowParams
	n := args.mbCount
	if n <= 0 || args.stride < 768 || args.yOff < 0 || args.c0Off < 0 || (!args.singleRow && args.c1Off < 0) {
		return p, false
	}
	last := (n - 1) * args.stride
	yMax := args.yOff + last + 51
	c0Max := args.c0Off + last + 531
	if yMax >= len(args.data) || c0Max >= len(args.data) {
		return p, false
	}
	c1Ptr := &args.data[args.c0Off]
	if !args.singleRow {
		c1Max := args.c1Off + last + 531
		if c1Max >= len(args.data) {
			return p, false
		}
		c1Ptr = &args.data[args.c1Off]
	}
	var flags uint32
	if args.singleRow {
		flags |= 1
	}
	if args.scale8 {
		flags |= 2
	}
	p = jxrUpsampleRowParams{
		yBase:       &args.data[args.yOff],
		c0Base:      &args.data[args.c0Off],
		c1Base:      c1Ptr,
		strideBytes: int64(args.stride) * 4,
		mbCount:     int64(n),
		vW0:         args.vW0,
		vW1:         args.vW1,
		wEven0:      args.wEven0,
		wEven1:      args.wEven1,
		wOdd0:       args.wOdd0,
		wOdd1:       args.wOdd1,
		prevU:       args.prevU,
		prevV:       args.prevV,
		lastNextU:   args.lastNextU,
		lastNextV:   args.lastNextV,
		offRound:    args.offRound,
		aOffRound:   args.aOffRound,
		high:        args.high,
		scale:       uint32(args.scale),
		aScale:      uint32(args.aScale),
		flags:       flags,
	}
	switch mode {
	case 0:
		if len(args.dst) < n*64 {
			return p, false
		}
		p.dst = &args.dst[0]
	case 1:
		if len(args.dst) < n*64 || args.aOff < 0 || args.aStride < 256 || args.aOff+(n-1)*args.aStride+51 >= len(args.aData) {
			return p, false
		}
		p.dst = &args.dst[0]
		p.aBase = &args.aData[args.aOff]
		p.aStrideBytes = int64(args.aStride) * 4
	case 2:
		if len(args.dst0) < n*16 || len(args.dst1) < n*16 || len(args.dst2) < n*16 {
			return p, false
		}
		p.dst0, p.dst1, p.dst2 = &args.dst0[0], &args.dst1[0], &args.dst2[0]
	case 3:
		if len(args.dst) < n*128 {
			return p, false
		}
		p.dst = &args.dst[0]
	default:
		return p, false
	}
	return p, true
}

// jxrICCFast8LinearRowScalar 使用纯Go标量预乘列矩阵将整行八位RGB转换为线性scRGB浮点切片
// 入参: f 预乘列查找表指针, r0, g0, b0 源三通道切片, a0 可选透明度切片, step 像素步长, width 行宽, dst 目标线性浮点切片
func jxrICCFast8LinearRowScalar(f *jxrICCMatrixFast8, r0, g0, b0, a0 []uint16, step, width int, dst []float64) {
	rCol, gCol, bCol := &f.rCol, &f.gCol, &f.bCol
	if step == 1 {
		if a0 == nil {
			for x := range width {
				rc, gc, bc := &rCol[byte(r0[x])], &gCol[byte(g0[x])], &bCol[byte(b0[x])]
				di := x * 4
				dst[di] = (rc[0] + gc[0]) + bc[0]
				dst[di+1] = (rc[1] + gc[1]) + bc[1]
				dst[di+2] = (rc[2] + gc[2]) + bc[2]
				dst[di+3] = 1
			}
			return
		}
		for x := range width {
			rc, gc, bc := &rCol[byte(r0[x])], &gCol[byte(g0[x])], &bCol[byte(b0[x])]
			di := x * 4
			dst[di] = (rc[0] + gc[0]) + bc[0]
			dst[di+1] = (rc[1] + gc[1]) + bc[1]
			dst[di+2] = (rc[2] + gc[2]) + bc[2]
			dst[di+3] = jxrByteToFloat64[byte(a0[x])]
		}
		return
	}
	if a0 == nil {
		for x, si := 0, 0; x < width; x, si = x+1, si+step {
			rc, gc, bc := &rCol[byte(r0[si])], &gCol[byte(g0[si])], &bCol[byte(b0[si])]
			di := x * 4
			dst[di] = (rc[0] + gc[0]) + bc[0]
			dst[di+1] = (rc[1] + gc[1]) + bc[1]
			dst[di+2] = (rc[2] + gc[2]) + bc[2]
			dst[di+3] = 1
		}
		return
	}
	for x, si := 0, 0; x < width; x, si = x+1, si+step {
		rc, gc, bc := &rCol[byte(r0[si])], &gCol[byte(g0[si])], &bCol[byte(b0[si])]
		di := x * 4
		dst[di] = (rc[0] + gc[0]) + bc[0]
		dst[di+1] = (rc[1] + gc[1]) + bc[1]
		dst[di+2] = (rc[2] + gc[2]) + bc[2]
		dst[di+3] = jxrByteToFloat64[byte(a0[si])]
	}
}

// jxrICCFast8NRGBA8RowScalar 使用纯Go标量预乘列矩阵将整行八位RGB转换为八位非预乘NRGBA字节
// 入参: f 预乘列查找表指针, r0, g0, b0 源三通道切片, a0 可选透明度切片, step 像素步长, width 行宽, dst 目标八位RGBA字节切片
func jxrICCFast8NRGBA8RowScalar(f *jxrICCMatrixFast8, r0, g0, b0, a0 []uint16, step, width int, dst []byte) {
	rCol, gCol, bCol := &f.rCol, &f.gCol, &f.bCol
	if step == 1 {
		if a0 == nil {
			for x := range width {
				rc, gc, bc := &rCol[byte(r0[x])], &gCol[byte(g0[x])], &bCol[byte(b0[x])]
				di := x * 4
				dst[di] = srgbEncodeLinear8((rc[0] + gc[0]) + bc[0])
				dst[di+1] = srgbEncodeLinear8((rc[1] + gc[1]) + bc[1])
				dst[di+2] = srgbEncodeLinear8((rc[2] + gc[2]) + bc[2])
				dst[di+3] = 0xff
			}
			return
		}
		for x := range width {
			rc, gc, bc := &rCol[byte(r0[x])], &gCol[byte(g0[x])], &bCol[byte(b0[x])]
			di := x * 4
			dst[di] = srgbEncodeLinear8((rc[0] + gc[0]) + bc[0])
			dst[di+1] = srgbEncodeLinear8((rc[1] + gc[1]) + bc[1])
			dst[di+2] = srgbEncodeLinear8((rc[2] + gc[2]) + bc[2])
			dst[di+3] = byte(a0[x])
		}
		return
	}
	if a0 == nil {
		for x, si := 0, 0; x < width; x, si = x+1, si+step {
			rc, gc, bc := &rCol[byte(r0[si])], &gCol[byte(g0[si])], &bCol[byte(b0[si])]
			di := x * 4
			dst[di] = srgbEncodeLinear8((rc[0] + gc[0]) + bc[0])
			dst[di+1] = srgbEncodeLinear8((rc[1] + gc[1]) + bc[1])
			dst[di+2] = srgbEncodeLinear8((rc[2] + gc[2]) + bc[2])
			dst[di+3] = 0xff
		}
		return
	}
	for x, si := 0, 0; x < width; x, si = x+1, si+step {
		rc, gc, bc := &rCol[byte(r0[si])], &gCol[byte(g0[si])], &bCol[byte(b0[si])]
		di := x * 4
		dst[di] = srgbEncodeLinear8((rc[0] + gc[0]) + bc[0])
		dst[di+1] = srgbEncodeLinear8((rc[1] + gc[1]) + bc[1])
		dst[di+2] = srgbEncodeLinear8((rc[2] + gc[2]) + bc[2])
		dst[di+3] = byte(a0[si])
	}
}

// jxrICCFast8NRGBA64RowScalar 使用纯Go标量预乘列矩阵将整行八位RGB转换为大端十六位NRGBA64字节
// 入参: f 预乘列查找表指针, r0, g0, b0 源三通道切片, a0 可选透明度切片, step 像素步长, width 行宽, dst 目标十六位大端RGBA字节切片
func jxrICCFast8NRGBA64RowScalar(f *jxrICCMatrixFast8, r0, g0, b0, a0 []uint16, step, width int, dst []byte) {
	rCol, gCol, bCol := &f.rCol, &f.gCol, &f.bCol
	if step == 1 {
		if a0 == nil {
			for x := range width {
				rc, gc, bc := &rCol[byte(r0[x])], &gCol[byte(g0[x])], &bCol[byte(b0[x])]
				rv := uint64(displayLinearWord((rc[0] + gc[0]) + bc[0]))
				gv := uint64(displayLinearWord((rc[1] + gc[1]) + bc[1]))
				bv := uint64(displayLinearWord((rc[2] + gc[2]) + bc[2]))
				binary.BigEndian.PutUint64(dst[x*8:], rv<<48|gv<<32|bv<<16|0xffff)
			}
			return
		}
		for x := range width {
			rc, gc, bc := &rCol[byte(r0[x])], &gCol[byte(g0[x])], &bCol[byte(b0[x])]
			rv := uint64(displayLinearWord((rc[0] + gc[0]) + bc[0]))
			gv := uint64(displayLinearWord((rc[1] + gc[1]) + bc[1]))
			bv := uint64(displayLinearWord((rc[2] + gc[2]) + bc[2]))
			av := uint64(byte(a0[x])) * 0x0101
			binary.BigEndian.PutUint64(dst[x*8:], rv<<48|gv<<32|bv<<16|av)
		}
		return
	}
	if a0 == nil {
		for x, si := 0, 0; x < width; x, si = x+1, si+step {
			rc, gc, bc := &rCol[byte(r0[si])], &gCol[byte(g0[si])], &bCol[byte(b0[si])]
			rv := uint64(displayLinearWord((rc[0] + gc[0]) + bc[0]))
			gv := uint64(displayLinearWord((rc[1] + gc[1]) + bc[1]))
			bv := uint64(displayLinearWord((rc[2] + gc[2]) + bc[2]))
			binary.BigEndian.PutUint64(dst[x*8:], rv<<48|gv<<32|bv<<16|0xffff)
		}
		return
	}
	for x, si := 0, 0; x < width; x, si = x+1, si+step {
		rc, gc, bc := &rCol[byte(r0[si])], &gCol[byte(g0[si])], &bCol[byte(b0[si])]
		rv := uint64(displayLinearWord((rc[0] + gc[0]) + bc[0]))
		gv := uint64(displayLinearWord((rc[1] + gc[1]) + bc[1]))
		bv := uint64(displayLinearWord((rc[2] + gc[2]) + bc[2]))
		av := uint64(byte(a0[si])) * 0x0101
		binary.BigEndian.PutUint64(dst[x*8:], rv<<48|gv<<32|bv<<16|av)
	}
}

// jxrMat3RowF64Scalar 使用纯Go标量双精度原地执行三通道3x3矩阵乘
// 入参: x, y, z 待原地变换的三通道双精度切片, mat 三阶行优先变换矩阵指针, n 元素数量
func jxrMat3RowF64Scalar(x, y, z []float64, mat *[3][3]float64, n int) {
	if n <= 0 {
		return
	}
	_ = x[n-1]
	_ = y[n-1]
	_ = z[n-1]
	m00, m01, m02 := mat[0][0], mat[0][1], mat[0][2]
	m10, m11, m12 := mat[1][0], mat[1][1], mat[1][2]
	m20, m21, m22 := mat[2][0], mat[2][1], mat[2][2]
	for i := range n {
		vx, vy, vz := x[i], y[i], z[i]
		x[i] = (float64(m00*vx) + float64(m01*vy)) + float64(m02*vz)
		y[i] = (float64(m10*vx) + float64(m11*vy)) + float64(m12*vz)
		z[i] = (float64(m20*vx) + float64(m21*vy)) + float64(m22*vz)
	}
}

// jxrEvalCLUT3DRowScalar 使用纯Go标量对三维整数ICC查找表执行整行四面体插值
// 入参: grid 已校验三维整数网格指针, in0, in1, in2 输入三通道切片, out0, out1, out2 输出三通道切片, n 像素数量
func jxrEvalCLUT3DRowScalar(grid *jxrICCGrid, in0, in1, in2, out0, out1, out2 []float64, n int) {
	if n <= 0 {
		return
	}
	var in [3]float64
	var res [3]float64
	for i := range n {
		in[0], in[1], in[2] = in0[i], in1[i], in2[i]
		grid.value(in[:], res[:])
		out0[i], out1[i], out2[i] = res[0], res[1], res[2]
	}
}

// jxrEvalCLUT4DRowScalar 使用纯Go标量对四维整数ICC查找表执行整行轴零线性加三轴四面体插值
// 入参: grid 已校验四维整数网格指针, in0, in1, in2, in3 输入四通道切片, out0, out1, out2 输出三通道切片, n 像素数量
func jxrEvalCLUT4DRowScalar(grid *jxrICCGrid, in0, in1, in2, in3, out0, out1, out2 []float64, n int) {
	if n <= 0 {
		return
	}
	var in [4]float64
	var res [3]float64
	for i := range n {
		in[0], in[1], in[2], in[3] = in0[i], in1[i], in2[i], in3[i]
		grid.value(in[:], res[:])
		out0[i], out1[i], out2[i] = res[0], res[1], res[2]
	}
}

// jxrFloat32ScaleInt32 对三十二位有符号样本执行无溢出右移三舍入缩放
// 入参: v 输入样本值, scaled 非零时执行缩放
// 返回: int32 缩放后的三十二位值
func jxrFloat32ScaleInt32(v int32, scaled uint32) int32 {
	if scaled == 0 {
		return v
	}
	return (v >> 3) + (((v & 7) + 3) >> 3)
}

// jxrFloat32AssembleNormalScalar 对常规非次正规非溢出单样本执行无分支三十二位浮点位组装，遇次正规、饱和溢出或最小负值返回假
// 入参: v 输入整数样本, mantissa 尾数位数, fracShift 二十三减尾数, unitM1 单位减一掩码, biasA 高区偏置, biasB 低区指数增量, biasBSh 移位后低区增量, scaled 是否缩放
// 返回: uint32 单精度浮点位模式, bool 是否命中常规路径
func jxrFloat32AssembleNormalScalar(v int32, mantissa, fracShift uint32, unitM1, biasA, biasB, biasBSh int32, scaled uint32) (uint32, bool) {
	v = jxrFloat32ScaleInt32(v, scaled)
	if v == -1<<31 {
		return 0, false
	}
	if v == 0 {
		return 0, true
	}
	sign := uint32(v) & 0x80000000
	absV := v
	if absV < 0 {
		absV = -absV
	}
	var exp int32
	var res uint32
	if absV > unitM1 {
		exp = int32(uint32(absV)>>mantissa) + biasA
		res = uint32(exp)<<23 | (uint32(absV&unitM1) << fracShift)
	} else {
		fBits := math.Float32bits(float32(absV))
		exp = int32(fBits>>23) + biasB
		res = uint32(int32(fBits) + biasBSh)
	}
	if exp < 1 || exp > 255 {
		return 0, false
	}
	return sign | res, true
}

// jxrYCoCgInverseInt32Checked 执行纯三十二位精确溢出检测的YCoCg逆变换，任一中间值溢出返回假
// 入参: v0, v1, v2 输入YCoCg三通道整数值
// 返回: int32 R值, int32 G值, int32 B值, bool 无溢出时为真
func jxrYCoCgInverseInt32Checked(v0, v1, v2 int32) (int32, int32, int32, bool) {
	if v1 == -1<<31 {
		return 0, 0, 0, false
	}
	t := -v1
	th := t >> 1
	g := v0 - th
	ov := (v0 ^ th) & (v0 ^ g)
	tg := t + g
	ov |= (t ^ tg) & (g ^ tg)
	v2h := (v2 >> 1) + (v2 & 1)
	r := tg - v2h
	ov |= (tg ^ v2h) & (tg ^ r)
	b := v2 + r
	ov |= (v2 ^ b) & (r ^ b)
	if ov < 0 {
		return 0, 0, 0, false
	}
	return r, g, b, true
}

// jxrPackFloat32Gray8Scalar 使用标量核将同宏块相邻两微块共八像素常规灰度样本组装为单精度浮点位模式
// 入参: src 首微块起始切片, dst 目标八元素浮点位切片, p 只读位域常量表
// 返回: bool 全部八像素均命中常规路径并写出时为真
func jxrPackFloat32Gray8Scalar(src []int32, dst []uint32, p *jxrFloat32PackParams) bool {
	var tmp [8]uint32
	for k := range 4 {
		b0, ok0 := jxrFloat32AssembleNormalScalar(src[k], p.mantissa, p.fracShift, p.unitM1, p.biasA, p.biasB, p.biasBSh, p.scaled)
		b1, ok1 := jxrFloat32AssembleNormalScalar(src[16+k], p.mantissa, p.fracShift, p.unitM1, p.biasA, p.biasB, p.biasBSh, p.scaled)
		if !ok0 || !ok1 {
			return false
		}
		tmp[k], tmp[4+k] = b0, b1
	}
	copy(dst[:8], tmp[:])
	return true
}

// jxrPackFloat32GrayA8Scalar 使用标量核将同宏块相邻两微块共八像素灰度与透明度单趟交织组装为单精度浮点位模式
// 入参: src 主平面首微块起始切片, alpha 透明度首微块起始切片, dst 目标十六元素交织切片, p 只读位域常量表
// 返回: bool 全部八像素均命中常规路径并写出时为真
func jxrPackFloat32GrayA8Scalar(src, alpha []int32, dst []uint32, p *jxrFloat32PackParams) bool {
	var tmp [16]uint32
	for k := range 4 {
		g0, ok0 := jxrFloat32AssembleNormalScalar(src[k], p.mantissa, p.fracShift, p.unitM1, p.biasA, p.biasB, p.biasBSh, p.scaled)
		a0, ok1 := jxrFloat32AssembleNormalScalar(alpha[k], p.aMantissa, p.aFracSh, p.aUnitM1, p.aBiasA, p.aBiasB, p.aBiasBSh, p.aScaled)
		g1, ok2 := jxrFloat32AssembleNormalScalar(src[16+k], p.mantissa, p.fracShift, p.unitM1, p.biasA, p.biasB, p.biasBSh, p.scaled)
		a1, ok3 := jxrFloat32AssembleNormalScalar(alpha[16+k], p.aMantissa, p.aFracSh, p.aUnitM1, p.aBiasA, p.aBiasB, p.aBiasBSh, p.aScaled)
		if !ok0 || !ok1 || !ok2 || !ok3 {
			return false
		}
		tmp[k*2], tmp[k*2+1] = g0, a0
		tmp[(4+k)*2], tmp[(4+k)*2+1] = g1, a1
	}
	copy(dst[:16], tmp[:])
	return true
}

// jxrPackFloat32RGB8Scalar 使用标量核将同宏块相邻两微块共八像素YCoCg执行逆变换并交织组装为RGB单精度浮点位模式
// 入参: src 首微块分量零起始切片, dst 目标二十四元素交织切片, p 只读位域常量表
// 返回: bool 全部八像素均命中常规路径并写出时为真
func jxrPackFloat32RGB8Scalar(src []int32, dst []uint32, p *jxrFloat32PackParams) bool {
	var tmp [24]uint32
	for b := range 2 {
		base := b * 16
		for k := range 4 {
			r, g, bv, ok := jxrYCoCgInverseInt32Checked(src[base+k], src[256+base+k], src[512+base+k])
			if !ok {
				return false
			}
			rb, ok0 := jxrFloat32AssembleNormalScalar(r, p.mantissa, p.fracShift, p.unitM1, p.biasA, p.biasB, p.biasBSh, p.scaled)
			gb, ok1 := jxrFloat32AssembleNormalScalar(g, p.mantissa, p.fracShift, p.unitM1, p.biasA, p.biasB, p.biasBSh, p.scaled)
			bb, ok2 := jxrFloat32AssembleNormalScalar(bv, p.mantissa, p.fracShift, p.unitM1, p.biasA, p.biasB, p.biasBSh, p.scaled)
			if !ok0 || !ok1 || !ok2 {
				return false
			}
			o := (b*4 + k) * 3
			tmp[o], tmp[o+1], tmp[o+2] = rb, gb, bb
		}
	}
	copy(dst[:24], tmp[:])
	return true
}

// jxrPackFloat32RGBA8Scalar 使用标量核将同宏块相邻两微块共八像素YCoCg与透明度单趟交织组装为RGBA单精度浮点位模式
// 入参: src 主平面首微块分量零起始切片, alpha 透明度首微块起始切片, dst 目标三十二元素交织切片, p 只读位域常量表
// 返回: bool 全部八像素均命中常规路径并写出时为真
func jxrPackFloat32RGBA8Scalar(src, alpha []int32, dst []uint32, p *jxrFloat32PackParams) bool {
	var tmp [32]uint32
	for b := range 2 {
		base := b * 16
		for k := range 4 {
			r, g, bv, ok := jxrYCoCgInverseInt32Checked(src[base+k], src[256+base+k], src[512+base+k])
			if !ok {
				return false
			}
			rb, ok0 := jxrFloat32AssembleNormalScalar(r, p.mantissa, p.fracShift, p.unitM1, p.biasA, p.biasB, p.biasBSh, p.scaled)
			gb, ok1 := jxrFloat32AssembleNormalScalar(g, p.mantissa, p.fracShift, p.unitM1, p.biasA, p.biasB, p.biasBSh, p.scaled)
			bb, ok2 := jxrFloat32AssembleNormalScalar(bv, p.mantissa, p.fracShift, p.unitM1, p.biasA, p.biasB, p.biasBSh, p.scaled)
			ab, ok3 := jxrFloat32AssembleNormalScalar(alpha[base+k], p.aMantissa, p.aFracSh, p.aUnitM1, p.aBiasA, p.aBiasB, p.aBiasBSh, p.aScaled)
			if !ok0 || !ok1 || !ok2 || !ok3 {
				return false
			}
			o := (b*4 + k) * 4
			tmp[o], tmp[o+1], tmp[o+2], tmp[o+3] = rb, gb, bb, ab
		}
	}
	copy(dst[:32], tmp[:])
	return true
}

// jxrPackFloat32PlanarRGB8Scalar 使用标量核将同宏块相邻两微块共八像素YCoCg执行逆变换并分平面组装为RGB单精度浮点位模式
// 入参: src 首微块分量零起始切片, d0, d1, d2 三个目标八元素浮点位切片, p 只读位域常量表
// 返回: bool 全部八像素均命中常规路径并写出时为真
func jxrPackFloat32PlanarRGB8Scalar(src []int32, d0, d1, d2 []uint32, p *jxrFloat32PackParams) bool {
	var t0, t1, t2 [8]uint32
	for b := range 2 {
		base := b * 16
		for k := range 4 {
			r, g, bv, ok := jxrYCoCgInverseInt32Checked(src[base+k], src[256+base+k], src[512+base+k])
			if !ok {
				return false
			}
			rb, ok0 := jxrFloat32AssembleNormalScalar(r, p.mantissa, p.fracShift, p.unitM1, p.biasA, p.biasB, p.biasBSh, p.scaled)
			gb, ok1 := jxrFloat32AssembleNormalScalar(g, p.mantissa, p.fracShift, p.unitM1, p.biasA, p.biasB, p.biasBSh, p.scaled)
			bb, ok2 := jxrFloat32AssembleNormalScalar(bv, p.mantissa, p.fracShift, p.unitM1, p.biasA, p.biasB, p.biasBSh, p.scaled)
			if !ok0 || !ok1 || !ok2 {
				return false
			}
			idx := b*4 + k
			t0[idx], t1[idx], t2[idx] = rb, gb, bb
		}
	}
	copy(d0[:8], t0[:])
	copy(d1[:8], t1[:])
	copy(d2[:8], t2[:])
	return true
}

// jxrDisplayFloat32ToWord8Scalar 使用标量路径将八个单精度浮点位模式转换为十六位显示样本，仅在常规开区间且非模糊带返回真
// 入参: bits 八元素单精度浮点位切片, dst 目标八元素十六位显示切片, linear 是否执行线性到sRGB转换
// 返回: bool 全部八像素均由快速查表路径完成时为真
func jxrDisplayFloat32ToWord8Scalar(bits []uint32, dst []uint16, linear bool) bool {
	for i := range 8 {
		dst[i] = displayFloat32Word(bits[i], linear)
	}
	return true
}

// jxrFloat16AssembleInt32 将三十二位有符号样本按标准半精度映射组装为十六位浮点位模式
// 入参: v 输入整数样本, scaled 是否执行右移三缩放
// 返回: uint16 半精度浮点位模式
func jxrFloat16AssembleInt32(v int32, scaled bool) uint16 {
	if scaled {
		v = (v >> 3) + (((v & 7) + 3) >> 3)
	}
	sign := uint32(v>>16) & 0x8000
	var mag uint32
	if v < 0 {
		mag = uint32(-v)
	} else {
		mag = uint32(v)
	}
	if mag > 32767 {
		mag = 32767
	}
	return uint16(sign | mag)
}

// jxrPackFloat16Gray8Scalar 使用标量核将同宏块相邻两微块共八像素灰度样本组装为半精度浮点位模式
// 入参: src 首微块起始切片, dst 目标八元素十六位切片, scaled 是否缩放
// 返回: bool 完成写出时为真
func jxrPackFloat16Gray8Scalar(src []int32, dst []uint16, scaled bool) bool {
	for k := range 4 {
		dst[k] = jxrFloat16AssembleInt32(src[k], scaled)
		dst[4+k] = jxrFloat16AssembleInt32(src[16+k], scaled)
	}
	return true
}

// jxrPackFloat16GrayA8Scalar 使用标量核将同宏块相邻两微块共八像素灰度与透明度单趟交织组装为半精度浮点位模式
// 入参: src 主平面首微块起始切片, alpha 透明度首微块起始切片, dst 目标十六元素交织切片, scaled 主平面是否缩放, aScaled 透明度是否缩放
// 返回: bool 完成写出时为真
func jxrPackFloat16GrayA8Scalar(src, alpha []int32, dst []uint16, scaled, aScaled bool) bool {
	for k := range 4 {
		dst[k*2] = jxrFloat16AssembleInt32(src[k], scaled)
		dst[k*2+1] = jxrFloat16AssembleInt32(alpha[k], aScaled)
		dst[(4+k)*2] = jxrFloat16AssembleInt32(src[16+k], scaled)
		dst[(4+k)*2+1] = jxrFloat16AssembleInt32(alpha[16+k], aScaled)
	}
	return true
}

// jxrPackFloat16RGB8Scalar 使用标量核将同宏块相邻两微块共八像素YCoCg逆变换并交织组装为RGB半精度浮点位模式
// 入参: src 首微块分量零起始切片, dst 目标二十四元素交织切片, scaled 是否缩放
// 返回: bool 全部八像素无溢出并写出时为真
func jxrPackFloat16RGB8Scalar(src []int32, dst []uint16, scaled bool) bool {
	var tmp [24]uint16
	for b := range 2 {
		base := b * 16
		for k := range 4 {
			r, g, bv, ok := jxrYCoCgInverseInt32Checked(src[base+k], src[256+base+k], src[512+base+k])
			if !ok {
				return false
			}
			o := (b*4 + k) * 3
			tmp[o] = jxrFloat16AssembleInt32(r, scaled)
			tmp[o+1] = jxrFloat16AssembleInt32(g, scaled)
			tmp[o+2] = jxrFloat16AssembleInt32(bv, scaled)
		}
	}
	copy(dst[:24], tmp[:])
	return true
}

// jxrPackFloat16RGBA8Scalar 使用标量核将同宏块相邻两微块共八像素YCoCg与透明度单趟交织组装为RGBA半精度浮点位模式
// 入参: src 主平面首微块分量零起始切片, alpha 透明度首微块起始切片, dst 目标三十二元素交织切片, scaled 主平面是否缩放, aScaled 透明度是否缩放
// 返回: bool 全部八像素无溢出并写出时为真
func jxrPackFloat16RGBA8Scalar(src, alpha []int32, dst []uint16, scaled, aScaled bool) bool {
	var tmp [32]uint16
	for b := range 2 {
		base := b * 16
		for k := range 4 {
			r, g, bv, ok := jxrYCoCgInverseInt32Checked(src[base+k], src[256+base+k], src[512+base+k])
			if !ok {
				return false
			}
			o := (b*4 + k) * 4
			tmp[o] = jxrFloat16AssembleInt32(r, scaled)
			tmp[o+1] = jxrFloat16AssembleInt32(g, scaled)
			tmp[o+2] = jxrFloat16AssembleInt32(bv, scaled)
			tmp[o+3] = jxrFloat16AssembleInt32(alpha[base+k], aScaled)
		}
	}
	copy(dst[:32], tmp[:])
	return true
}

// jxrPackFloat16PlanarRGB8Scalar 使用标量核将同宏块相邻两微块共八像素YCoCg逆变换并分平面组装为RGB半精度浮点位模式
// 入参: src 首微块分量零起始切片, d0, d1, d2 三个目标八元素十六位切片, scaled 是否缩放
// 返回: bool 全部八像素无溢出并写出时为真
func jxrPackFloat16PlanarRGB8Scalar(src []int32, d0, d1, d2 []uint16, scaled bool) bool {
	var t0, t1, t2 [8]uint16
	for b := range 2 {
		base := b * 16
		for k := range 4 {
			r, g, bv, ok := jxrYCoCgInverseInt32Checked(src[base+k], src[256+base+k], src[512+base+k])
			if !ok {
				return false
			}
			idx := b*4 + k
			t0[idx] = jxrFloat16AssembleInt32(r, scaled)
			t1[idx] = jxrFloat16AssembleInt32(g, scaled)
			t2[idx] = jxrFloat16AssembleInt32(bv, scaled)
		}
	}
	copy(d0[:8], t0[:])
	copy(d1[:8], t1[:])
	copy(d2[:8], t2[:])
	return true
}

// jxrPackGrayAInterleaved8Scalar 使用标量核将同宏块相邻两微块共八像素灰度与透明度单趟交织打包为十六位无符号切片
// 入参: src 主平面首微块起始切片, alpha 透明度首微块起始切片, dst 目标十六元素切片, offRound 主偏置舍入, aOffRound 透明偏置舍入, high 主上限, aHigh 透明上限, scale 主移位, aScale 透明移位
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackGrayAInterleaved8Scalar(src, alpha []int32, dst []uint16, offRound, aOffRound, high, aHigh int32, scale, aScale uint8) bool {
	var acc uint32
	for b := range 2 {
		s, a := src[b*16:b*16+4], alpha[b*16:b*16+4]
		acc |= (uint32(s[0]) + jxrSafePixelInt32Limit) | (uint32(s[1]) + jxrSafePixelInt32Limit) | (uint32(s[2]) + jxrSafePixelInt32Limit) | (uint32(s[3]) + jxrSafePixelInt32Limit) |
			(uint32(a[0]) + jxrSafePixelInt32Limit) | (uint32(a[1]) + jxrSafePixelInt32Limit) | (uint32(a[2]) + jxrSafePixelInt32Limit) | (uint32(a[3]) + jxrSafePixelInt32Limit)
	}
	if acc >= jxrSafePixelInt32Limit<<1 {
		return false
	}
	for b := range 2 {
		s, a := src[b*16:b*16+4], alpha[b*16:b*16+4]
		for k := range 4 {
			o := (b*4 + k) * 2
			dst[o] = uint16(min(high, max(0, (s[k]+offRound)>>scale)))
			dst[o+1] = uint16(min(aHigh, max(0, (a[k]+aOffRound)>>aScale)))
		}
	}
	return true
}

// jxrPackRGBInterleaved8Scalar 使用标量核将同宏块相邻两微块共八像素YCoCg逆变换并交织打包为RGB十六位无符号切片
// 入参: src 首微块分量零起始切片, dst 目标二十四元素切片, offRound 偏置与舍入之和, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGBInterleaved8Scalar(src []int32, dst []uint16, offRound, high int32, scale uint8) bool {
	var acc uint32
	for b := range 2 {
		base := b * 16
		s0, s1, s2 := src[base:base+4], src[256+base:260+base], src[512+base:516+base]
		acc |= (uint32(s0[0]) + jxrSafePixelInt32Limit) | (uint32(s0[1]) + jxrSafePixelInt32Limit) | (uint32(s0[2]) + jxrSafePixelInt32Limit) | (uint32(s0[3]) + jxrSafePixelInt32Limit) |
			(uint32(s1[0]) + jxrSafePixelInt32Limit) | (uint32(s1[1]) + jxrSafePixelInt32Limit) | (uint32(s1[2]) + jxrSafePixelInt32Limit) | (uint32(s1[3]) + jxrSafePixelInt32Limit) |
			(uint32(s2[0]) + jxrSafePixelInt32Limit) | (uint32(s2[1]) + jxrSafePixelInt32Limit) | (uint32(s2[2]) + jxrSafePixelInt32Limit) | (uint32(s2[3]) + jxrSafePixelInt32Limit)
	}
	if acc >= jxrSafePixelInt32Limit<<1 {
		return false
	}
	for b := range 2 {
		base := b * 16
		s0, s1, s2 := src[base:base+4], src[256+base:260+base], src[512+base:516+base]
		for k := range 4 {
			v0, v1, v2 := s0[k], s1[k], s2[k]
			t := -v1
			g := v0 - (t >> 1)
			r := t + g - ((v2 + 1) >> 1)
			bv := v2 + r
			o := (b*4 + k) * 3
			dst[o] = uint16(min(high, max(0, (r+offRound)>>scale)))
			dst[o+1] = uint16(min(high, max(0, (g+offRound)>>scale)))
			dst[o+2] = uint16(min(high, max(0, (bv+offRound)>>scale)))
		}
	}
	return true
}

// jxrPackRGBAInterleaved8Scalar 使用标量核将同宏块相邻两微块共八像素YCoCg与透明度单趟交织打包为RGBA十六位无符号切片
// 入参: src 主平面首微块分量零起始切片, alpha 透明度首微块起始切片, dst 目标三十二元素切片, offRound 主偏置舍入, aOffRound 透明偏置舍入, high 主上限, aHigh 透明上限, scale 主移位, aScale 透明移位
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGBAInterleaved8Scalar(src, alpha []int32, dst []uint16, offRound, aOffRound, high, aHigh int32, scale, aScale uint8) bool {
	var acc uint32
	for b := range 2 {
		base := b * 16
		s0, s1, s2, a := src[base:base+4], src[256+base:260+base], src[512+base:516+base], alpha[base:base+4]
		acc |= (uint32(s0[0]) + jxrSafePixelInt32Limit) | (uint32(s0[1]) + jxrSafePixelInt32Limit) | (uint32(s0[2]) + jxrSafePixelInt32Limit) | (uint32(s0[3]) + jxrSafePixelInt32Limit) |
			(uint32(s1[0]) + jxrSafePixelInt32Limit) | (uint32(s1[1]) + jxrSafePixelInt32Limit) | (uint32(s1[2]) + jxrSafePixelInt32Limit) | (uint32(s1[3]) + jxrSafePixelInt32Limit) |
			(uint32(s2[0]) + jxrSafePixelInt32Limit) | (uint32(s2[1]) + jxrSafePixelInt32Limit) | (uint32(s2[2]) + jxrSafePixelInt32Limit) | (uint32(s2[3]) + jxrSafePixelInt32Limit) |
			(uint32(a[0]) + jxrSafePixelInt32Limit) | (uint32(a[1]) + jxrSafePixelInt32Limit) | (uint32(a[2]) + jxrSafePixelInt32Limit) | (uint32(a[3]) + jxrSafePixelInt32Limit)
	}
	if acc >= jxrSafePixelInt32Limit<<1 {
		return false
	}
	for b := range 2 {
		base := b * 16
		s0, s1, s2, a := src[base:base+4], src[256+base:260+base], src[512+base:516+base], alpha[base:base+4]
		for k := range 4 {
			v0, v1, v2 := s0[k], s1[k], s2[k]
			t := -v1
			g := v0 - (t >> 1)
			r := t + g - ((v2 + 1) >> 1)
			bv := v2 + r
			o := (b*4 + k) * 4
			dst[o] = uint16(min(high, max(0, (r+offRound)>>scale)))
			dst[o+1] = uint16(min(high, max(0, (g+offRound)>>scale)))
			dst[o+2] = uint16(min(high, max(0, (bv+offRound)>>scale)))
			dst[o+3] = uint16(min(aHigh, max(0, (a[k]+aOffRound)>>aScale)))
		}
	}
	return true
}

// jxrPackCMYKInterleaved8Scalar 使用标量核将同宏块相邻两微块共八像素YUVK逆变换并交织打包为CMYK十六位无符号切片
// 入参: src 首微块分量零起始切片, dst 目标三十二元素切片, halfOff 半偏置, round 舍入量, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackCMYKInterleaved8Scalar(src []int32, dst []uint16, halfOff, round, high int32, scale uint8) bool {
	var acc uint32
	for b := range 2 {
		base := b * 16
		s0, s1, s2, s3 := src[base:base+4], src[256+base:260+base], src[512+base:516+base], src[768+base:772+base]
		acc |= (uint32(s0[0]) + jxrSafePixelInt32Limit) | (uint32(s0[1]) + jxrSafePixelInt32Limit) | (uint32(s0[2]) + jxrSafePixelInt32Limit) | (uint32(s0[3]) + jxrSafePixelInt32Limit) |
			(uint32(s1[0]) + jxrSafePixelInt32Limit) | (uint32(s1[1]) + jxrSafePixelInt32Limit) | (uint32(s1[2]) + jxrSafePixelInt32Limit) | (uint32(s1[3]) + jxrSafePixelInt32Limit) |
			(uint32(s2[0]) + jxrSafePixelInt32Limit) | (uint32(s2[1]) + jxrSafePixelInt32Limit) | (uint32(s2[2]) + jxrSafePixelInt32Limit) | (uint32(s2[3]) + jxrSafePixelInt32Limit) |
			(uint32(s3[0]) + jxrSafePixelInt32Limit) | (uint32(s3[1]) + jxrSafePixelInt32Limit) | (uint32(s3[2]) + jxrSafePixelInt32Limit) | (uint32(s3[3]) + jxrSafePixelInt32Limit)
	}
	if acc >= jxrSafePixelInt32Limit<<1 {
		return false
	}
	posOff, negOff := halfOff+round, round-halfOff
	for b := range 2 {
		base := b * 16
		s0, s1, s2, s3 := src[base:base+4], src[256+base:260+base], src[512+base:516+base], src[768+base:772+base]
		for k := range 4 {
			v0, v1, v2, v3 := s0[k], s1[k], s2[k], s3[k]
			kv := v3 + (v0 >> 1)
			mv := kv - v0 - (v1 >> 1)
			cv := v1 + mv + (v2 >> 1)
			yv := cv - v2
			o := (b*4 + k) * 4
			dst[o] = uint16(min(high, max(0, (cv+posOff)>>scale)))
			dst[o+1] = uint16(min(high, max(0, (mv+posOff)>>scale)))
			dst[o+2] = uint16(min(high, max(0, (yv+posOff)>>scale)))
			dst[o+3] = uint16(min(high, max(0, (kv+negOff)>>scale)))
		}
	}
	return true
}

// jxrPackCMYKDirectInterleaved8Scalar 使用标量核将同宏块相邻两微块共八像素CMYKDirect重排并交织打包为十六位无符号切片
// 入参: src 首微块分量零起始切片, dst 目标三十二元素切片, offRound 偏置与舍入之和, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackCMYKDirectInterleaved8Scalar(src []int32, dst []uint16, offRound, high int32, scale uint8) bool {
	var acc uint32
	for b := range 2 {
		base := b * 16
		s0, s1, s2, s3 := src[base:base+4], src[256+base:260+base], src[512+base:516+base], src[768+base:772+base]
		acc |= (uint32(s0[0]) + jxrSafePixelInt32Limit) | (uint32(s0[1]) + jxrSafePixelInt32Limit) | (uint32(s0[2]) + jxrSafePixelInt32Limit) | (uint32(s0[3]) + jxrSafePixelInt32Limit) |
			(uint32(s1[0]) + jxrSafePixelInt32Limit) | (uint32(s1[1]) + jxrSafePixelInt32Limit) | (uint32(s1[2]) + jxrSafePixelInt32Limit) | (uint32(s1[3]) + jxrSafePixelInt32Limit) |
			(uint32(s2[0]) + jxrSafePixelInt32Limit) | (uint32(s2[1]) + jxrSafePixelInt32Limit) | (uint32(s2[2]) + jxrSafePixelInt32Limit) | (uint32(s2[3]) + jxrSafePixelInt32Limit) |
			(uint32(s3[0]) + jxrSafePixelInt32Limit) | (uint32(s3[1]) + jxrSafePixelInt32Limit) | (uint32(s3[2]) + jxrSafePixelInt32Limit) | (uint32(s3[3]) + jxrSafePixelInt32Limit)
	}
	if acc >= jxrSafePixelInt32Limit<<1 {
		return false
	}
	for b := range 2 {
		base := b * 16
		s0, s1, s2, s3 := src[base:base+4], src[256+base:260+base], src[512+base:516+base], src[768+base:772+base]
		for k := range 4 {
			o := (b*4 + k) * 4
			dst[o] = uint16(min(high, max(0, (s1[k]+offRound)>>scale)))
			dst[o+1] = uint16(min(high, max(0, (s2[k]+offRound)>>scale)))
			dst[o+2] = uint16(min(high, max(0, (s3[k]+offRound)>>scale)))
			dst[o+3] = uint16(min(high, max(0, (s0[k]+offRound)>>scale)))
		}
	}
	return true
}

// jxrInverse4Batch4x2Scalar 使用标量核校验并合并执行两组各四个四乘四块的纯三十二位逆变换
// 入参: dst0, src0, dc0 第一组目标、源高通与低通切片, dst1, src1, dc1 第二组目标、源高通与低通切片, longWord 是否使用三十二位范围
// 返回: bool 全部八块均在安全范围内并完成写入时为真
func jxrInverse4Batch4x2Scalar(dst0, src0, dc0, dst1, src1, dc1 []int32, longWord bool) bool {
	offset := jxrSafeLimitInt32(longWord)
	var acc uint32
	for b := range 4 {
		s0, s1 := src0[b*16:b*16+16], src1[b*16:b*16+16]
		acc |= (uint32(dc0[b]) + offset) | (uint32(s0[1]) + offset) | (uint32(s0[2]) + offset) | (uint32(s0[3]) + offset) |
			(uint32(s0[4]) + offset) | (uint32(s0[5]) + offset) | (uint32(s0[6]) + offset) | (uint32(s0[7]) + offset) |
			(uint32(s0[8]) + offset) | (uint32(s0[9]) + offset) | (uint32(s0[10]) + offset) | (uint32(s0[11]) + offset) |
			(uint32(s0[12]) + offset) | (uint32(s0[13]) + offset) | (uint32(s0[14]) + offset) | (uint32(s0[15]) + offset) |
			(uint32(dc1[b]) + offset) | (uint32(s1[1]) + offset) | (uint32(s1[2]) + offset) | (uint32(s1[3]) + offset) |
			(uint32(s1[4]) + offset) | (uint32(s1[5]) + offset) | (uint32(s1[6]) + offset) | (uint32(s1[7]) + offset) |
			(uint32(s1[8]) + offset) | (uint32(s1[9]) + offset) | (uint32(s1[10]) + offset) | (uint32(s1[11]) + offset) |
			(uint32(s1[12]) + offset) | (uint32(s1[13]) + offset) | (uint32(s1[14]) + offset) | (uint32(s1[15]) + offset)
	}
	if acc >= offset<<1 {
		return false
	}
	return jxrInverse4BatchScalar(dst0, src0, dc0, 4, longWord) && jxrInverse4BatchScalar(dst1, src1, dc1, 4, longWord)
}

// jxrForward4Batch4x2Scalar 使用标量核校验并合并执行两组各四个四乘四块的纯三十二位正变换
// 入参: dst0, src0, dc0 第一组目标、源样本与直流切片, dst1, src1, dc1 第二组目标、源样本与直流切片, longWord 是否使用三十二位范围
// 返回: bool 全部八块均在安全范围内并完成写入时为真
func jxrForward4Batch4x2Scalar(dst0, src0, dc0, dst1, src1, dc1 []int32, longWord bool) bool {
	offset := jxrSafeLimitInt32(longWord)
	var acc uint32
	for b := range 4 {
		s0, s1 := src0[b*16:b*16+16], src1[b*16:b*16+16]
		acc |= (uint32(s0[0]) + offset) | (uint32(s0[1]) + offset) | (uint32(s0[2]) + offset) | (uint32(s0[3]) + offset) |
			(uint32(s0[4]) + offset) | (uint32(s0[5]) + offset) | (uint32(s0[6]) + offset) | (uint32(s0[7]) + offset) |
			(uint32(s0[8]) + offset) | (uint32(s0[9]) + offset) | (uint32(s0[10]) + offset) | (uint32(s0[11]) + offset) |
			(uint32(s0[12]) + offset) | (uint32(s0[13]) + offset) | (uint32(s0[14]) + offset) | (uint32(s0[15]) + offset) |
			(uint32(s1[0]) + offset) | (uint32(s1[1]) + offset) | (uint32(s1[2]) + offset) | (uint32(s1[3]) + offset) |
			(uint32(s1[4]) + offset) | (uint32(s1[5]) + offset) | (uint32(s1[6]) + offset) | (uint32(s1[7]) + offset) |
			(uint32(s1[8]) + offset) | (uint32(s1[9]) + offset) | (uint32(s1[10]) + offset) | (uint32(s1[11]) + offset) |
			(uint32(s1[12]) + offset) | (uint32(s1[13]) + offset) | (uint32(s1[14]) + offset) | (uint32(s1[15]) + offset)
	}
	if acc >= offset<<1 {
		return false
	}
	return jxrForward4BatchScalar(dst0, src0, dc0, 4, longWord) && jxrForward4BatchScalar(dst1, src1, dc1, 4, longWord)
}

// jxrOverlap4Int32Fast 执行纯三十二位无校验一维四点重叠后滤波
// 入参: a, b, c, d 处于安全范围的四个三十二位系数
// 返回: int32 四个滤波结果
func jxrOverlap4Int32Fast(a, b, c, d int32) (int32, int32, int32, int32) {
	a += d
	b += c
	d -= (a + 1) >> 1
	c -= (b + 1) >> 1
	a += d
	d = (a >> 1) - d
	a += (d * 3) >> 3
	d += (a * 3) >> 4
	d += a >> 7
	d -= a >> 10
	b += c
	c = (b >> 1) - c
	b += (c * 3) >> 3
	c += (b * 3) >> 4
	c += b >> 7
	c -= b >> 10
	a += (d*3 + 4) >> 3
	b += (c*3 + 4) >> 3
	d -= a >> 1
	c -= b >> 1
	a += d
	b += c
	d, c = -d, -c
	c -= (d + 1) >> 1
	d += (c + 1) >> 1
	d += (a + 1) >> 1
	c += (b + 1) >> 1
	a -= d
	b -= c
	return a, b, c, d
}

// jxrPrefilter4Int32Fast 执行纯三十二位无校验一维四点重叠预滤波
// 入参: a, b, c, d 处于安全范围的四个三十二位样本
// 返回: int32 四个预滤波结果
func jxrPrefilter4Int32Fast(a, b, c, d int32) (int32, int32, int32, int32) {
	a += d
	b += c
	d -= (a + 1) >> 1
	c -= (b + 1) >> 1
	d -= (c + 1) >> 1
	c += (d + 1) >> 1
	d, c = -d, -c
	a -= d
	b -= c
	d += a >> 1
	c += b >> 1
	a -= (d*3 + 4) >> 3
	b -= (c*3 + 4) >> 3
	d -= (a * 3) >> 4
	d -= a >> 7
	d += a >> 10
	a -= (d * 3) >> 3
	d = (a >> 1) - d
	a -= d
	c -= (b * 3) >> 4
	c -= b >> 7
	c += b >> 10
	b -= (c * 3) >> 3
	c = (b >> 1) - c
	b -= c
	d += (a + 1) >> 1
	c += (b + 1) >> 1
	a -= d
	b -= c
	return a, b, c, d
}

// jxrOverlap4V4Int32Scalar 使用标量核对左右四列垂直边缘执行安全检测与一维四点重叠后滤波
// 入参: topL, botL 左两列上下微块切片, topR, botR 右两列上下微块切片, longWord 是否使用三十二位范围
// 返回: bool 全部四列均在安全范围内并完成原地滤波时为真
func jxrOverlap4V4Int32Scalar(topL, botL, topR, botR []int32, longWord bool) bool {
	offset := jxrSafeLimitInt32(longWord)
	acc := (uint32(topL[0]) + offset) | (uint32(topL[1]) + offset) | (uint32(topL[4]) + offset) | (uint32(topL[5]) + offset) |
		(uint32(botL[0]) + offset) | (uint32(botL[1]) + offset) | (uint32(botL[4]) + offset) | (uint32(botL[5]) + offset) |
		(uint32(topR[0]) + offset) | (uint32(topR[1]) + offset) | (uint32(topR[4]) + offset) | (uint32(topR[5]) + offset) |
		(uint32(botR[0]) + offset) | (uint32(botR[1]) + offset) | (uint32(botR[4]) + offset) | (uint32(botR[5]) + offset)
	if acc >= offset<<1 {
		return false
	}
	topL[0], topL[4], botL[0], botL[4] = jxrOverlap4Int32Fast(topL[0], topL[4], botL[0], botL[4])
	topL[1], topL[5], botL[1], botL[5] = jxrOverlap4Int32Fast(topL[1], topL[5], botL[1], botL[5])
	topR[0], topR[4], botR[0], botR[4] = jxrOverlap4Int32Fast(topR[0], topR[4], botR[0], botR[4])
	topR[1], topR[5], botR[1], botR[5] = jxrOverlap4Int32Fast(topR[1], topR[5], botR[1], botR[5])
	return true
}

// jxrPrefilter4V4Int32Scalar 使用标量核对左右四列垂直边缘执行安全检测与一维四点重叠预滤波
// 入参: topL, botL 左两列上下微块切片, topR, botR 右两列上下微块切片, longWord 是否使用三十二位范围
// 返回: bool 全部四列均在安全范围内并完成原地滤波时为真
func jxrPrefilter4V4Int32Scalar(topL, botL, topR, botR []int32, longWord bool) bool {
	offset := jxrSafeLimitInt32(longWord)
	acc := (uint32(topL[0]) + offset) | (uint32(topL[1]) + offset) | (uint32(topL[4]) + offset) | (uint32(topL[5]) + offset) |
		(uint32(botL[0]) + offset) | (uint32(botL[1]) + offset) | (uint32(botL[4]) + offset) | (uint32(botL[5]) + offset) |
		(uint32(topR[0]) + offset) | (uint32(topR[1]) + offset) | (uint32(topR[4]) + offset) | (uint32(topR[5]) + offset) |
		(uint32(botR[0]) + offset) | (uint32(botR[1]) + offset) | (uint32(botR[4]) + offset) | (uint32(botR[5]) + offset)
	if acc >= offset<<1 {
		return false
	}
	topL[0], topL[4], botL[0], botL[4] = jxrPrefilter4Int32Fast(topL[0], topL[4], botL[0], botL[4])
	topL[1], topL[5], botL[1], botL[5] = jxrPrefilter4Int32Fast(topL[1], topL[5], botL[1], botL[5])
	topR[0], topR[4], botR[0], botR[4] = jxrPrefilter4Int32Fast(topR[0], topR[4], botR[0], botR[4])
	topR[1], topR[5], botR[1], botR[5] = jxrPrefilter4Int32Fast(topR[1], topR[5], botR[1], botR[5])
	return true
}

// jxrOverlap4H2RowInt32Scalar 使用标量核扫描双行水平边缘的一维四点重叠后滤波条带，遇超界立即停止返回已完成块数
// 入参: base 起始宏块行基址切片, stride 宏块步长, startSub 起始子块号, blocksPerMB 每宏块子块数, count 总块数, longWord 是否使用三十二位范围
// 返回: int 已完成的水平块数
func jxrOverlap4H2RowInt32Scalar(base []int32, stride, startSub, blocksPerMB, count int, longWord bool) int {
	offset := jxrSafeLimitInt32(longWord)
	limit2 := offset << 1
	mb, sub := 0, startSub
	for i := range count {
		off0 := mb*stride + sub*16 + 2
		off1 := off0 + 14
		nextMB, nextSub := mb, sub+1
		if nextSub == blocksPerMB {
			nextMB++
			nextSub = 0
			off1 = nextMB * stride
		}
		acc := (uint32(base[off0]) + offset) | (uint32(base[off0+1]) + offset) | (uint32(base[off1]) + offset) | (uint32(base[off1+1]) + offset) |
			(uint32(base[off0+4]) + offset) | (uint32(base[off0+5]) + offset) | (uint32(base[off1+4]) + offset) | (uint32(base[off1+5]) + offset)
		if acc >= limit2 {
			return i
		}
		base[off0], base[off0+1], base[off1], base[off1+1] = jxrOverlap4Int32Fast(base[off0], base[off0+1], base[off1], base[off1+1])
		base[off0+4], base[off0+5], base[off1+4], base[off1+5] = jxrOverlap4Int32Fast(base[off0+4], base[off0+5], base[off1+4], base[off1+5])
		mb, sub = nextMB, nextSub
	}
	return count
}

// jxrPrefilter4H2RowInt32Scalar 使用标量核扫描双行水平边缘的一维四点重叠预滤波条带，遇超界立即停止返回已完成块数
// 入参: base 起始宏块行基址切片, stride 宏块步长, startSub 起始子块号, blocksPerMB 每宏块子块数, count 总块数, longWord 是否使用三十二位范围
// 返回: int 已完成的水平块数
func jxrPrefilter4H2RowInt32Scalar(base []int32, stride, startSub, blocksPerMB, count int, longWord bool) int {
	offset := jxrSafeLimitInt32(longWord)
	limit2 := offset << 1
	mb, sub := 0, startSub
	for i := range count {
		off0 := mb*stride + sub*16 + 2
		off1 := off0 + 14
		nextMB, nextSub := mb, sub+1
		if nextSub == blocksPerMB {
			nextMB++
			nextSub = 0
			off1 = nextMB * stride
		}
		acc := (uint32(base[off0]) + offset) | (uint32(base[off0+1]) + offset) | (uint32(base[off1]) + offset) | (uint32(base[off1+1]) + offset) |
			(uint32(base[off0+4]) + offset) | (uint32(base[off0+5]) + offset) | (uint32(base[off1+4]) + offset) | (uint32(base[off1+5]) + offset)
		if acc >= limit2 {
			return i
		}
		base[off0], base[off0+1], base[off1], base[off1+1] = jxrPrefilter4Int32Fast(base[off0], base[off0+1], base[off1], base[off1+1])
		base[off0+4], base[off0+5], base[off1+4], base[off1+5] = jxrPrefilter4Int32Fast(base[off0+4], base[off0+5], base[off1+4], base[off1+5])
		mb, sub = nextMB, nextSub
	}
	return count
}

// jxrLoadGrayPlanar8Scalar 使用标量核批量装载连续多行八像素单平面无符号灰度样本至微块布局
// 入参: src 源首行切片, dst 目标微块切片, rows 行数, rowStride 源行元素步长, mask8 位宽超界掩码, scale 左移位数, biasScaled 缩放偏置
// 返回: bool 全部样本通过位宽校验并写出时为真
func jxrLoadGrayPlanar8Scalar(src []uint16, dst []int32, rows, rowStride int, mask8 uint16, scale uint8, biasScaled int32) bool {
	for r := range rows {
		s := src[r*rowStride : r*rowStride+8]
		if (s[0]|s[1]|s[2]|s[3]|s[4]|s[5]|s[6]|s[7])&mask8 != 0 {
			return false
		}
		d0, d1 := dst[r*4:r*4+4], dst[r*4+16:r*4+20]
		for k := range 4 {
			d0[k] = (int32(s[k]) << scale) - biasScaled
			d1[k] = (int32(s[4+k]) << scale) - biasScaled
		}
	}
	return true
}

// jxrLoadStrided8Scalar 使用标量核批量装载带通道步长的多行八像素无符号样本至微块布局
// 入参: src 源首行偏移切片, dst 目标微块切片, stride 源像素步长, rows 行数, rowStride 源行元素步长, mask8 位宽超界掩码, scale 左移位数, biasScaled 缩放偏置
// 返回: bool 全部样本通过位宽校验并写出时为真
func jxrLoadStrided8Scalar(src []uint16, dst []int32, stride, rows, rowStride int, mask8 uint16, scale uint8, biasScaled int32) bool {
	for r := range rows {
		row := src[r*rowStride:]
		var v [8]uint16
		var or uint16
		for k := range 8 {
			v[k] = row[k*stride]
			or |= v[k]
		}
		if or&mask8 != 0 {
			return false
		}
		d0, d1 := dst[r*4:r*4+4], dst[r*4+16:r*4+20]
		for k := range 4 {
			d0[k] = (int32(v[k]) << scale) - biasScaled
			d1[k] = (int32(v[4+k]) << scale) - biasScaled
		}
	}
	return true
}

// jxrLoadRGBPlanar8Scalar 使用标量核批量装载多行八像素三平面RGB并执行正向YCoCg变换
// 入参: r0, g0, b0 三个平面首行切片, dst 目标微块分量零切片, rows 行数, rowStride 源行元素步长, mask8 位宽超界掩码, scale 左移位数, biasScaled 缩放偏置
// 返回: bool 全部样本通过位宽校验并写出时为真
func jxrLoadRGBPlanar8Scalar(r0, g0, b0 []uint16, dst []int32, rows, rowStride int, mask8 uint16, scale uint8, biasScaled int32) bool {
	for row := range rows {
		sr, sg, sb := r0[row*rowStride:row*rowStride+8], g0[row*rowStride:row*rowStride+8], b0[row*rowStride:row*rowStride+8]
		var or uint16
		for k := range 8 {
			or |= sr[k] | sg[k] | sb[k]
		}
		if or&mask8 != 0 {
			return false
		}
		for blk := range 2 {
			off := row*4 + blk*16
			for k := range 4 {
				rv, gv, bv := int32(sr[blk*4+k]), int32(sg[blk*4+k]), int32(sb[blk*4+k])
				v := (bv - rv) << scale
				t := ((rv - gv) << scale) + ((v + 1) >> 1)
				dst[off+k] = (gv << scale) - biasScaled + (t >> 1)
				dst[off+256+k] = -t
				dst[off+512+k] = v
			}
		}
	}
	return true
}

// jxrLoadRGBInterleaved8Scalar 使用标量核批量装载多行八像素交织RGB或RGBA并执行正向YCoCg变换
// 入参: src 源首行切片, dst 目标微块分量零切片, stride 源像素步长(3或4), rows 行数, rowStride 源行元素步长, mask8 位宽超界掩码, scale 左移位数, biasScaled 缩放偏置
// 返回: bool 全部样本通过位宽校验并写出时为真
func jxrLoadRGBInterleaved8Scalar(src []uint16, dst []int32, stride, rows, rowStride int, mask8 uint16, scale uint8, biasScaled int32) bool {
	for row := range rows {
		s := src[row*rowStride:]
		var or uint16
		for k := range 8 {
			p := k * stride
			or |= s[p] | s[p+1] | s[p+2]
		}
		if or&mask8 != 0 {
			return false
		}
		for blk := range 2 {
			off := row*4 + blk*16
			for k := range 4 {
				p := (blk*4 + k) * stride
				rv, gv, bv := int32(s[p]), int32(s[p+1]), int32(s[p+2])
				v := (bv - rv) << scale
				t := ((rv - gv) << scale) + ((v + 1) >> 1)
				dst[off+k] = (gv << scale) - biasScaled + (t >> 1)
				dst[off+256+k] = -t
				dst[off+512+k] = v
			}
		}
	}
	return true
}

// jxrLoadCMYKPlanar8Scalar 使用标量核批量装载多行八像素四平面CMYK并执行正向YUVK变换
// 入参: c0, m0, y0, k0 四个平面首行切片, dst 目标微块分量零切片, rows 行数, rowStride 源行元素步长, mask8 位宽超界掩码, scale 左移位数, halfBiasScaled 半缩放偏置
// 返回: bool 全部样本通过位宽校验并写出时为真
func jxrLoadCMYKPlanar8Scalar(c0, m0, y0, k0 []uint16, dst []int32, rows, rowStride int, mask8 uint16, scale uint8, halfBiasScaled int32) bool {
	for row := range rows {
		sc, sm, sy, sk := c0[row*rowStride:row*rowStride+8], m0[row*rowStride:row*rowStride+8], y0[row*rowStride:row*rowStride+8], k0[row*rowStride:row*rowStride+8]
		var or uint16
		for k := range 8 {
			or |= sc[k] | sm[k] | sy[k] | sk[k]
		}
		if or&mask8 != 0 {
			return false
		}
		for blk := range 2 {
			off := row*4 + blk*16
			for k := range 4 {
				i := blk*4 + k
				cv := (int32(sc[i]) << scale) - halfBiasScaled
				mv := (int32(sm[i]) << scale) - halfBiasScaled
				yv := (int32(sy[i]) << scale) - halfBiasScaled
				kv := (int32(sk[i]) << scale) + halfBiasScaled
				v := cv - yv
				u := cv - mv - (v >> 1)
				yy := kv - mv - (u >> 1)
				dst[off+k] = yy
				dst[off+256+k] = u
				dst[off+512+k] = v
				dst[off+768+k] = kv - (yy >> 1)
			}
		}
	}
	return true
}

// jxrLoadCMYKInterleaved8Scalar 使用标量核批量装载多行八像素交织CMYK并执行正向YUVK变换
// 入参: src 源首行切片, dst 目标微块分量零切片, rows 行数, rowStride 源行元素步长, mask8 位宽超界掩码, scale 左移位数, halfBiasScaled 半缩放偏置
// 返回: bool 全部样本通过位宽校验并写出时为真
func jxrLoadCMYKInterleaved8Scalar(src []uint16, dst []int32, rows, rowStride int, mask8 uint16, scale uint8, halfBiasScaled int32) bool {
	for row := range rows {
		s := src[row*rowStride : row*rowStride+32]
		var or uint16
		for k := range 32 {
			or |= s[k]
		}
		if or&mask8 != 0 {
			return false
		}
		for blk := range 2 {
			off := row*4 + blk*16
			for k := range 4 {
				p := (blk*4 + k) * 4
				cv := (int32(s[p]) << scale) - halfBiasScaled
				mv := (int32(s[p+1]) << scale) - halfBiasScaled
				yv := (int32(s[p+2]) << scale) - halfBiasScaled
				kv := (int32(s[p+3]) << scale) + halfBiasScaled
				v := cv - yv
				u := cv - mv - (v >> 1)
				yy := kv - mv - (u >> 1)
				dst[off+k] = yy
				dst[off+256+k] = u
				dst[off+512+k] = v
				dst[off+768+k] = kv - (yy >> 1)
			}
		}
	}
	return true
}

// jxrPackUint16ToByteRowScalar 使用纯Go标量核将十六位切片低字节连续收缩写入八位字节切片
// 入参: src 源十六位切片, dst 目标八位字节切片
func jxrPackUint16ToByteRowScalar(src []uint16, dst []byte) {
	n := min(len(src), len(dst))
	if n <= 0 {
		return
	}
	src = src[:n]
	dst = dst[:n]
	for i, v := range src {
		dst[i] = byte(v)
	}
}

// jxrPackPlanar8ToRGBA8RowScalar 使用纯Go标量核将三或四平面十六位低字节交织打包为八位RGBA切片
// 入参: r0, g0, b0 三个颜色平面切片, a0 可选透明度平面切片，为nil时填充255, dst 目标八位RGBA字节切片
func jxrPackPlanar8ToRGBA8RowScalar(r0, g0, b0, a0 []uint16, dst []byte) {
	n := min(len(r0), len(g0), len(b0), len(dst)/4)
	if n <= 0 {
		return
	}
	r0, g0, b0 = r0[:n], g0[:n], b0[:n]
	dst = dst[:n*4]
	if a0 == nil {
		for x := range n {
			di := x * 4
			dst[di], dst[di+1], dst[di+2], dst[di+3] = byte(r0[x]), byte(g0[x]), byte(b0[x]), 0xff
		}
		return
	}
	a0 = a0[:n]
	for x := range n {
		di := x * 4
		dst[di], dst[di+1], dst[di+2], dst[di+3] = byte(r0[x]), byte(g0[x]), byte(b0[x]), byte(a0[x])
	}
}

// jxrScaleChroma2xBlocksInt32Scalar 使用纯Go标量核按块位图对最多八个十六元素色度块原地执行二倍缩放
// 入参: chunk 连续十六元素块切片, mask 低八位中置位对应需乘二缩放的块
func jxrScaleChroma2xBlocksInt32Scalar(chunk []int32, mask uint8) {
	for m := mask; m != 0; m &= m - 1 {
		k := bits.TrailingZeros8(m)
		blk := chunk[k*16 : k*16+16]
		for j := range 16 {
			blk[j] += blk[j]
		}
	}
}

// jxrDequantHighChannel32Scalar 使用纯Go标量核按物理块脏位图校验并原地反量化单通道三十二位高通块
// 入参: values 单通道长度二百五十六的三十二位高通系数切片, mask 非零物理块位图, factor 不小于一的量化步长, minV, maxV 量化前允许上下界
// 返回: bool 全部脏块均处于合法范围并完成反量化时为真
func jxrDequantHighChannel32Scalar(values []int32, mask uint16, factor, minV, maxV int32) bool {
	if factor == 1 {
		for m := mask; m != 0; m &= m - 1 {
			block := bits.TrailingZeros16(m)
			s := values[block*16 : block*16+16]
			for j := 1; j < 16; j++ {
				if s[j] < minV || s[j] > maxV {
					return false
				}
			}
		}
		return true
	}
	for m := mask; m != 0; m &= m - 1 {
		block := bits.TrailingZeros16(m)
		s := values[block*16 : block*16+16]
		for j := 1; j < 16; j++ {
			v := s[j]
			if v == 0 {
				continue
			}
			if v < minV || v > maxV {
				return false
			}
			s[j] = v * factor
		}
	}
	return true
}

// jxrQuantHighChannel32FastScalar 使用纯Go标量核执行高通块安全检查、原地量化并同步计算各物理块最大绝对值
// 入参: values 单通道高通系数切片, blocks 有效块数, factor 不小于二且小于二之二十次方的步长, minQ, maxQ 量化上下界, longWord 是否使用三十二位范围, maxAbs 可选输出逐块最大绝对值
// 返回: bool 全部输入处于安全范围并完成量化时为真
func jxrQuantHighChannel32FastScalar(values []int32, blocks int, factor, minQ, maxQ int32, longWord bool, maxAbs *[16]int32) bool {
	limit := uint32(32768)
	if longWord {
		limit = 1 << 30
	}
	limit2 := limit << 1
	var acc uint32
	for block := range blocks {
		blk := values[block*16 : block*16+16]
		for j := range 16 {
			acc |= uint32(blk[j]) + limit
		}
	}
	if acc >= limit2 {
		return false
	}
	if factor&(factor-1) == 0 {
		shift := uint(bits.TrailingZeros32(uint32(factor)))
		bias := uint32((factor >> 1) - 1)
		for block := range blocks {
			blk := values[block*16 : block*16+16]
			var mx int32
			for j := 1; j < 16; j++ {
				v := blk[j]
				sign := v >> 31
				mag := uint32((v ^ sign) - sign)
				q := int32((mag + bias + ((mag >> shift) & 1)) >> shift)
				res := (q ^ sign) - sign
				if res < minQ {
					res = minQ
				} else if res > maxQ {
					res = maxQ
				}
				blk[j] = res
				av := res
				if av < 0 {
					av = -av
				}
				if av > mx {
					mx = av
				}
			}
			if maxAbs != nil {
				maxAbs[block] = mx
			}
		}
		return true
	}
	sh := uint(bits.Len32(uint32(factor)) - 1)
	inv32 := uint64(((uint64(1) << (32 + sh)) + uint64(factor) - 1) / uint64(factor))
	shift32 := 32 + sh
	half := factor >> 1
	evenMask := int32(1 - factor&1)
	for block := range blocks {
		blk := values[block*16 : block*16+16]
		var mx int32
		for j := 1; j < 16; j++ {
			v := blk[j]
			sign := v >> 31
			mag := int32((v ^ sign) - sign)
			q := int32((uint64(uint32(mag)) * inv32) >> shift32)
			rem := mag - q*factor
			if rem > half-(q&evenMask) {
				q++
			}
			res := (q ^ sign) - sign
			if res < minQ {
				res = minQ
			} else if res > maxQ {
				res = maxQ
			}
			blk[j] = res
			av := res
			if av < 0 {
				av = -av
			}
			if av > mx {
				mx = av
			}
		}
		if maxAbs != nil {
			maxAbs[block] = mx
		}
	}
	return true
}
