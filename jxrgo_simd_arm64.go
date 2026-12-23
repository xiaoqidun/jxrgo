// Copyright 2026 肖其顿 (XIAO QI DUN)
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

//go:build arm64 && !purego

package jxrgo

// init 在arm64平台启用ARMv8基础必选的NEON向量化加速路径
func init() {
	jxrUseNEON = true
}

// jxrInverse4Int32NEON 使用ARM64 NEON指令原地执行单个四乘四块的纯三十二位整数逆变换
// 入参: v 处于安全范围的十六个三十二位变换系数指针
//
//go:noescape
func jxrInverse4Int32NEON(v *[16]int32)

// jxrForward4Int32NEON 使用ARM64 NEON指令原地执行单个四乘四块的纯三十二位整数正变换
// 入参: v 处于安全范围的十六个三十二位样本指针
//
//go:noescape
func jxrForward4Int32NEON(v *[16]int32)

// jxrInverse4Batch4Int32NEON 使用ARM64 NEON四路并发校验并执行四个连续四乘四块的整数逆变换
// 入参: dst 目标样本首元素指针, src 源高通首元素指针, dc 四个低通重建值首元素指针, limit 安全上界偏移
// 返回: bool 全部四块均在安全范围内并完成写入时为真
//
//go:noescape
func jxrInverse4Batch4Int32NEON(dst, src, dc *int32, limit uint32) bool

// jxrInverse4Batch4Int32UncheckedNEON 使用ARM64 NEON对已校验安全的四个连续四乘四块执行整数逆变换
// 入参: dst 目标样本首元素指针, src 源高通首元素指针, dc 四个低通重建值首元素指针
//
//go:noescape
func jxrInverse4Batch4Int32UncheckedNEON(dst, src, dc *int32)

// jxrForward4Batch4Int32NEON 使用ARM64 NEON四路并发校验并执行四个连续四乘四块的整数正变换
// 入参: dst 目标系数首元素指针, src 源样本首元素指针, dc 非空时接收四个直流并将目标块首位置零, limit 安全上界偏移
// 返回: bool 全部四块均在安全范围内并完成写入时为真
//
//go:noescape
func jxrForward4Batch4Int32NEON(dst, src, dc *int32, limit uint32) bool

// jxrForward4Batch4Int32UncheckedNEON 使用ARM64 NEON对已校验安全的四个连续四乘四块执行整数正变换
// 入参: dst 目标系数首元素指针, src 源样本首元素指针, dc 非空时接收四个直流并将目标块首位置零
//
//go:noescape
func jxrForward4Batch4Int32UncheckedNEON(dst, src, dc *int32)

// jxrOverlap4x4Int32NEON 使用ARM64 NEON指令原地执行单个四乘四块的纯三十二位重叠后滤波
// 入参: v 处于安全范围的十六个三十二位输入值指针
//
//go:noescape
func jxrOverlap4x4Int32NEON(v *[16]int32)

// jxrOverlap4x4PatchInt32NEON 使用ARM64 NEON指令直接对四个二乘二微块执行安全检测与原地重叠后滤波
// 入参: s00, s01, s10, s11 四个二乘二微块起始元素指针, limit 安全上界偏移
// 返回: bool 处于安全范围内并完成原地写入时为真
//
//go:noescape
func jxrOverlap4x4PatchInt32NEON(s00, s01, s10, s11 *int32, limit uint32) bool

// jxrOverlap4x4BandInt32NEON 使用ARM64 NEON单次调用扫完一整行条带的全部安全四乘四重叠后滤波块，遇超界块立即停止返回已完成块数
// 入参: topBase 上半行首宏块基址指针, botBase 下半行首宏块基址指针, strideBytes 宏块字节步长, startSub 起始子块号, blocksPerMB 每宏块子块数, count 总块数, limit 安全上界偏移
// 返回: int 已成功完成的重叠块数
//
//go:noescape
func jxrOverlap4x4BandInt32NEON(topBase, botBase *int32, strideBytes, startSub, blocksPerMB, count int, limit uint32) int

// jxrOverlap2x2BandInt32NEON 使用ARM64 NEON四路向量化扫描整行子采样色度二乘二重叠后滤波条带，遇超界块立即停止返回已完成块数
// 入参: top 上行首宏块指针, bot 下行首宏块指针, strideBytes 宏块字节步长, count 总块数, limit 安全上界偏移
// 返回: int 已成功完成的色度重叠块数
//
//go:noescape
func jxrOverlap2x2BandInt32NEON(top, bot *int32, strideBytes, count int, limit uint32) int

// jxrPrefilter4x4Int32NEON 使用ARM64 NEON指令原地执行单个四乘四块的纯三十二位重叠预滤波
// 入参: v 处于安全范围的十六个三十二位输入值指针
//
//go:noescape
func jxrPrefilter4x4Int32NEON(v *[16]int32)

// jxrPrefilter4x4PatchInt32NEON 使用ARM64 NEON指令直接对四个二乘二微块执行安全检测与原地重叠预滤波
// 入参: s00, s01, s10, s11 四个二乘二微块起始元素指针, limit 安全上界偏移
// 返回: bool 处于安全范围内并完成原地写入时为真
//
//go:noescape
func jxrPrefilter4x4PatchInt32NEON(s00, s01, s10, s11 *int32, limit uint32) bool

// jxrPrefilter4x4BandInt32NEON 使用ARM64 NEON单次调用扫完一整行条带的全部安全四乘四重叠预滤波块，遇超界块立即停止返回已完成块数
// 入参: topBase 上半行首宏块基址指针, botBase 下半行首宏块基址指针, strideBytes 宏块字节步长, startSub 起始子块号, blocksPerMB 每宏块子块数, count 总块数, limit 安全上界偏移
// 返回: int 已成功完成的重叠块数
//
//go:noescape
func jxrPrefilter4x4BandInt32NEON(topBase, botBase *int32, strideBytes, startSub, blocksPerMB, count int, limit uint32) int

// jxrPrefilter2x2BandInt32NEON 使用ARM64 NEON四路向量化扫描整行子采样色度二乘二重叠预滤波条带，遇超界块立即停止返回已完成块数
// 入参: top 上行首宏块指针, bot 下行首宏块指针, strideBytes 宏块字节步长, count 总块数, limit 安全上界偏移
// 返回: int 已成功完成的色度重叠块数
//
//go:noescape
func jxrPrefilter2x2BandInt32NEON(top, bot *int32, strideBytes, count int, limit uint32) int

// jxrPackGrayPlanar4NEON 使用ARM64 NEON指令将单个四像素微块安全打包为单平面无符号十六位样本
// 入参: src 源样本首元素指针, dst 目标平面首元素指针, offRound 偏置与舍入之和, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
//
//go:noescape
func jxrPackGrayPlanar4NEON(src *int32, dst *uint16, offRound, high int32, scale uint32) bool

// jxrPackRGBPlanar4NEON 使用ARM64 NEON指令将单个四像素微块执行YCoCg到RGB逆变换并写入三平面
// 入参: s0, s1, s2 三分量源样本首元素指针, d0, d1, d2 三个目标平面首元素指针, offRound 偏置与舍入之和, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
//
//go:noescape
func jxrPackRGBPlanar4NEON(s0, s1, s2 *int32, d0, d1, d2 *uint16, offRound, high int32, scale uint32) bool

// jxrPackCMYKPlanar4NEON 使用ARM64 NEON指令将单个四像素微块执行YUVK到CMYK逆变换并写入四平面
// 入参: s0, s1, s2, s3 四分量源样本首元素指针, d0, d1, d2, d3 四个目标平面首元素指针, halfOff 半偏置, round 舍入量, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
//
//go:noescape
func jxrPackCMYKPlanar4NEON(s0, s1, s2, s3 *int32, d0, d1, d2, d3 *uint16, halfOff, round, high int32, scale uint32) bool

// jxrPackGray4NEON 使用ARM64 NEON指令将单个四像素微块安全打包为八位灰度字节
// 入参: src 源样本首元素指针, dst 目标字节首元素指针, offRound 偏置与舍入之和, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
//
//go:noescape
func jxrPackGray4NEON(src *int32, dst *byte, offRound int32, scale uint32) bool

// jxrPackRGB4NEON 使用ARM64 NEON指令将单个四像素微块执行YCoCg到RGB逆变换并交织写入八位不透明RGBA字节
// 入参: s0, s1, s2 三分量源样本首元素指针, dst 目标字节首元素指针, offRound 偏置与舍入之和, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
//
//go:noescape
func jxrPackRGB4NEON(s0, s1, s2 *int32, dst *byte, offRound int32, scale uint32) bool

// jxrPackRGBA4NEON 使用ARM64 NEON指令将单个四像素微块及透明度执行YCoCg到RGB逆变换并交织写入八位非预乘RGBA字节
// 入参: s0, s1, s2, a 四分量源样本首元素指针, dst 目标字节首元素指针, offRound 主平面偏置与舍入之和, aOffRound 透明度偏置与舍入之和, scale 主平面右移位数, aScale 透明度右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
//
//go:noescape
func jxrPackRGBA4NEON(s0, s1, s2, a *int32, dst *byte, offRound, aOffRound int32, scale, aScale uint32) bool

// jxrPackCMYK8NRGBA64NEON 使用ARM64 NEON指令对同宏块相邻两微块共八像素执行YUVK到CMYK逆变换并写入大端十六位NRGBA64字节
// 入参: src 首微块分量零起始元素指针, dst 目标字节首元素指针, halfOff 半偏置, round 舍入量, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
//
//go:noescape
func jxrPackCMYK8NRGBA64NEON(src *int32, dst *byte, halfOff, round int32, scale uint32) bool

// jxrPackRGB16NRGBA64NEON 使用ARM64 NEON指令对同宏块相邻两微块共八像素执行YCoCg到RGB逆变换并写入大端十六位NRGBA64字节
// 入参: src 首微块分量零起始元素指针, dst 目标字节首元素指针, offRound 偏置与舍入之和, high 裁剪上限, scale 右移位数, scale8 非零时按八位重复扩展至十六位
// 返回: bool 全部输入处于安全范围内并完成写入时为真
//
//go:noescape
func jxrPackRGB16NRGBA64NEON(src *int32, dst *byte, offRound, high int32, scale, scale8 uint32) bool

// jxrPackUpsampledRGB8RowNEON 使用ARM64 NEON指令融合执行子采样宏块行的色度上采样、YCoCg逆变换与不透明RGBA8打包
// 入参: p 已校验边界的子采样宏块行参数指针
// 返回: int 已安全完成的完整宏块数
//
//go:noescape
func jxrPackUpsampledRGB8RowNEON(p *jxrUpsampleRowParams) int

// jxrPackUpsampledRGBA8RowNEON 使用ARM64 NEON指令融合执行子采样宏块行的色度上采样、YCoCg逆变换与含透明度NRGBA8打包
// 入参: p 已校验边界的子采样宏块行参数指针
// 返回: int 已安全完成的完整宏块数
//
//go:noescape
func jxrPackUpsampledRGBA8RowNEON(p *jxrUpsampleRowParams) int

// jxrPackUpsampledRGBPlanarRowNEON 使用ARM64 NEON指令融合执行子采样宏块行的色度上采样、YCoCg逆变换并写入三平面十六位样本
// 入参: p 已校验边界的子采样宏块行参数指针
// 返回: int 已安全完成的完整宏块数
//
//go:noescape
func jxrPackUpsampledRGBPlanarRowNEON(p *jxrUpsampleRowParams) int

// jxrPackUpsampledRGBNRGBA64RowNEON 使用ARM64 NEON指令融合执行子采样宏块行的色度上采样、YCoCg逆变换与大端NRGBA64打包
// 入参: p 已校验边界的子采样宏块行参数指针
// 返回: int 已安全完成的完整宏块数
//
//go:noescape
func jxrPackUpsampledRGBNRGBA64RowNEON(p *jxrUpsampleRowParams) int

// jxrInverse4Int32 执行单个四乘四块的纯三十二位逆变换，使用ARM64 NEON路径
// 入参: v 处于安全范围的十六个三十二位变换系数指针
func jxrInverse4Int32(v *[16]int32) {
	jxrInverse4Int32NEON(v)
}

// jxrInverse4Batch8Int32 校验并执行八个连续四乘四块的纯三十二位逆变换，失败时保持目标未改
// 入参: dst 长度不少于一百二十八的目标切片, src 长度不少于一百二十八的源高通切片, dc 长度不少于八的低通切片, longWord 是否使用三十二位范围
// 返回: bool 全部八块均处于安全范围内并完成写入时为真
func jxrInverse4Batch8Int32(dst, src, dc []int32, longWord bool) bool {
	_ = dst[127]
	_ = src[127]
	_ = dc[7]
	offset := jxrSafeLimitInt32(longWord)
	var acc uint32
	for b := range 8 {
		s := src[b*16 : b*16+16]
		acc |= (uint32(dc[b]) + offset) | (uint32(s[1]) + offset) | (uint32(s[2]) + offset) | (uint32(s[3]) + offset) |
			(uint32(s[4]) + offset) | (uint32(s[5]) + offset) | (uint32(s[6]) + offset) | (uint32(s[7]) + offset) |
			(uint32(s[8]) + offset) | (uint32(s[9]) + offset) | (uint32(s[10]) + offset) | (uint32(s[11]) + offset) |
			(uint32(s[12]) + offset) | (uint32(s[13]) + offset) | (uint32(s[14]) + offset) | (uint32(s[15]) + offset)
	}
	if acc >= offset<<1 {
		return false
	}
	jxrInverse4Batch4Int32UncheckedNEON(&dst[0], &src[0], &dc[0])
	jxrInverse4Batch4Int32UncheckedNEON(&dst[64], &src[64], &dc[4])
	return true
}

// jxrInverse4Batch4Int32 校验并执行四个连续四乘四块的纯三十二位逆变换，使用ARM64 NEON四路并发
// 入参: dst 长度不少于六十四的目标切片, src 长度不少于六十四的源高通切片, dc 长度不少于四的低通切片, longWord 是否使用三十二位范围
// 返回: bool 全部四块均处于安全范围内并完成写入时为真
func jxrInverse4Batch4Int32(dst, src, dc []int32, longWord bool) bool {
	_ = dst[63]
	_ = src[63]
	_ = dc[3]
	return jxrInverse4Batch4Int32NEON(&dst[0], &src[0], &dc[0], jxrSafeLimitInt32(longWord))
}

// jxrForward4Int32 执行单个四乘四块的纯三十二位正变换，使用ARM64 NEON路径
// 入参: v 处于安全范围的十六个三十二位样本指针
func jxrForward4Int32(v *[16]int32) {
	jxrForward4Int32NEON(v)
}

// jxrForward4Batch8Int32 校验并执行八个连续四乘四块的纯三十二位正变换，失败时保持目标与直流未改
// 入参: dst 长度不少于一百二十八的目标切片, src 长度不少于一百二十八的源样本切片, dc 非空时长度不少于八并接收各块直流, longWord 是否使用三十二位范围
// 返回: bool 全部八块均处于安全范围内并完成写入时为真
func jxrForward4Batch8Int32(dst, src, dc []int32, longWord bool) bool {
	_ = dst[127]
	_ = src[127]
	var dc0, dc1 *int32
	if dc != nil {
		_ = dc[7]
		dc0, dc1 = &dc[0], &dc[4]
	}
	offset := jxrSafeLimitInt32(longWord)
	var acc uint32
	for b := range 8 {
		s := src[b*16 : b*16+16]
		acc |= (uint32(s[0]) + offset) | (uint32(s[1]) + offset) | (uint32(s[2]) + offset) | (uint32(s[3]) + offset) |
			(uint32(s[4]) + offset) | (uint32(s[5]) + offset) | (uint32(s[6]) + offset) | (uint32(s[7]) + offset) |
			(uint32(s[8]) + offset) | (uint32(s[9]) + offset) | (uint32(s[10]) + offset) | (uint32(s[11]) + offset) |
			(uint32(s[12]) + offset) | (uint32(s[13]) + offset) | (uint32(s[14]) + offset) | (uint32(s[15]) + offset)
	}
	if acc >= offset<<1 {
		return false
	}
	jxrForward4Batch4Int32UncheckedNEON(&dst[0], &src[0], dc0)
	jxrForward4Batch4Int32UncheckedNEON(&dst[64], &src[64], dc1)
	return true
}

// jxrForward4Batch4Int32 校验并执行四个连续四乘四块的纯三十二位正变换，使用ARM64 NEON四路并发
// 入参: dst 长度不少于六十四的目标切片, src 长度不少于六十四的源样本切片, dc 非空时长度不少于四并接收各块直流, longWord 是否使用三十二位范围
// 返回: bool 全部四块均处于安全范围内并完成写入时为真
func jxrForward4Batch4Int32(dst, src, dc []int32, longWord bool) bool {
	_ = dst[63]
	_ = src[63]
	var dcPtr *int32
	if dc != nil {
		_ = dc[3]
		dcPtr = &dc[0]
	}
	return jxrForward4Batch4Int32NEON(&dst[0], &src[0], dcPtr, jxrSafeLimitInt32(longWord))
}

// jxrOverlap4x4Int32 执行单个四乘四块的纯三十二位重叠后滤波，使用ARM64 NEON路径
// 入参: v 处于安全范围的十六个三十二位输入值指针
func jxrOverlap4x4Int32(v *[16]int32) {
	jxrOverlap4x4Int32NEON(v)
}

// jxrOverlap4x4PatchInt32 对四个二乘二微块执行安全检测与纯三十二位原地重叠后滤波，使用ARM64 NEON路径
// 入参: s00, s01, s10, s11 四个长度不少于六的三十二位子块切片, longWord 是否使用三十二位范围
// 返回: bool 处于安全范围内并完成原地滤波时为真
func jxrOverlap4x4PatchInt32(s00, s01, s10, s11 []int32, longWord bool) bool {
	_ = s00[5]
	_ = s01[5]
	_ = s10[5]
	_ = s11[5]
	return jxrOverlap4x4PatchInt32NEON(&s00[0], &s01[0], &s10[0], &s11[0], jxrSafeLimitInt32(longWord))
}

// jxrOverlap4x4BandInt32 校验首末边界后单次调用ARM64 NEON扫完整行四乘四重叠后滤波条带
// 入参: topBase 上半行首宏块切片, botBase 下半行首宏块切片, stride 宏块步长, startSub 起始子块号, blocksPerMB 每宏块子块数, count 总块数, longWord 是否使用三十二位范围
// 返回: int 已完成的重叠块数
func jxrOverlap4x4BandInt32(topBase, botBase []int32, stride, startSub, blocksPerMB, count int, longWord bool) int {
	if count <= 0 {
		return 0
	}
	endPos := startSub + count - 1
	lastMB := endPos / blocksPerMB
	lastSub := endPos % blocksPerMB
	lastOff0 := lastMB*stride + lastSub*16 + 2
	lastOff1 := lastOff0 + 14
	if lastSub+1 == blocksPerMB {
		lastOff1 = (lastMB + 1) * stride
	}
	maxOff := max(lastOff0, lastOff1) + 5
	_ = topBase[maxOff]
	_ = botBase[maxOff]
	return jxrOverlap4x4BandInt32NEON(&topBase[0], &botBase[0], stride*4, startSub, blocksPerMB, count, jxrSafeLimitInt32(longWord))
}

// jxrOverlap2x2BandInt32 校验首末边界后调用ARM64 NEON扫完整行子采样色度二乘二重叠后滤波条带
// 入参: top 上行首宏块切片, bot 下行首宏块切片, stride 宏块步长, count 总块数, longWord 是否使用三十二位范围
// 返回: int 已完成的色度重叠块数
func jxrOverlap2x2BandInt32(top, bot []int32, stride, count int, longWord bool) int {
	if count <= 0 || stride < 2 {
		return 0
	}
	_ = top[count*stride]
	_ = bot[count*stride]
	return jxrOverlap2x2BandInt32NEON(&top[0], &bot[0], stride*4, count, jxrSafeLimitInt32(longWord))
}

// jxrPrefilter4x4Int32 执行单个四乘四块的纯三十二位重叠预滤波，使用ARM64 NEON路径
// 入参: v 处于安全范围的十六个三十二位输入值指针
func jxrPrefilter4x4Int32(v *[16]int32) {
	jxrPrefilter4x4Int32NEON(v)
}

// jxrPrefilter4x4PatchInt32 对四个二乘二微块执行安全检测与纯三十二位原地重叠预滤波，使用ARM64 NEON路径
// 入参: s00, s01, s10, s11 四个长度不少于六的三十二位子块切片, longWord 是否使用三十二位范围
// 返回: bool 处于安全范围内并完成原地滤波时为真
func jxrPrefilter4x4PatchInt32(s00, s01, s10, s11 []int32, longWord bool) bool {
	_ = s00[5]
	_ = s01[5]
	_ = s10[5]
	_ = s11[5]
	return jxrPrefilter4x4PatchInt32NEON(&s00[0], &s01[0], &s10[0], &s11[0], jxrSafeLimitInt32(longWord))
}

// jxrPrefilter4x4BandInt32 校验首末边界后单次调用ARM64 NEON扫完整行四乘四重叠预滤波条带
// 入参: topBase 上半行首宏块切片, botBase 下半行首宏块切片, stride 宏块步长, startSub 起始子块号, blocksPerMB 每宏块子块数, count 总块数, longWord 是否使用三十二位范围
// 返回: int 已完成的重叠块数
func jxrPrefilter4x4BandInt32(topBase, botBase []int32, stride, startSub, blocksPerMB, count int, longWord bool) int {
	if count <= 0 {
		return 0
	}
	endPos := startSub + count - 1
	lastMB := endPos / blocksPerMB
	lastSub := endPos % blocksPerMB
	lastOff0 := lastMB*stride + lastSub*16 + 2
	lastOff1 := lastOff0 + 14
	if lastSub+1 == blocksPerMB {
		lastOff1 = (lastMB + 1) * stride
	}
	maxOff := max(lastOff0, lastOff1) + 5
	_ = topBase[maxOff]
	_ = botBase[maxOff]
	return jxrPrefilter4x4BandInt32NEON(&topBase[0], &botBase[0], stride*4, startSub, blocksPerMB, count, jxrSafeLimitInt32(longWord))
}

// jxrPrefilter2x2BandInt32 校验首末边界后调用ARM64 NEON扫完整行子采样色度二乘二重叠预滤波条带
// 入参: top 上行首宏块切片, bot 下行首宏块切片, stride 宏块步长, count 总块数, longWord 是否使用三十二位范围
// 返回: int 已完成的色度重叠块数
func jxrPrefilter2x2BandInt32(top, bot []int32, stride, count int, longWord bool) int {
	if count <= 0 || stride < 2 {
		return 0
	}
	_ = top[count*stride]
	_ = bot[count*stride]
	return jxrPrefilter2x2BandInt32NEON(&top[0], &bot[0], stride*4, count, jxrSafeLimitInt32(longWord))
}

// jxrPackGrayPlanar8 将同宏块相邻两微块共八像素安全打包为单平面无符号十六位样本
// 入参: src 首微块起始切片, dst 目标平面切片, offRound 偏置与舍入之和, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackGrayPlanar8(src []int32, dst []uint16, offRound, high int32, scale uint8) bool {
	_ = src[19]
	_ = dst[7]
	return jxrPackGrayPlanar4NEON(&src[0], &dst[0], offRound, high, uint32(scale)) &&
		jxrPackGrayPlanar4NEON(&src[16], &dst[4], offRound, high, uint32(scale))
}

// jxrPackRGBPlanar8 将同宏块相邻两微块共八像素执行YCoCg到RGB逆变换并写入三平面
// 入参: src 首微块分量零起始切片, d0, d1, d2 三个目标平面切片, offRound 偏置与舍入之和, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGBPlanar8(src []int32, d0, d1, d2 []uint16, offRound, high int32, scale uint8) bool {
	_ = src[531]
	_ = d0[7]
	_ = d1[7]
	_ = d2[7]
	return jxrPackRGBPlanar4NEON(&src[0], &src[256], &src[512], &d0[0], &d1[0], &d2[0], offRound, high, uint32(scale)) &&
		jxrPackRGBPlanar4NEON(&src[16], &src[272], &src[528], &d0[4], &d1[4], &d2[4], offRound, high, uint32(scale))
}

// jxrPackCMYKPlanar8 将同宏块相邻两微块共八像素执行YUVK到CMYK逆变换并写入四平面
// 入参: src 首微块分量零起始切片, d0, d1, d2, d3 四个目标平面切片, halfOff 半偏置, round 舍入量, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackCMYKPlanar8(src []int32, d0, d1, d2, d3 []uint16, halfOff, round, high int32, scale uint8) bool {
	_ = src[787]
	_ = d0[7]
	_ = d1[7]
	_ = d2[7]
	_ = d3[7]
	return jxrPackCMYKPlanar4NEON(&src[0], &src[256], &src[512], &src[768], &d0[0], &d1[0], &d2[0], &d3[0], halfOff, round, high, uint32(scale)) &&
		jxrPackCMYKPlanar4NEON(&src[16], &src[272], &src[528], &src[784], &d0[4], &d1[4], &d2[4], &d3[4], halfOff, round, high, uint32(scale))
}

// jxrPackGrayPlanar4 将单个四像素微块安全打包为单平面无符号十六位样本，使用ARM64 NEON路径
// 入参: src 源样本切片, dst 目标平面切片, offRound 偏置与舍入之和, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackGrayPlanar4(src []int32, dst []uint16, offRound, high int32, scale uint8) bool {
	_ = src[3]
	_ = dst[3]
	return jxrPackGrayPlanar4NEON(&src[0], &dst[0], offRound, high, uint32(scale))
}

// jxrPackRGBPlanar4 将单个四像素微块执行YCoCg到RGB逆变换并写入三平面，使用ARM64 NEON路径
// 入参: s0, s1, s2 三分量源样本切片, d0, d1, d2 三个目标平面切片, offRound 偏置与舍入之和, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGBPlanar4(s0, s1, s2 []int32, d0, d1, d2 []uint16, offRound, high int32, scale uint8) bool {
	_ = s0[3]
	_ = s1[3]
	_ = s2[3]
	_ = d0[3]
	_ = d1[3]
	_ = d2[3]
	return jxrPackRGBPlanar4NEON(&s0[0], &s1[0], &s2[0], &d0[0], &d1[0], &d2[0], offRound, high, uint32(scale))
}

// jxrPackCMYKPlanar4 将单个四像素微块执行YUVK到CMYK逆变换并写入四平面，使用ARM64 NEON路径
// 入参: s0, s1, s2, s3 四分量源样本切片, d0, d1, d2, d3 四个目标平面切片, halfOff 半偏置, round 舍入量, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackCMYKPlanar4(s0, s1, s2, s3 []int32, d0, d1, d2, d3 []uint16, halfOff, round, high int32, scale uint8) bool {
	_ = s0[3]
	_ = s1[3]
	_ = s2[3]
	_ = s3[3]
	_ = d0[3]
	_ = d1[3]
	_ = d2[3]
	_ = d3[3]
	return jxrPackCMYKPlanar4NEON(&s0[0], &s1[0], &s2[0], &s3[0], &d0[0], &d1[0], &d2[0], &d3[0], halfOff, round, high, uint32(scale))
}

// jxrPackGray8 将同宏块相邻两微块共八像素安全打包为八位灰度字节，使用ARM64 NEON路径
// 入参: src 首微块起始切片, dst 目标字节切片, offRound 偏置与舍入之和, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackGray8(src []int32, dst []byte, offRound int32, scale uint8) bool {
	_ = src[19]
	_ = dst[7]
	return jxrPackGray4NEON(&src[0], &dst[0], offRound, uint32(scale)) &&
		jxrPackGray4NEON(&src[16], &dst[4], offRound, uint32(scale))
}

// jxrPackRGB8 将同宏块相邻两微块共八像素执行YCoCg到RGB逆变换并交织写入八位不透明RGBA字节，使用ARM64 NEON路径
// 入参: src 首微块分量零起始切片, dst 目标字节切片, offRound 偏置与舍入之和, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGB8(src []int32, dst []byte, offRound int32, scale uint8) bool {
	_ = src[531]
	_ = dst[31]
	return jxrPackRGB4NEON(&src[0], &src[256], &src[512], &dst[0], offRound, uint32(scale)) &&
		jxrPackRGB4NEON(&src[16], &src[272], &src[528], &dst[16], offRound, uint32(scale))
}

// jxrPackRGBA8 将同宏块相邻两微块共八像素及透明度执行YCoCg到RGB逆变换并交织写入八位非预乘RGBA字节，使用ARM64 NEON路径
// 入参: src 主平面首微块分量零起始切片, alpha 透明度首微块起始切片, dst 目标字节切片, offRound 主平面偏置与舍入之和, aOffRound 透明度偏置与舍入之和, scale 主平面右移位数, aScale 透明度右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGBA8(src, alpha []int32, dst []byte, offRound, aOffRound int32, scale, aScale uint8) bool {
	_ = src[531]
	_ = alpha[19]
	_ = dst[31]
	return jxrPackRGBA4NEON(&src[0], &src[256], &src[512], &alpha[0], &dst[0], offRound, aOffRound, uint32(scale), uint32(aScale)) &&
		jxrPackRGBA4NEON(&src[16], &src[272], &src[528], &alpha[16], &dst[16], offRound, aOffRound, uint32(scale), uint32(aScale))
}

// jxrPackGray4 将单个四像素微块安全打包为八位灰度字节，使用ARM64 NEON路径
// 入参: src 源样本切片, dst 目标字节切片, offRound 偏置与舍入之和, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackGray4(src []int32, dst []byte, offRound int32, scale uint8) bool {
	_ = src[3]
	_ = dst[3]
	return jxrPackGray4NEON(&src[0], &dst[0], offRound, uint32(scale))
}

// jxrPackRGB4 将单个四像素微块执行YCoCg到RGB逆变换并交织写入八位不透明RGBA字节，使用ARM64 NEON路径
// 入参: s0, s1, s2 三分量源样本切片, dst 目标字节切片, offRound 偏置与舍入之和, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGB4(s0, s1, s2 []int32, dst []byte, offRound int32, scale uint8) bool {
	_ = s0[3]
	_ = s1[3]
	_ = s2[3]
	_ = dst[15]
	return jxrPackRGB4NEON(&s0[0], &s1[0], &s2[0], &dst[0], offRound, uint32(scale))
}

// jxrPackRGBA4 将单个四像素微块及透明度执行YCoCg到RGB逆变换并交织写入八位非预乘RGBA字节，使用ARM64 NEON路径
// 入参: s0, s1, s2, a 四分量源样本切片, dst 目标字节切片, offRound 主平面偏置与舍入之和, aOffRound 透明度偏置与舍入之和, scale 主平面右移位数, aScale 透明度右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGBA4(s0, s1, s2, a []int32, dst []byte, offRound, aOffRound int32, scale, aScale uint8) bool {
	_ = s0[3]
	_ = s1[3]
	_ = s2[3]
	_ = a[3]
	_ = dst[15]
	return jxrPackRGBA4NEON(&s0[0], &s1[0], &s2[0], &a[0], &dst[0], offRound, aOffRound, uint32(scale), uint32(aScale))
}

// jxrPackCMYK8NRGBA64 对同宏块相邻两微块共八像素执行YUVK到CMYK逆变换并写入大端十六位NRGBA64字节，使用ARM64 NEON路径
// 入参: src 首微块分量零起始切片, dst 目标字节切片, halfOff 半偏置, round 舍入量, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackCMYK8NRGBA64(src []int32, dst []byte, halfOff, round int32, scale uint8) bool {
	_ = src[787]
	_ = dst[63]
	return jxrPackCMYK8NRGBA64NEON(&src[0], &dst[0], halfOff, round, uint32(scale))
}

// jxrPackRGB16NRGBA64 对同宏块相邻两微块共八像素执行YCoCg到RGB逆变换并写入大端十六位NRGBA64字节，使用ARM64 NEON路径
// 入参: src 首微块分量零起始切片, dst 目标字节切片, offRound 偏置与舍入之和, high 裁剪上限, scale 右移位数, scale8 是否按八位重复扩展至十六位
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGB16NRGBA64(src []int32, dst []byte, offRound, high int32, scale uint8, scale8 bool) bool {
	_ = src[531]
	_ = dst[63]
	var s8 uint32
	if scale8 {
		s8 = 1
	}
	return jxrPackRGB16NRGBA64NEON(&src[0], &dst[0], offRound, high, uint32(scale), s8)
}

// jxrPackUpsampledRGB8Row 融合执行子采样宏块行的色度上采样、YCoCg逆变换与不透明RGBA8打包，使用ARM64 NEON路径
// 入参: args 子采样宏块行参数
// 返回: int 已安全完成的完整宏块数
func jxrPackUpsampledRGB8Row(args *jxrUpsampleRowArgs) int {
	if p, ok := jxrBuildUpsampleRowParams(args, 0); ok {
		return jxrPackUpsampledRGB8RowNEON(&p)
	}
	return jxrPackUpsampledRGB8RowScalar(args)
}

// jxrPackUpsampledRGBA8Row 融合执行子采样宏块行的色度上采样、YCoCg逆变换与含透明度NRGBA8打包，使用ARM64 NEON路径
// 入参: args 子采样宏块行参数
// 返回: int 已安全完成的完整宏块数
func jxrPackUpsampledRGBA8Row(args *jxrUpsampleRowArgs) int {
	if p, ok := jxrBuildUpsampleRowParams(args, 1); ok {
		return jxrPackUpsampledRGBA8RowNEON(&p)
	}
	return jxrPackUpsampledRGBA8RowScalar(args)
}

// jxrPackUpsampledRGBPlanarRow 融合执行子采样宏块行的色度上采样、YCoCg逆变换并写入三平面十六位切片，使用ARM64 NEON路径
// 入参: args 子采样宏块行参数
// 返回: int 已安全完成的完整宏块数
func jxrPackUpsampledRGBPlanarRow(args *jxrUpsampleRowArgs) int {
	if p, ok := jxrBuildUpsampleRowParams(args, 2); ok {
		return jxrPackUpsampledRGBPlanarRowNEON(&p)
	}
	return jxrPackUpsampledRGBPlanarRowScalar(args)
}

// jxrPackUpsampledRGBNRGBA64Row 融合执行子采样宏块行的色度上采样、YCoCg逆变换与大端NRGBA64打包，使用ARM64 NEON路径
// 入参: args 子采样宏块行参数
// 返回: int 已安全完成的完整宏块数
func jxrPackUpsampledRGBNRGBA64Row(args *jxrUpsampleRowArgs) int {
	if p, ok := jxrBuildUpsampleRowParams(args, 3); ok {
		return jxrPackUpsampledRGBNRGBA64RowNEON(&p)
	}
	return jxrPackUpsampledRGBNRGBA64RowScalar(args)
}
