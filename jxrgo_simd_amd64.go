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

//go:build amd64 && !purego

package jxrgo

import "encoding/binary"

// init 在amd64平台通过零依赖CPUID与XGETBV探测OS与CPU的AVX2支持状态
func init() {
	jxrUseAVX2 = jxrDetectAVX2()
}

// jxrDetectAVX2 使用CPUID与XGETBV指令探测当前处理器及操作系统是否完整支持AVX2
// 返回: bool 支持AVX2时为真
func jxrDetectAVX2() bool

// jxrInverse4Int32AVX2 使用AVX2指令原地执行单个四乘四块的纯三十二位整数逆变换
// 入参: v 处于安全范围的十六个三十二位变换系数指针
//
//go:noescape
func jxrInverse4Int32AVX2(v *[16]int32)

// jxrInverse4Batch8Int32AVX2 使用AVX2八路并发校验并执行八个连续四乘四块的整数逆变换
// 入参: dst 目标样本首元素指针, src 源高通首元素指针, dc 八个低通重建值首元素指针, limit 安全上界偏移
// 返回: bool 全部八块均在安全范围内并完成写入时为真
//
//go:noescape
func jxrInverse4Batch8Int32AVX2(dst, src, dc *int32, limit uint32) bool

// jxrForward4Int32AVX2 使用AVX2指令原地执行单个四乘四块的纯三十二位整数正变换
// 入参: v 处于安全范围的十六个三十二位样本指针
//
//go:noescape
func jxrForward4Int32AVX2(v *[16]int32)

// jxrForward4Batch8Int32AVX2 使用AVX2八路并发校验并执行八个连续四乘四块的整数正变换
// 入参: dst 目标系数首元素指针, src 源样本首元素指针, dc 非空时接收八个直流并将目标块首位置零, limit 安全上界偏移
// 返回: bool 全部八块均在安全范围内并完成写入时为真
//
//go:noescape
func jxrForward4Batch8Int32AVX2(dst, src, dc *int32, limit uint32) bool

// jxrOverlap4x4Int32AVX2 使用AVX2指令原地执行单个四乘四块的纯三十二位重叠后滤波
// 入参: v 处于安全范围的十六个三十二位输入值指针
//
//go:noescape
func jxrOverlap4x4Int32AVX2(v *[16]int32)

// jxrOverlap4x4PatchInt32AVX2 使用AVX2指令直接对四个二乘二微块执行安全检测与原地重叠后滤波
// 入参: s00, s01, s10, s11 四个二乘二微块起始元素指针, limit 安全上界偏移
// 返回: bool 处于安全范围内并完成原地写入时为真
//
//go:noescape
func jxrOverlap4x4PatchInt32AVX2(s00, s01, s10, s11 *int32, limit uint32) bool

// jxrOverlap4x4BandInt32AVX2 使用AVX2单次调用扫完一整行条带的全部安全四乘四重叠后滤波块，遇超界块立即停止返回已完成块数
// 入参: topBase 上半行首宏块基址指针, botBase 下半行首宏块基址指针, strideBytes 宏块字节步长, startSub 起始子块号, blocksPerMB 每宏块子块数, count 总块数, limit 安全上界偏移
// 返回: int 已成功完成的重叠块数
//
//go:noescape
func jxrOverlap4x4BandInt32AVX2(topBase, botBase *int32, strideBytes, startSub, blocksPerMB, count int, limit uint32) int

// jxrOverlap2x2BandInt32AVX2 使用AVX2四路向量化扫描整行子采样色度二乘二重叠后滤波条带，遇超界块立即停止返回已完成块数
// 入参: top 上行首宏块指针, bot 下行首宏块指针, strideBytes 宏块字节步长, count 总块数, limit 安全上界偏移
// 返回: int 已成功完成的色度重叠块数
//
//go:noescape
func jxrOverlap2x2BandInt32AVX2(top, bot *int32, strideBytes, count int, limit uint32) int

// jxrPrefilter4x4Int32AVX2 使用AVX2指令原地执行单个四乘四块的纯三十二位重叠预滤波
// 入参: v 处于安全范围的十六个三十二位输入值指针
//
//go:noescape
func jxrPrefilter4x4Int32AVX2(v *[16]int32)

// jxrPrefilter4x4PatchInt32AVX2 使用AVX2指令直接对四个二乘二微块执行安全检测与原地重叠预滤波
// 入参: s00, s01, s10, s11 四个二乘二微块起始元素指针, limit 安全上界偏移
// 返回: bool 处于安全范围内并完成原地写入时为真
//
//go:noescape
func jxrPrefilter4x4PatchInt32AVX2(s00, s01, s10, s11 *int32, limit uint32) bool

// jxrPrefilter4x4BandInt32AVX2 使用AVX2单次调用扫完一整行条带的全部安全四乘四重叠预滤波块，遇超界块立即停止返回已完成块数
// 入参: topBase 上半行首宏块基址指针, botBase 下半行首宏块基址指针, strideBytes 宏块字节步长, startSub 起始子块号, blocksPerMB 每宏块子块数, count 总块数, limit 安全上界偏移
// 返回: int 已成功完成的重叠块数
//
//go:noescape
func jxrPrefilter4x4BandInt32AVX2(topBase, botBase *int32, strideBytes, startSub, blocksPerMB, count int, limit uint32) int

// jxrPrefilter2x2BandInt32AVX2 使用AVX2四路向量化扫描整行子采样色度二乘二重叠预滤波条带，遇超界块立即停止返回已完成块数
// 入参: top 上行首宏块指针, bot 下行首宏块指针, strideBytes 宏块字节步长, count 总块数, limit 安全上界偏移
// 返回: int 已成功完成的色度重叠块数
//
//go:noescape
func jxrPrefilter2x2BandInt32AVX2(top, bot *int32, strideBytes, count int, limit uint32) int

// jxrPackGrayPlanar8AVX2 使用AVX2指令将同宏块相邻两微块共八像素安全打包为单平面无符号十六位样本
// 入参: src 首微块起始元素指针, dst0 目标平面切片首元素指针, offRound 偏置与舍入之和, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
//
//go:noescape
func jxrPackGrayPlanar8AVX2(src *int32, dst0 *uint16, offRound, high int32, scale uint32) bool

// jxrPackRGBPlanar8AVX2 使用AVX2指令将同宏块相邻两微块共八像素执行YCoCg到RGB逆变换并写入三平面
// 入参: src 首微块分量零起始元素指针, dst0, dst1, dst2 三个目标平面首元素指针, offRound 偏置与舍入之和, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
//
//go:noescape
func jxrPackRGBPlanar8AVX2(src *int32, dst0, dst1, dst2 *uint16, offRound, high int32, scale uint32) bool

// jxrPackCMYKPlanar8AVX2 使用AVX2指令将同宏块相邻两微块共八像素执行YUVK到CMYK逆变换并写入四平面
// 入参: src 首微块分量零起始元素指针, dst0, dst1, dst2, dst3 四个目标平面首元素指针, halfOff 半偏置, round 舍入量, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
//
//go:noescape
func jxrPackCMYKPlanar8AVX2(src *int32, dst0, dst1, dst2, dst3 *uint16, halfOff, round, high int32, scale uint32) bool

// jxrPackGray8AVX2 使用AVX2指令将同宏块相邻两微块共八像素安全打包为八位灰度字节
// 入参: src 首微块起始元素指针, dst 目标字节首元素指针, offRound 偏置与舍入之和, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
//
//go:noescape
func jxrPackGray8AVX2(src *int32, dst *byte, offRound int32, scale uint32) bool

// jxrPackRGB8AVX2 使用AVX2指令将同宏块相邻两微块共八像素执行YCoCg到RGB逆变换并交织写入八位不透明RGBA字节
// 入参: src 首微块分量零起始元素指针, dst 目标字节首元素指针, offRound 偏置与舍入之和, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
//
//go:noescape
func jxrPackRGB8AVX2(src *int32, dst *byte, offRound int32, scale uint32) bool

// jxrPackRGBA8AVX2 使用AVX2指令将同宏块相邻两微块共八像素及透明度执行YCoCg到RGB逆变换并交织写入八位非预乘RGBA字节
// 入参: src 主平面首微块分量零起始元素指针, alpha 透明度首微块起始元素指针, dst 目标字节首元素指针, offRound 主平面偏置与舍入之和, aOffRound 透明度偏置与舍入之和, scale 主平面右移位数, aScale 透明度右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
//
//go:noescape
func jxrPackRGBA8AVX2(src, alpha *int32, dst *byte, offRound, aOffRound int32, scale, aScale uint32) bool

// jxrPackCMYK8NRGBA64AVX2 使用AVX2指令将同宏块相邻两微块共八像素执行YUVK到CMYK逆变换并写入大端十六位NRGBA64字节
// 入参: src 首微块分量零起始元素指针, dst 目标字节首元素指针, halfOff 半偏置, round 舍入量, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
//
//go:noescape
func jxrPackCMYK8NRGBA64AVX2(src *int32, dst *byte, halfOff, round int32, scale uint32) bool

// jxrPackRGB16NRGBA64AVX2 使用AVX2指令对同宏块相邻两微块共八像素执行YCoCg到RGB逆变换并写入大端十六位NRGBA64字节
// 入参: src 首微块分量零起始元素指针, dst 目标字节首元素指针, offRound 偏置与舍入之和, high 裁剪上限, scale 右移位数, scale8 非零时按八位重复扩展至十六位
// 返回: bool 全部输入处于安全范围内并完成写入时为真
//
//go:noescape
func jxrPackRGB16NRGBA64AVX2(src *int32, dst *byte, offRound, high int32, scale, scale8 uint32) bool

// jxrPackUpsampledRGB8RowAVX2 使用AVX2指令融合执行子采样宏块行的色度上采样、YCoCg逆变换与不透明RGBA8打包
// 入参: p 已校验边界的子采样宏块行参数指针
// 返回: int 已安全完成的完整宏块数
//
//go:noescape
func jxrPackUpsampledRGB8RowAVX2(p *jxrUpsampleRowParams) int

// jxrPackUpsampledRGBA8RowAVX2 使用AVX2指令融合执行子采样宏块行的色度上采样、YCoCg逆变换与含透明度NRGBA8打包
// 入参: p 已校验边界的子采样宏块行参数指针
// 返回: int 已安全完成的完整宏块数
//
//go:noescape
func jxrPackUpsampledRGBA8RowAVX2(p *jxrUpsampleRowParams) int

// jxrPackUpsampledRGBPlanarRowAVX2 使用AVX2指令融合执行子采样宏块行的色度上采样、YCoCg逆变换并写入三平面十六位样本
// 入参: p 已校验边界的子采样宏块行参数指针
// 返回: int 已安全完成的完整宏块数
//
//go:noescape
func jxrPackUpsampledRGBPlanarRowAVX2(p *jxrUpsampleRowParams) int

// jxrPackUpsampledRGBNRGBA64RowAVX2 使用AVX2指令融合执行子采样宏块行的色度上采样、YCoCg逆变换与大端NRGBA64打包
// 入参: p 已校验边界的子采样宏块行参数指针
// 返回: int 已安全完成的完整宏块数
//
//go:noescape
func jxrPackUpsampledRGBNRGBA64RowAVX2(p *jxrUpsampleRowParams) int

// jxrICCFast8LinearRowAVX2 使用AVX2指令执行八位矩阵曲线ICC整行预乘列累加并写入线性scRGB浮点切片
// 入参: p 已校验边界的八位ICC整行转换参数指针
//
//go:noescape
func jxrICCFast8LinearRowAVX2(p *jxrICCFast8RowParams)

// jxrICCFast8NRGBA8RowAVX2 使用AVX2指令执行八位矩阵曲线ICC整行预乘列累加与精确位索引八位sRGB编码
// 入参: p 已校验边界的八位ICC整行转换参数指针
//
//go:noescape
func jxrICCFast8NRGBA8RowAVX2(p *jxrICCFast8RowParams)

// jxrICCFast8NRGBA64RowAVX2 使用AVX2指令执行八位矩阵曲线ICC整行预乘列累加与十六位sRGB查表编码，模糊带像素记录至slowIdx
// 入参: p 已校验边界的八位ICC整行转换参数指针
// 返回: int 本轮已处理的像素数量
//
//go:noescape
func jxrICCFast8NRGBA64RowAVX2(p *jxrICCFast8RowParams) int

// jxrMat3RowF64AVX2 使用AVX2指令四路并行原地执行双精度三通道3x3矩阵乘
// 入参: p 双精度三通道与矩阵参数指针
// 返回: int64 向量主循环已完成处理的元素数
//
//go:noescape
func jxrMat3RowF64AVX2(p *jxrMat3RowF64Params) int64

// jxrEvalCLUT3DRowAVX2 使用AVX2指令对三维整数ICC查找表执行整行四面体插值
// 入参: p 已校验边界的三维CLUT整行插值参数指针
//
//go:noescape
func jxrEvalCLUT3DRowAVX2(p *jxrCLUTRowParams)

// jxrEvalCLUT4DRowAVX2 使用AVX2指令对四维整数ICC查找表执行整行轴零线性加三轴四面体插值
// 入参: p 已校验边界的四维CLUT整行插值参数指针
//
//go:noescape
func jxrEvalCLUT4DRowAVX2(p *jxrCLUTRowParams)

// jxrInverse4Int32 执行单个四乘四块的纯三十二位逆变换，优先分派至AVX2路径
// 入参: v 处于安全范围的十六个三十二位变换系数指针
func jxrInverse4Int32(v *[16]int32) {
	if jxrUseAVX2 {
		jxrInverse4Int32AVX2(v)
		return
	}
	jxrInverse4Int32Scalar(v)
}

// jxrInverse4Batch8Int32 校验并执行八个连续四乘四块的纯三十二位逆变换，优先分派至AVX2路径
// 入参: dst 长度不少于一百二十八的目标切片, src 长度不少于一百二十八的源高通切片, dc 长度不少于八的低通切片, longWord 是否使用三十二位范围
// 返回: bool 全部八块均处于安全范围内并完成写入时为真
func jxrInverse4Batch8Int32(dst, src, dc []int32, longWord bool) bool {
	_ = dst[127]
	_ = src[127]
	_ = dc[7]
	if jxrUseAVX2 {
		return jxrInverse4Batch8Int32AVX2(&dst[0], &src[0], &dc[0], jxrSafeLimitInt32(longWord))
	}
	return jxrInverse4BatchScalar(dst, src, dc, 8, longWord)
}

// jxrInverse4Batch4Int32 校验并执行四个连续四乘四块的纯三十二位逆变换
// 入参: dst 长度不少于六十四的目标切片, src 长度不少于六十四的源高通切片, dc 长度不少于四的低通切片, longWord 是否使用三十二位范围
// 返回: bool 全部四块均处于安全范围内并完成写入时为真
func jxrInverse4Batch4Int32(dst, src, dc []int32, longWord bool) bool {
	_ = dst[63]
	_ = src[63]
	_ = dc[3]
	return jxrInverse4BatchScalar(dst, src, dc, 4, longWord)
}

// jxrForward4Int32 执行单个四乘四块的纯三十二位正变换，优先分派至AVX2路径
// 入参: v 处于安全范围的十六个三十二位样本指针
func jxrForward4Int32(v *[16]int32) {
	if jxrUseAVX2 {
		jxrForward4Int32AVX2(v)
		return
	}
	jxrForward4Int32Scalar(v)
}

// jxrForward4Batch8Int32 校验并执行八个连续四乘四块的纯三十二位正变换，优先分派至AVX2路径
// 入参: dst 长度不少于一百二十八的目标切片, src 长度不少于一百二十八的源样本切片, dc 非空时长度不少于八并接收各块直流, longWord 是否使用三十二位范围
// 返回: bool 全部八块均处于安全范围内并完成写入时为真
func jxrForward4Batch8Int32(dst, src, dc []int32, longWord bool) bool {
	_ = dst[127]
	_ = src[127]
	var dcPtr *int32
	if dc != nil {
		_ = dc[7]
		dcPtr = &dc[0]
	}
	if jxrUseAVX2 {
		return jxrForward4Batch8Int32AVX2(&dst[0], &src[0], dcPtr, jxrSafeLimitInt32(longWord))
	}
	return jxrForward4BatchScalar(dst, src, dc, 8, longWord)
}

// jxrForward4Batch4Int32 校验并执行四个连续四乘四块的纯三十二位正变换
// 入参: dst 长度不少于六十四的目标切片, src 长度不少于六十四的源样本切片, dc 非空时长度不少于四并接收各块直流, longWord 是否使用三十二位范围
// 返回: bool 全部四块均处于安全范围内并完成写入时为真
func jxrForward4Batch4Int32(dst, src, dc []int32, longWord bool) bool {
	_ = dst[63]
	_ = src[63]
	if dc != nil {
		_ = dc[3]
	}
	return jxrForward4BatchScalar(dst, src, dc, 4, longWord)
}

// jxrOverlap4x4Int32 执行单个四乘四块的纯三十二位重叠后滤波，优先分派至AVX2路径
// 入参: v 处于安全范围的十六个三十二位输入值指针
func jxrOverlap4x4Int32(v *[16]int32) {
	if jxrUseAVX2 {
		jxrOverlap4x4Int32AVX2(v)
		return
	}
	jxrOverlap4x4Int32Scalar(v)
}

// jxrOverlap4x4PatchInt32 对四个二乘二微块执行安全检测与纯三十二位原地重叠后滤波，优先分派至AVX2路径
// 入参: s00, s01, s10, s11 四个长度不少于六的三十二位子块切片, longWord 是否使用三十二位范围
// 返回: bool 处于安全范围内并完成原地滤波时为真
func jxrOverlap4x4PatchInt32(s00, s01, s10, s11 []int32, longWord bool) bool {
	_ = s00[5]
	_ = s01[5]
	_ = s10[5]
	_ = s11[5]
	if jxrUseAVX2 {
		return jxrOverlap4x4PatchInt32AVX2(&s00[0], &s01[0], &s10[0], &s11[0], jxrSafeLimitInt32(longWord))
	}
	return jxrOverlap4x4PatchInt32Scalar(s00, s01, s10, s11, longWord)
}

// jxrOverlap4x4BandInt32 校验首末边界后单次调用AVX2扫完整行四乘四重叠后滤波条带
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
	if jxrUseAVX2 {
		return jxrOverlap4x4BandInt32AVX2(&topBase[0], &botBase[0], stride*4, startSub, blocksPerMB, count, jxrSafeLimitInt32(longWord))
	}
	return jxrOverlap4x4BandInt32Scalar(topBase, botBase, stride, startSub, blocksPerMB, count, longWord)
}

// jxrOverlap2x2BandInt32 校验首末边界后调用AVX2扫完整行子采样色度二乘二重叠后滤波条带
// 入参: top 上行首宏块切片, bot 下行首宏块切片, stride 宏块步长, count 总块数, longWord 是否使用三十二位范围
// 返回: int 已完成的色度重叠块数
func jxrOverlap2x2BandInt32(top, bot []int32, stride, count int, longWord bool) int {
	if count <= 0 || stride < 2 {
		return 0
	}
	_ = top[count*stride]
	_ = bot[count*stride]
	if jxrUseAVX2 {
		return jxrOverlap2x2BandInt32AVX2(&top[0], &bot[0], stride*4, count, jxrSafeLimitInt32(longWord))
	}
	return jxrOverlap2x2BandInt32Scalar(top, bot, stride, count, longWord)
}

// jxrPrefilter4x4Int32 执行单个四乘四块的纯三十二位重叠预滤波，优先分派至AVX2路径
// 入参: v 处于安全范围的十六个三十二位输入值指针
func jxrPrefilter4x4Int32(v *[16]int32) {
	if jxrUseAVX2 {
		jxrPrefilter4x4Int32AVX2(v)
		return
	}
	jxrPrefilter4x4Int32Scalar(v)
}

// jxrPrefilter4x4PatchInt32 对四个二乘二微块执行安全检测与纯三十二位原地重叠预滤波，优先分派至AVX2路径
// 入参: s00, s01, s10, s11 四个长度不少于六的三十二位子块切片, longWord 是否使用三十二位范围
// 返回: bool 处于安全范围内并完成原地滤波时为真
func jxrPrefilter4x4PatchInt32(s00, s01, s10, s11 []int32, longWord bool) bool {
	_ = s00[5]
	_ = s01[5]
	_ = s10[5]
	_ = s11[5]
	if jxrUseAVX2 {
		return jxrPrefilter4x4PatchInt32AVX2(&s00[0], &s01[0], &s10[0], &s11[0], jxrSafeLimitInt32(longWord))
	}
	return jxrPrefilter4x4PatchInt32Scalar(s00, s01, s10, s11, longWord)
}

// jxrPrefilter4x4BandInt32 校验首末边界后单次调用AVX2扫完整行四乘四重叠预滤波条带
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
	if jxrUseAVX2 {
		return jxrPrefilter4x4BandInt32AVX2(&topBase[0], &botBase[0], stride*4, startSub, blocksPerMB, count, jxrSafeLimitInt32(longWord))
	}
	return jxrPrefilter4x4BandInt32Scalar(topBase, botBase, stride, startSub, blocksPerMB, count, longWord)
}

// jxrPrefilter2x2BandInt32 校验首末边界后调用AVX2扫完整行子采样色度二乘二重叠预滤波条带
// 入参: top 上行首宏块切片, bot 下行首宏块切片, stride 宏块步长, count 总块数, longWord 是否使用三十二位范围
// 返回: int 已完成的色度重叠块数
func jxrPrefilter2x2BandInt32(top, bot []int32, stride, count int, longWord bool) int {
	if count <= 0 || stride < 2 {
		return 0
	}
	_ = top[count*stride]
	_ = bot[count*stride]
	if jxrUseAVX2 {
		return jxrPrefilter2x2BandInt32AVX2(&top[0], &bot[0], stride*4, count, jxrSafeLimitInt32(longWord))
	}
	return jxrPrefilter2x2BandInt32Scalar(top, bot, stride, count, longWord)
}

// jxrPackGrayPlanar8 将同宏块相邻两微块共八像素安全打包为单平面无符号十六位样本，优先分派至AVX2路径
// 入参: src 首微块起始切片, dst 目标平面切片, offRound 偏置与舍入之和, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackGrayPlanar8(src []int32, dst []uint16, offRound, high int32, scale uint8) bool {
	_ = src[19]
	_ = dst[7]
	if jxrUseAVX2 {
		return jxrPackGrayPlanar8AVX2(&src[0], &dst[0], offRound, high, uint32(scale))
	}
	return jxrPackGrayPlanar8Scalar(src, dst, offRound, high, scale)
}

// jxrPackRGBPlanar8 将同宏块相邻两微块共八像素执行YCoCg到RGB逆变换并写入三平面，优先分派至AVX2路径
// 入参: src 首微块分量零起始切片, d0, d1, d2 三个目标平面切片, offRound 偏置与舍入之和, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGBPlanar8(src []int32, d0, d1, d2 []uint16, offRound, high int32, scale uint8) bool {
	_ = src[531]
	_ = d0[7]
	_ = d1[7]
	_ = d2[7]
	if jxrUseAVX2 {
		return jxrPackRGBPlanar8AVX2(&src[0], &d0[0], &d1[0], &d2[0], offRound, high, uint32(scale))
	}
	return jxrPackRGBPlanar8Scalar(src, d0, d1, d2, offRound, high, scale)
}

// jxrPackCMYKPlanar8 将同宏块相邻两微块共八像素执行YUVK到CMYK逆变换并写入四平面，优先分派至AVX2路径
// 入参: src 首微块分量零起始切片, d0, d1, d2, d3 四个目标平面切片, halfOff 半偏置, round 舍入量, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackCMYKPlanar8(src []int32, d0, d1, d2, d3 []uint16, halfOff, round, high int32, scale uint8) bool {
	_ = src[787]
	_ = d0[7]
	_ = d1[7]
	_ = d2[7]
	_ = d3[7]
	if jxrUseAVX2 {
		return jxrPackCMYKPlanar8AVX2(&src[0], &d0[0], &d1[0], &d2[0], &d3[0], halfOff, round, high, uint32(scale))
	}
	return jxrPackCMYKPlanar8Scalar(src, d0, d1, d2, d3, halfOff, round, high, scale)
}

// jxrPackGrayPlanar4 将单个四像素微块安全打包为单平面无符号十六位样本
// 入参: src 源样本切片, dst 目标平面切片, offRound 偏置与舍入之和, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackGrayPlanar4(src []int32, dst []uint16, offRound, high int32, scale uint8) bool {
	_ = src[3]
	_ = dst[3]
	return jxrPackGrayPlanar4Scalar(src, dst, offRound, high, scale)
}

// jxrPackRGBPlanar4 将单个四像素微块执行YCoCg到RGB逆变换并写入三平面
// 入参: s0, s1, s2 三分量源样本切片, d0, d1, d2 三个目标平面切片, offRound 偏置与舍入之和, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGBPlanar4(s0, s1, s2 []int32, d0, d1, d2 []uint16, offRound, high int32, scale uint8) bool {
	_ = s0[3]
	_ = s1[3]
	_ = s2[3]
	_ = d0[3]
	_ = d1[3]
	_ = d2[3]
	return jxrPackRGBPlanar4Scalar(s0, s1, s2, d0, d1, d2, offRound, high, scale)
}

// jxrPackCMYKPlanar4 将单个四像素微块执行YUVK到CMYK逆变换并写入四平面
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
	return jxrPackCMYKPlanar4Scalar(s0, s1, s2, s3, d0, d1, d2, d3, halfOff, round, high, scale)
}

// jxrPackGray8 将同宏块相邻两微块共八像素安全打包为八位灰度字节，优先分派至AVX2路径
// 入参: src 首微块起始切片, dst 目标字节切片, offRound 偏置与舍入之和, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackGray8(src []int32, dst []byte, offRound int32, scale uint8) bool {
	_ = src[19]
	_ = dst[7]
	if jxrUseAVX2 {
		return jxrPackGray8AVX2(&src[0], &dst[0], offRound, uint32(scale))
	}
	return jxrPackGray8Scalar(src, dst, offRound, scale)
}

// jxrPackRGB8 将同宏块相邻两微块共八像素执行YCoCg到RGB逆变换并交织写入八位不透明RGBA字节，优先分派至AVX2路径
// 入参: src 首微块分量零起始切片, dst 目标字节切片, offRound 偏置与舍入之和, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGB8(src []int32, dst []byte, offRound int32, scale uint8) bool {
	_ = src[531]
	_ = dst[31]
	if jxrUseAVX2 {
		return jxrPackRGB8AVX2(&src[0], &dst[0], offRound, uint32(scale))
	}
	return jxrPackRGB8Scalar(src, dst, offRound, scale)
}

// jxrPackRGBA8 将同宏块相邻两微块共八像素及透明度执行YCoCg到RGB逆变换并交织写入八位非预乘RGBA字节，优先分派至AVX2路径
// 入参: src 主平面首微块分量零起始切片, alpha 透明度首微块起始切片, dst 目标字节切片, offRound 主平面偏置与舍入之和, aOffRound 透明度偏置与舍入之和, scale 主平面右移位数, aScale 透明度右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGBA8(src, alpha []int32, dst []byte, offRound, aOffRound int32, scale, aScale uint8) bool {
	_ = src[531]
	_ = alpha[19]
	_ = dst[31]
	if jxrUseAVX2 {
		return jxrPackRGBA8AVX2(&src[0], &alpha[0], &dst[0], offRound, aOffRound, uint32(scale), uint32(aScale))
	}
	return jxrPackRGBA8Scalar(src, alpha, dst, offRound, aOffRound, scale, aScale)
}

// jxrPackGray4 将单个四像素微块安全打包为八位灰度字节
// 入参: src 源样本切片, dst 目标字节切片, offRound 偏置与舍入之和, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackGray4(src []int32, dst []byte, offRound int32, scale uint8) bool {
	_ = src[3]
	_ = dst[3]
	return jxrPackGray4Scalar(src, dst, offRound, scale)
}

// jxrPackRGB4 将单个四像素微块执行YCoCg到RGB逆变换并交织写入八位不透明RGBA字节
// 入参: s0, s1, s2 三分量源样本切片, dst 目标字节切片, offRound 偏置与舍入之和, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGB4(s0, s1, s2 []int32, dst []byte, offRound int32, scale uint8) bool {
	_ = s0[3]
	_ = s1[3]
	_ = s2[3]
	_ = dst[15]
	return jxrPackRGB4Scalar(s0, s1, s2, dst, offRound, scale)
}

// jxrPackRGBA4 将单个四像素微块及透明度执行YCoCg到RGB逆变换并交织写入八位非预乘RGBA字节
// 入参: s0, s1, s2, a 四分量源样本切片, dst 目标字节切片, offRound 主平面偏置与舍入之和, aOffRound 透明度偏置与舍入之和, scale 主平面右移位数, aScale 透明度右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGBA4(s0, s1, s2, a []int32, dst []byte, offRound, aOffRound int32, scale, aScale uint8) bool {
	_ = s0[3]
	_ = s1[3]
	_ = s2[3]
	_ = a[3]
	_ = dst[15]
	return jxrPackRGBA4Scalar(s0, s1, s2, a, dst, offRound, aOffRound, scale, aScale)
}

// jxrPackCMYK8NRGBA64 将同宏块相邻两微块共八像素执行YUVK到CMYK逆变换并写入大端十六位NRGBA64字节，优先分派至AVX2路径
// 入参: src 首微块分量零起始切片, dst 目标字节切片, halfOff 半偏置, round 舍入量, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackCMYK8NRGBA64(src []int32, dst []byte, halfOff, round int32, scale uint8) bool {
	_ = src[787]
	_ = dst[63]
	if jxrUseAVX2 {
		return jxrPackCMYK8NRGBA64AVX2(&src[0], &dst[0], halfOff, round, uint32(scale))
	}
	return jxrPackCMYK8NRGBA64Scalar(src, dst, halfOff, round, scale)
}

// jxrPackRGB16NRGBA64 对同宏块相邻两微块共八像素执行YCoCg到RGB逆变换并写入大端十六位NRGBA64字节，优先分派至AVX2路径
// 入参: src 首微块分量零起始切片, dst 目标字节切片, offRound 偏置与舍入之和, high 裁剪上限, scale 右移位数, scale8 是否按八位重复扩展至十六位
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGB16NRGBA64(src []int32, dst []byte, offRound, high int32, scale uint8, scale8 bool) bool {
	_ = src[531]
	_ = dst[63]
	if jxrUseAVX2 {
		var s8 uint32
		if scale8 {
			s8 = 1
		}
		return jxrPackRGB16NRGBA64AVX2(&src[0], &dst[0], offRound, high, uint32(scale), s8)
	}
	return jxrPackRGB16NRGBA64Scalar(src, dst, offRound, high, scale, scale8)
}

// jxrPackUpsampledRGB8Row 融合执行子采样宏块行的色度上采样、YCoCg逆变换与不透明RGBA8打包，优先分派至AVX2路径
// 入参: args 子采样宏块行参数
// 返回: int 已安全完成的完整宏块数
func jxrPackUpsampledRGB8Row(args *jxrUpsampleRowArgs) int {
	if jxrUseAVX2 {
		if p, ok := jxrBuildUpsampleRowParams(args, 0); ok {
			return jxrPackUpsampledRGB8RowAVX2(&p)
		}
	}
	return jxrPackUpsampledRGB8RowScalar(args)
}

// jxrPackUpsampledRGBA8Row 融合执行子采样宏块行的色度上采样、YCoCg逆变换与含透明度NRGBA8打包，优先分派至AVX2路径
// 入参: args 子采样宏块行参数
// 返回: int 已安全完成的完整宏块数
func jxrPackUpsampledRGBA8Row(args *jxrUpsampleRowArgs) int {
	if jxrUseAVX2 {
		if p, ok := jxrBuildUpsampleRowParams(args, 1); ok {
			return jxrPackUpsampledRGBA8RowAVX2(&p)
		}
	}
	return jxrPackUpsampledRGBA8RowScalar(args)
}

// jxrPackUpsampledRGBPlanarRow 融合执行子采样宏块行的色度上采样、YCoCg逆变换并写入三平面十六位切片，优先分派至AVX2路径
// 入参: args 子采样宏块行参数
// 返回: int 已安全完成的完整宏块数
func jxrPackUpsampledRGBPlanarRow(args *jxrUpsampleRowArgs) int {
	if jxrUseAVX2 {
		if p, ok := jxrBuildUpsampleRowParams(args, 2); ok {
			return jxrPackUpsampledRGBPlanarRowAVX2(&p)
		}
	}
	return jxrPackUpsampledRGBPlanarRowScalar(args)
}

// jxrPackUpsampledRGBNRGBA64Row 融合执行子采样宏块行的色度上采样、YCoCg逆变换与大端NRGBA64打包，优先分派至AVX2路径
// 入参: args 子采样宏块行参数
// 返回: int 已安全完成的完整宏块数
func jxrPackUpsampledRGBNRGBA64Row(args *jxrUpsampleRowArgs) int {
	if jxrUseAVX2 {
		if p, ok := jxrBuildUpsampleRowParams(args, 3); ok {
			return jxrPackUpsampledRGBNRGBA64RowAVX2(&p)
		}
	}
	return jxrPackUpsampledRGBNRGBA64RowScalar(args)
}

// jxrICCFast8LinearRow 将整行八位RGB经预乘列矩阵转换为线性scRGB浮点切片，优先分派至AVX2路径
// 入参: f 预乘列查找表指针, r0, g0, b0 源三通道切片, a0 可选透明度切片, step 像素步长, width 行宽, dst 目标线性浮点切片
func jxrICCFast8LinearRow(f *jxrICCMatrixFast8, r0, g0, b0, a0 []uint16, step, width int, dst []float64) {
	if width <= 0 {
		return
	}
	if jxrUseAVX2 {
		var aPtr *uint16
		if a0 != nil {
			aPtr = &a0[0]
		}
		p := jxrICCFast8RowParams{
			rSrc:      &r0[0],
			gSrc:      &g0[0],
			bSrc:      &b0[0],
			aSrc:      aPtr,
			rCol:      &f.rCol[0][0],
			gCol:      &f.gCol[0][0],
			bCol:      &f.bCol[0][0],
			byteToF64: &jxrByteToFloat64[0],
			dstFloats: &dst[0],
			stepBytes: int64(step) * 2,
			width:     int64(width),
		}
		jxrICCFast8LinearRowAVX2(&p)
		return
	}
	jxrICCFast8LinearRowScalar(f, r0, g0, b0, a0, step, width, dst)
}

// jxrICCFast8NRGBA8Row 将整行八位RGB经预乘列矩阵转换为八位非预乘NRGBA字节，优先分派至AVX2路径
// 入参: f 预乘列查找表指针, r0, g0, b0 源三通道切片, a0 可选透明度切片, step 像素步长, width 行宽, dst 目标八位RGBA字节切片
func jxrICCFast8NRGBA8Row(f *jxrICCMatrixFast8, r0, g0, b0, a0 []uint16, step, width int, dst []byte) {
	if width <= 0 {
		return
	}
	if jxrUseAVX2 {
		var aPtr *uint16
		if a0 != nil {
			aPtr = &a0[0]
		}
		p := jxrICCFast8RowParams{
			rSrc:       &r0[0],
			gSrc:       &g0[0],
			bSrc:       &b0[0],
			aSrc:       aPtr,
			rCol:       &f.rCol[0][0],
			gCol:       &f.gCol[0][0],
			bCol:       &f.bCol[0][0],
			lut8Base:   &srgbLinear8Base[0],
			lut8Thresh: &srgbLinear8Thresh[0],
			dstBytes:   &dst[0],
			stepBytes:  int64(step) * 2,
			width:      int64(width),
		}
		jxrICCFast8NRGBA8RowAVX2(&p)
		return
	}
	jxrICCFast8NRGBA8RowScalar(f, r0, g0, b0, a0, step, width, dst)
}

// jxrICCFast8NRGBA64Row 将整行八位RGB经预乘列矩阵转换为大端十六位NRGBA64字节，优先分派至AVX2路径并零误差修补模糊带像素
// 入参: f 预乘列查找表指针, r0, g0, b0 源三通道切片, a0 可选透明度切片, step 像素步长, width 行宽, dst 目标十六位大端RGBA字节切片
func jxrICCFast8NRGBA64Row(f *jxrICCMatrixFast8, r0, g0, b0, a0 []uint16, step, width int, dst []byte) {
	if width <= 0 {
		return
	}
	if jxrUseAVX2 {
		var slow [64]int32
		rCol, gCol, bCol := &f.rCol, &f.gCol, &f.bCol
		for off := 0; off < width; {
			siBase := off * step
			var aPtr *uint16
			if a0 != nil {
				aPtr = &a0[siBase]
			}
			p := jxrICCFast8RowParams{
				rSrc:      &r0[siBase],
				gSrc:      &g0[siBase],
				bSrc:      &b0[siBase],
				aSrc:      aPtr,
				rCol:      &f.rCol[0][0],
				gCol:      &f.gCol[0][0],
				bCol:      &f.bCol[0][0],
				wordLUT:   &srgbLinearWordLUT[0],
				dstBytes:  &dst[off*8],
				slowIdx:   &slow[0],
				stepBytes: int64(step) * 2,
				width:     int64(width - off),
				slowCap:   int64(len(slow)),
			}
			done := jxrICCFast8NRGBA64RowAVX2(&p)
			for k := range int(p.slowCount) {
				x := off + int(slow[k])
				si := x * step
				rc, gc, bc := &rCol[byte(r0[si])], &gCol[byte(g0[si])], &bCol[byte(b0[si])]
				rv := uint64(displayLinearWord((rc[0] + gc[0]) + bc[0]))
				gv := uint64(displayLinearWord((rc[1] + gc[1]) + bc[1]))
				bv := uint64(displayLinearWord((rc[2] + gc[2]) + bc[2]))
				av := uint64(0xffff)
				if a0 != nil {
					av = uint64(byte(a0[si])) * 0x0101
				}
				binary.BigEndian.PutUint64(dst[x*8:], rv<<48|gv<<32|bv<<16|av)
			}
			off += done
		}
		return
	}
	jxrICCFast8NRGBA64RowScalar(f, r0, g0, b0, a0, step, width, dst)
}

// jxrMat3RowF64 原地执行双精度三通道3x3矩阵乘，优先分派至AVX2路径
// 入参: x, y, z 待原地变换的三通道双精度切片, mat 三阶行优先变换矩阵指针, n 元素数量
func jxrMat3RowF64(x, y, z []float64, mat *[3][3]float64, n int) {
	if n <= 0 {
		return
	}
	if jxrUseAVX2 && n >= 4 {
		_ = x[n-1]
		_ = y[n-1]
		_ = z[n-1]
		p := jxrMat3RowF64Params{
			x: &x[0],
			y: &y[0],
			z: &z[0],
			n: int64(n),
			mat: [9]float64{
				mat[0][0], mat[0][1], mat[0][2],
				mat[1][0], mat[1][1], mat[1][2],
				mat[2][0], mat[2][1], mat[2][2],
			},
		}
		done := int(jxrMat3RowF64AVX2(&p))
		if done < n {
			jxrMat3RowF64Scalar(x[done:], y[done:], z[done:], mat, n-done)
		}
		return
	}
	jxrMat3RowF64Scalar(x, y, z, mat, n)
}

// jxrEvalCLUT3DRow 对三维整数ICC查找表执行整行四面体插值，优先分派至AVX2路径
// 入参: grid 已校验三维整数网格指针, in0, in1, in2 输入三通道切片, out0, out1, out2 输出三通道切片, n 像素数量
func jxrEvalCLUT3DRow(grid *jxrICCGrid, in0, in1, in2, out0, out1, out2 []float64, n int) {
	if n <= 0 {
		return
	}
	if jxrUseAVX2 && (grid.precision == 1 || grid.precision == 2) && len(grid.data) > 0 {
		_ = in0[n-1]
		_ = in1[n-1]
		_ = in2[n-1]
		_ = out0[n-1]
		_ = out1[n-1]
		_ = out2[n-1]
		p := jxrCLUTRowParams{
			in0:       &in0[0],
			in1:       &in1[0],
			in2:       &in2[0],
			out0:      &out0[0],
			out1:      &out1[0],
			out2:      &out2[0],
			data:      &grid.data[0],
			n:         int64(n),
			p0:        int64(grid.points[0]) - 1,
			p1:        int64(grid.points[1]) - 1,
			p2:        int64(grid.points[2]) - 1,
			s0:        int64(grid.strides[0]),
			s1:        int64(grid.strides[1]),
			s2:        int64(grid.strides[2]),
			precision: int64(grid.precision),
		}
		jxrEvalCLUT3DRowAVX2(&p)
		return
	}
	jxrEvalCLUT3DRowScalar(grid, in0, in1, in2, out0, out1, out2, n)
}

// jxrEvalCLUT4DRow 对四维整数ICC查找表执行整行轴零线性加三轴四面体插值，优先分派至AVX2路径
// 入参: grid 已校验四维整数网格指针, in0, in1, in2, in3 输入四通道切片, out0, out1, out2 输出三通道切片, n 像素数量
func jxrEvalCLUT4DRow(grid *jxrICCGrid, in0, in1, in2, in3, out0, out1, out2 []float64, n int) {
	if n <= 0 {
		return
	}
	if jxrUseAVX2 && (grid.precision == 1 || grid.precision == 2) && len(grid.data) > 0 {
		_ = in0[n-1]
		_ = in1[n-1]
		_ = in2[n-1]
		_ = in3[n-1]
		_ = out0[n-1]
		_ = out1[n-1]
		_ = out2[n-1]
		p := jxrCLUTRowParams{
			in0:       &in0[0],
			in1:       &in1[0],
			in2:       &in2[0],
			in3:       &in3[0],
			out0:      &out0[0],
			out1:      &out1[0],
			out2:      &out2[0],
			data:      &grid.data[0],
			n:         int64(n),
			p0:        int64(grid.points[0]) - 1,
			p1:        int64(grid.points[1]) - 1,
			p2:        int64(grid.points[2]) - 1,
			p3:        int64(grid.points[3]) - 1,
			s0:        int64(grid.strides[0]),
			s1:        int64(grid.strides[1]),
			s2:        int64(grid.strides[2]),
			s3:        int64(grid.strides[3]),
			precision: int64(grid.precision),
		}
		jxrEvalCLUT4DRowAVX2(&p)
		return
	}
	jxrEvalCLUT4DRowScalar(grid, in0, in1, in2, in3, out0, out1, out2, n)
}
