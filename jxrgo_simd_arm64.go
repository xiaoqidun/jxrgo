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

//go:build arm64 && !purego

package jxrgo

import (
	"encoding/binary"
	"math/bits"
)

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

// jxrICCFast8LinearRowNEON 使用ARM64 NEON指令执行八位矩阵曲线ICC整行预乘列累加并写入线性scRGB浮点切片
// 入参: p 已校验边界的八位ICC整行转换参数指针
//
//go:noescape
func jxrICCFast8LinearRowNEON(p *jxrICCFast8RowParams)

// jxrICCFast8NRGBA8RowNEON 使用ARM64 NEON指令执行八位矩阵曲线ICC整行预乘列累加与精确位索引八位sRGB编码
// 入参: p 已校验边界的八位ICC整行转换参数指针
//
//go:noescape
func jxrICCFast8NRGBA8RowNEON(p *jxrICCFast8RowParams)

// jxrICCFast8NRGBA64RowNEON 使用ARM64 NEON指令执行八位矩阵曲线ICC整行预乘列累加与十六位sRGB查表编码，模糊带像素记录至slowIdx
// 入参: p 已校验边界的八位ICC整行转换参数指针
// 返回: int 本轮已处理的像素数量
//
//go:noescape
func jxrICCFast8NRGBA64RowNEON(p *jxrICCFast8RowParams) int

// jxrMat3RowF64NEON 使用ARM64 NEON指令二路并行原地执行双精度三通道3x3矩阵乘
// 入参: p 双精度三通道与矩阵参数指针
// 返回: int64 向量主循环已完成处理的元素数
//
//go:noescape
func jxrMat3RowF64NEON(p *jxrMat3RowF64Params) int64

// jxrEvalCLUT3DRowNEON 使用ARM64 NEON指令对三维整数ICC查找表执行整行四面体插值
// 入参: p 已校验边界的三维CLUT整行插值参数指针
//
//go:noescape
func jxrEvalCLUT3DRowNEON(p *jxrCLUTRowParams)

// jxrEvalCLUT4DRowNEON 使用ARM64 NEON指令对四维整数ICC查找表执行整行轴零线性加三轴四面体插值
// 入参: p 已校验边界的四维CLUT整行插值参数指针
//
//go:noescape
func jxrEvalCLUT4DRowNEON(p *jxrCLUTRowParams)

// jxrPackFloat32Gray4NEON 使用ARM64 NEON指令将四像素常规灰度样本组装为单精度浮点位模式
// 入参: src 源四像素首元素指针, dst 目标四元素浮点位指针, p 只读位域常量表指针
// 返回: bool 全部四像素命中常规路径并完成写出时为真
//
//go:noescape
func jxrPackFloat32Gray4NEON(src *int32, dst *uint32, p *jxrFloat32PackParams) bool

// jxrPackFloat32GrayA4NEON 使用ARM64 NEON指令将四像素灰度与透明度单趟交织组装为单精度浮点位模式
// 入参: src 主平面源指针, alpha 透明度源指针, dst 目标八元素交织指针, p 只读位域常量表指针
// 返回: bool 全部四像素命中常规路径并完成写出时为真
//
//go:noescape
func jxrPackFloat32GrayA4NEON(src, alpha *int32, dst *uint32, p *jxrFloat32PackParams) bool

// jxrPackFloat32RGB4NEON 使用ARM64 NEON指令将四像素YCoCg逆变换并交织组装为RGB单精度浮点位模式
// 入参: s0, s1, s2 三分量源指针, dst 目标十二元素交织指针, p 只读位域常量表指针
// 返回: bool 全部四像素命中常规路径并完成写出时为真
//
//go:noescape
func jxrPackFloat32RGB4NEON(s0, s1, s2 *int32, dst *uint32, p *jxrFloat32PackParams) bool

// jxrPackFloat32RGBA4NEON 使用ARM64 NEON指令将四像素YCoCg与透明度单趟交织组装为RGBA单精度浮点位模式
// 入参: s0, s1, s2, a 四分量源指针, dst 目标十六元素交织指针, p 只读位域常量表指针
// 返回: bool 全部四像素命中常规路径并完成写出时为真
//
//go:noescape
func jxrPackFloat32RGBA4NEON(s0, s1, s2, a *int32, dst *uint32, p *jxrFloat32PackParams) bool

// jxrPackFloat32PlanarRGB4NEON 使用ARM64 NEON指令将四像素YCoCg逆变换并分平面组装为RGB单精度浮点位模式
// 入参: s0, s1, s2 三分量源指针, d0, d1, d2 三个目标四元素浮点位指针, p 只读位域常量表指针
// 返回: bool 全部四像素命中常规路径并完成写出时为真
//
//go:noescape
func jxrPackFloat32PlanarRGB4NEON(s0, s1, s2 *int32, d0, d1, d2 *uint32, p *jxrFloat32PackParams) bool

// jxrDisplayFloat32ToWord8NEON 使用ARM64 NEON指令将八个常规开区间单精度浮点位模式向量化查表转为十六位显示值
// 入参: bits 八元素单精度浮点位指针, dst 目标八元素十六位显示指针, lut 线性转sRGB十六位查找表首元素指针, linear 非零时执行线性到sRGB转换
// 返回: bool 全部八像素均处于常规非模糊区间并完成写出时为真
//
//go:noescape
func jxrDisplayFloat32ToWord8NEON(bits *uint32, dst *uint16, lut *float64, linear uint32) bool

// jxrPackFloat16Gray4NEON 使用ARM64 NEON指令将四像素灰度样本组装为半精度浮点位模式
// 入参: src 源四像素指针, dst 目标四元素十六位指针, scaled 非零时执行缩放
// 返回: bool 完成写出时为真
//
//go:noescape
func jxrPackFloat16Gray4NEON(src *int32, dst *uint16, scaled uint32) bool

// jxrPackFloat16GrayA4NEON 使用ARM64 NEON指令将四像素灰度与透明度单趟交织组装为半精度浮点位模式
// 入参: src 主平面源指针, alpha 透明度源指针, dst 目标八元素交织指针, scaled 主缩放标志, aScaled 透明缩放标志
// 返回: bool 完成写出时为真
//
//go:noescape
func jxrPackFloat16GrayA4NEON(src, alpha *int32, dst *uint16, scaled, aScaled uint32) bool

// jxrPackFloat16RGB4NEON 使用ARM64 NEON指令将四像素YCoCg逆变换并交织组装为RGB半精度浮点位模式
// 入参: s0, s1, s2 三分量源指针, dst 目标十二元素交织指针, scaled 非零时执行缩放
// 返回: bool 全部四像素无溢出并完成写出时为真
//
//go:noescape
func jxrPackFloat16RGB4NEON(s0, s1, s2 *int32, dst *uint16, scaled uint32) bool

// jxrPackFloat16RGBA4NEON 使用ARM64 NEON指令将四像素YCoCg与透明度单趟交织组装为RGBA半精度浮点位模式
// 入参: s0, s1, s2, a 四分量源指针, dst 目标十六元素交织指针, scaled 主缩放标志, aScaled 透明缩放标志
// 返回: bool 全部四像素无溢出并完成写出时为真
//
//go:noescape
func jxrPackFloat16RGBA4NEON(s0, s1, s2, a *int32, dst *uint16, scaled, aScaled uint32) bool

// jxrPackFloat16PlanarRGB4NEON 使用ARM64 NEON指令将四像素YCoCg逆变换并分平面组装为RGB半精度浮点位模式
// 入参: s0, s1, s2 三分量源指针, d0, d1, d2 三个目标四元素十六位指针, scaled 非零时执行缩放
// 返回: bool 全部四像素无溢出并完成写出时为真
//
//go:noescape
func jxrPackFloat16PlanarRGB4NEON(s0, s1, s2 *int32, d0, d1, d2 *uint16, scaled uint32) bool

// jxrPackGrayAInterleaved4NEON 使用ARM64 NEON指令将四像素灰度与透明度单趟交织打包为十六位无符号切片
// 入参: src 主平面指针, alpha 透明度指针, dst 目标八元素指针, offRound 主偏置舍入, aOffRound 透明偏置舍入, high 主上限, aHigh 透明上限, scale 主移位, aScale 透明移位
// 返回: bool 全部输入处于安全范围内并完成写出时为真
//
//go:noescape
func jxrPackGrayAInterleaved4NEON(src, alpha *int32, dst *uint16, offRound, aOffRound, high, aHigh int32, scale, aScale uint32) bool

// jxrPackRGBInterleaved4NEON 使用ARM64 NEON指令将四像素YCoCg逆变换并交织打包为RGB十六位无符号切片
// 入参: s0, s1, s2 三分量源指针, dst 目标十二元素指针, offRound 偏置舍入, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写出时为真
//
//go:noescape
func jxrPackRGBInterleaved4NEON(s0, s1, s2 *int32, dst *uint16, offRound, high int32, scale uint32) bool

// jxrPackRGBAInterleaved4NEON 使用ARM64 NEON指令将四像素YCoCg与透明度单趟交织打包为RGBA十六位无符号切片
// 入参: s0, s1, s2, a 四分量源指针, dst 目标十六元素指针, offRound 主偏置舍入, aOffRound 透明偏置舍入, high 主上限, aHigh 透明上限, scale 主移位, aScale 透明移位
// 返回: bool 全部输入处于安全范围内并完成写出时为真
//
//go:noescape
func jxrPackRGBAInterleaved4NEON(s0, s1, s2, a *int32, dst *uint16, offRound, aOffRound, high, aHigh int32, scale, aScale uint32) bool

// jxrPackCMYKInterleaved4NEON 使用ARM64 NEON指令将四像素YUVK逆变换并交织打包为CMYK十六位无符号切片
// 入参: s0, s1, s2, s3 四分量源指针, dst 目标十六元素指针, halfOff 半偏置, round 舍入量, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写出时为真
//
//go:noescape
func jxrPackCMYKInterleaved4NEON(s0, s1, s2, s3 *int32, dst *uint16, halfOff, round, high int32, scale uint32) bool

// jxrPackCMYKDirectInterleaved4NEON 使用ARM64 NEON指令将四像素CMYKDirect重排并交织打包为十六位无符号切片
// 入参: s0, s1, s2, s3 四分量源指针, dst 目标十六元素指针, offRound 偏置舍入, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写出时为真
//
//go:noescape
func jxrPackCMYKDirectInterleaved4NEON(s0, s1, s2, s3 *int32, dst *uint16, offRound, high int32, scale uint32) bool

// jxrOverlap4V4Int32NEON 使用ARM64 NEON四路并发对左右四列垂直边缘执行安全检测与一维四点重叠后滤波
// 入参: topL, botL 左两列上下微块指针, topR, botR 右两列上下微块指针, limit 安全上界偏移
// 返回: bool 全部四列处于安全范围内并完成原地滤波时为真
//
//go:noescape
func jxrOverlap4V4Int32NEON(topL, botL, topR, botR *int32, limit uint32) bool

// jxrPrefilter4V4Int32NEON 使用ARM64 NEON四路并发对左右四列垂直边缘执行安全检测与一维四点重叠预滤波
// 入参: topL, botL 左两列上下微块指针, topR, botR 右两列上下微块指针, limit 安全上界偏移
// 返回: bool 全部四列处于安全范围内并完成原地滤波时为真
//
//go:noescape
func jxrPrefilter4V4Int32NEON(topL, botL, topR, botR *int32, limit uint32) bool

// jxrOverlap4H2RowInt32NEON 使用ARM64 NEON单次调用扫描双行水平边缘一维四点重叠后滤波条带
// 入参: base 起始宏块行指针, strideBytes 宏块字节步长, startSub 起始子块号, blocksPerMB 每宏块子块数, count 总块数, limit 安全上界偏移
// 返回: int 已完成的水平块数
//
//go:noescape
func jxrOverlap4H2RowInt32NEON(base *int32, strideBytes, startSub, blocksPerMB, count int, limit uint32) int

// jxrPrefilter4H2RowInt32NEON 使用ARM64 NEON单次调用扫描双行水平边缘一维四点重叠预滤波条带
// 入参: base 起始宏块行指针, strideBytes 宏块字节步长, startSub 起始子块号, blocksPerMB 每宏块子块数, count 总块数, limit 安全上界偏移
// 返回: int 已完成的水平块数
//
//go:noescape
func jxrPrefilter4H2RowInt32NEON(base *int32, strideBytes, startSub, blocksPerMB, count int, limit uint32) int

// jxrLoadGrayPlanar8NEON 使用ARM64 NEON指令批量装载多行八像素单平面无符号灰度样本
// 入参: p 已校验边界的装载参数指针
// 返回: bool 全部样本通过位宽校验并完成写出时为真
//
//go:noescape
func jxrLoadGrayPlanar8NEON(p *jxrLoadUnsignedParams) bool

// jxrLoadStrided8NEON 使用ARM64 NEON指令批量装载带通道步长的多行八像素无符号样本
// 入参: p 已校验边界的装载参数指针
// 返回: bool 全部样本通过位宽校验并完成写出时为真
//
//go:noescape
func jxrLoadStrided8NEON(p *jxrLoadUnsignedParams) bool

// jxrLoadRGBPlanar8NEON 使用ARM64 NEON指令批量装载多行八像素三平面RGB并执行正向YCoCg变换
// 入参: p 已校验边界的装载参数指针
// 返回: bool 全部样本通过位宽校验并完成写出时为真
//
//go:noescape
func jxrLoadRGBPlanar8NEON(p *jxrLoadUnsignedParams) bool

// jxrLoadRGBInterleaved8NEON 使用ARM64 NEON硬件VLD3/VLD4去交错装载多行八像素交织RGB或RGBA并执行正向YCoCg变换
// 入参: p 已校验边界的装载参数指针
// 返回: bool 全部样本通过位宽校验并完成写出时为真
//
//go:noescape
func jxrLoadRGBInterleaved8NEON(p *jxrLoadUnsignedParams) bool

// jxrLoadCMYKPlanar8NEON 使用ARM64 NEON指令批量装载多行八像素四平面CMYK并执行正向YUVK变换
// 入参: p 已校验边界的装载参数指针
// 返回: bool 全部样本通过位宽校验并完成写出时为真
//
//go:noescape
func jxrLoadCMYKPlanar8NEON(p *jxrLoadUnsignedParams) bool

// jxrLoadCMYKInterleaved8NEON 使用ARM64 NEON硬件VLD4去交错装载多行八像素交织CMYK并执行正向YUVK变换
// 入参: p 已校验边界的装载参数指针
// 返回: bool 全部样本通过位宽校验并完成写出时为真
//
//go:noescape
func jxrLoadCMYKInterleaved8NEON(p *jxrLoadUnsignedParams) bool

// jxrPackUint16ToByteRowNEON 使用ARM64 NEON指令每次十六元素将十六位低字节收缩写入八位字节切片
// 入参: src 源十六位首元素指针, dst 目标字节首元素指针, n 元素个数
//
//go:noescape
func jxrPackUint16ToByteRowNEON(src *uint16, dst *byte, n int)

// jxrPackPlanar8ToRGBA8RowNEON 使用ARM64 NEON指令每次八像素将三或四平面十六位低字节交织写入八位RGBA切片
// 入参: r0, g0, b0 颜色平面首元素指针, a0 可选透明度平面首元素指针, dst 目标字节首元素指针, n 像素个数
//
//go:noescape
func jxrPackPlanar8ToRGBA8RowNEON(r0, g0, b0, a0 *uint16, dst *byte, n int)

// jxrScaleChroma2xBlocksInt32NEON 使用ARM64 NEON指令按位图对最多八个十六元素色度块原地乘二
// 入参: chunk 块首元素指针, mask 低八位中置位对应需乘二的块
//
//go:noescape
func jxrScaleChroma2xBlocksInt32NEON(chunk *int32, mask uint32)

// jxrDequantHighChannel32NEON 使用ARM64 NEON指令按脏块位图校验范围并原地反量化单通道高通块
// 入参: values 通道首元素指针, mask 脏块位图, factor 量化步长, minV, maxV 允许上下界
// 返回: bool 全部脏块通过校验并完成反量化时为真
//
//go:noescape
func jxrDequantHighChannel32NEON(values *int32, mask uint32, factor, minV, maxV int32) bool

// jxrQuantHighChannel32FastNEON 使用ARM64 NEON指令执行高通块安全校验、无分支精确量化与块最大绝对值计算
// 入参: p 已校验参数的融合量化配置指针
// 返回: bool 全部输入处于安全范围并完成写出时为真
//
//go:noescape
func jxrQuantHighChannel32FastNEON(p *jxrQuantHighParams) bool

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

// jxrICCFast8LinearRow 将整行八位RGB经预乘列矩阵转换为线性scRGB浮点切片，使用ARM64 NEON路径
// 入参: f 预乘列查找表指针, r0, g0, b0 源三通道切片, a0 可选透明度切片, step 像素步长, width 行宽, dst 目标线性浮点切片
func jxrICCFast8LinearRow(f *jxrICCMatrixFast8, r0, g0, b0, a0 []uint16, step, width int, dst []float64) {
	if width <= 0 {
		return
	}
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
	jxrICCFast8LinearRowNEON(&p)
}

// jxrICCFast8NRGBA8Row 将整行八位RGB经预乘列矩阵转换为八位非预乘NRGBA字节，使用ARM64 NEON路径
// 入参: f 预乘列查找表指针, r0, g0, b0 源三通道切片, a0 可选透明度切片, step 像素步长, width 行宽, dst 目标八位RGBA字节切片
func jxrICCFast8NRGBA8Row(f *jxrICCMatrixFast8, r0, g0, b0, a0 []uint16, step, width int, dst []byte) {
	if width <= 0 {
		return
	}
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
	jxrICCFast8NRGBA8RowNEON(&p)
}

// jxrICCFast8NRGBA64Row 将整行八位RGB经预乘列矩阵转换为大端十六位NRGBA64字节，使用ARM64 NEON路径并零误差修补模糊带像素
// 入参: f 预乘列查找表指针, r0, g0, b0 源三通道切片, a0 可选透明度切片, step 像素步长, width 行宽, dst 目标十六位大端RGBA字节切片
func jxrICCFast8NRGBA64Row(f *jxrICCMatrixFast8, r0, g0, b0, a0 []uint16, step, width int, dst []byte) {
	if width <= 0 {
		return
	}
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
		done := jxrICCFast8NRGBA64RowNEON(&p)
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
}

// jxrMat3RowF64 原地执行双精度三通道3x3矩阵乘，使用ARM64 NEON路径
// 入参: x, y, z 待原地变换的三通道双精度切片, mat 三阶行优先变换矩阵指针, n 元素数量
func jxrMat3RowF64(x, y, z []float64, mat *[3][3]float64, n int) {
	if n <= 0 {
		return
	}
	if n >= 2 {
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
		done := int(jxrMat3RowF64NEON(&p))
		if done < n {
			jxrMat3RowF64Scalar(x[done:], y[done:], z[done:], mat, n-done)
		}
		return
	}
	jxrMat3RowF64Scalar(x, y, z, mat, n)
}

// jxrEvalCLUT3DRow 对三维整数ICC查找表执行整行四面体插值，使用ARM64 NEON路径
// 入参: grid 已校验三维整数网格指针, in0, in1, in2 输入三通道切片, out0, out1, out2 输出三通道切片, n 像素数量
func jxrEvalCLUT3DRow(grid *jxrICCGrid, in0, in1, in2, out0, out1, out2 []float64, n int) {
	if n <= 0 {
		return
	}
	if (grid.precision == 1 || grid.precision == 2) && len(grid.data) > 0 {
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
		jxrEvalCLUT3DRowNEON(&p)
		return
	}
	jxrEvalCLUT3DRowScalar(grid, in0, in1, in2, out0, out1, out2, n)
}

// jxrEvalCLUT4DRow 对四维整数ICC查找表执行整行轴零线性加三轴四面体插值，使用ARM64 NEON路径
// 入参: grid 已校验四维整数网格指针, in0, in1, in2, in3 输入四通道切片, out0, out1, out2 输出三通道切片, n 像素数量
func jxrEvalCLUT4DRow(grid *jxrICCGrid, in0, in1, in2, in3, out0, out1, out2 []float64, n int) {
	if n <= 0 {
		return
	}
	if (grid.precision == 1 || grid.precision == 2) && len(grid.data) > 0 {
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
		jxrEvalCLUT4DRowNEON(&p)
		return
	}
	jxrEvalCLUT4DRowScalar(grid, in0, in1, in2, in3, out0, out1, out2, n)
}

// jxrPackFloat32Gray8 将八像素常规灰度样本组装为单精度浮点位模式，使用ARM64 NEON路径
// 入参: src 首微块起始切片, dst 目标八元素浮点位切片, p 只读位域常量表
// 返回: bool 全部八像素命中常规路径时为真
func jxrPackFloat32Gray8(src []int32, dst []uint32, p *jxrFloat32PackParams) bool {
	_ = src[19]
	_ = dst[7]
	return jxrPackFloat32Gray4NEON(&src[0], &dst[0], p) &&
		jxrPackFloat32Gray4NEON(&src[16], &dst[4], p)
}

// jxrPackFloat32GrayA8 将八像素灰度与透明度单趟交织组装为单精度浮点位模式，使用ARM64 NEON路径
// 入参: src 主平面首微块起始切片, alpha 透明度首微块起始切片, dst 目标十六元素交织切片, p 只读位域常量表
// 返回: bool 全部八像素命中常规路径时为真
func jxrPackFloat32GrayA8(src, alpha []int32, dst []uint32, p *jxrFloat32PackParams) bool {
	_ = src[19]
	_ = alpha[19]
	_ = dst[15]
	return jxrPackFloat32GrayA4NEON(&src[0], &alpha[0], &dst[0], p) &&
		jxrPackFloat32GrayA4NEON(&src[16], &alpha[16], &dst[8], p)
}

// jxrPackFloat32RGB8 将八像素YCoCg逆变换并交织组装为RGB单精度浮点位模式，使用ARM64 NEON路径
// 入参: src 首微块分量零起始切片, dst 目标二十四元素交织切片, p 只读位域常量表
// 返回: bool 全部八像素命中常规路径时为真
func jxrPackFloat32RGB8(src []int32, dst []uint32, p *jxrFloat32PackParams) bool {
	_ = src[531]
	_ = dst[23]
	return jxrPackFloat32RGB4NEON(&src[0], &src[256], &src[512], &dst[0], p) &&
		jxrPackFloat32RGB4NEON(&src[16], &src[272], &src[528], &dst[12], p)
}

// jxrPackFloat32RGBA8 将八像素YCoCg与透明度单趟交织组装为RGBA单精度浮点位模式，使用ARM64 NEON路径
// 入参: src 主平面首微块分量零起始切片, alpha 透明度首微块起始切片, dst 目标三十二元素交织切片, p 只读位域常量表
// 返回: bool 全部八像素命中常规路径时为真
func jxrPackFloat32RGBA8(src, alpha []int32, dst []uint32, p *jxrFloat32PackParams) bool {
	_ = src[531]
	_ = alpha[19]
	_ = dst[31]
	return jxrPackFloat32RGBA4NEON(&src[0], &src[256], &src[512], &alpha[0], &dst[0], p) &&
		jxrPackFloat32RGBA4NEON(&src[16], &src[272], &src[528], &alpha[16], &dst[16], p)
}

// jxrPackFloat32PlanarRGB8 将八像素YCoCg逆变换并分平面组装为RGB单精度浮点位模式，使用ARM64 NEON路径
// 入参: src 首微块分量零起始切片, d0, d1, d2 三个目标八元素浮点位切片, p 只读位域常量表
// 返回: bool 全部八像素命中常规路径时为真
func jxrPackFloat32PlanarRGB8(src []int32, d0, d1, d2 []uint32, p *jxrFloat32PackParams) bool {
	_ = src[531]
	_ = d0[7]
	_ = d1[7]
	_ = d2[7]
	return jxrPackFloat32PlanarRGB4NEON(&src[0], &src[256], &src[512], &d0[0], &d1[0], &d2[0], p) &&
		jxrPackFloat32PlanarRGB4NEON(&src[16], &src[272], &src[528], &d0[4], &d1[4], &d2[4], p)
}

// jxrDisplayFloat32ToWord8 将八个单精度浮点位模式转换为十六位显示样本，优先分派至ARM64 NEON路径
// 入参: bits 八元素单精度浮点位切片, dst 目标八元素十六位显示切片, linear 是否执行线性到sRGB转换
// 返回: bool 全部八像素完成转换时为真
func jxrDisplayFloat32ToWord8(bits []uint32, dst []uint16, linear bool) bool {
	_ = bits[7]
	_ = dst[7]
	var lin uint32
	if linear {
		lin = 1
	}
	if jxrDisplayFloat32ToWord8NEON(&bits[0], &dst[0], &srgbLinearWordLUT[0], lin) {
		return true
	}
	return jxrDisplayFloat32ToWord8Scalar(bits, dst, linear)
}

// jxrPackFloat16Gray8 将八像素灰度样本组装为半精度浮点位模式，使用ARM64 NEON路径
// 入参: src 首微块起始切片, dst 目标八元素十六位切片, scaled 是否缩放
// 返回: bool 完成写出时为真
func jxrPackFloat16Gray8(src []int32, dst []uint16, scaled bool) bool {
	_ = src[19]
	_ = dst[7]
	var sc uint32
	if scaled {
		sc = 1
	}
	return jxrPackFloat16Gray4NEON(&src[0], &dst[0], sc) &&
		jxrPackFloat16Gray4NEON(&src[16], &dst[4], sc)
}

// jxrPackFloat16GrayA8 将八像素灰度与透明度单趟交织组装为半精度浮点位模式，使用ARM64 NEON路径
// 入参: src 主平面首微块起始切片, alpha 透明度首微块起始切片, dst 目标十六元素交织切片, scaled 主平面是否缩放, aScaled 透明度是否缩放
// 返回: bool 完成写出时为真
func jxrPackFloat16GrayA8(src, alpha []int32, dst []uint16, scaled, aScaled bool) bool {
	_ = src[19]
	_ = alpha[19]
	_ = dst[15]
	var sc, asc uint32
	if scaled {
		sc = 1
	}
	if aScaled {
		asc = 1
	}
	return jxrPackFloat16GrayA4NEON(&src[0], &alpha[0], &dst[0], sc, asc) &&
		jxrPackFloat16GrayA4NEON(&src[16], &alpha[16], &dst[8], sc, asc)
}

// jxrPackFloat16RGB8 将八像素YCoCg逆变换并交织组装为RGB半精度浮点位模式，使用ARM64 NEON路径
// 入参: src 首微块分量零起始切片, dst 目标二十四元素交织切片, scaled 是否缩放
// 返回: bool 全部八像素无溢出并写出时为真
func jxrPackFloat16RGB8(src []int32, dst []uint16, scaled bool) bool {
	_ = src[531]
	_ = dst[23]
	var sc uint32
	if scaled {
		sc = 1
	}
	return jxrPackFloat16RGB4NEON(&src[0], &src[256], &src[512], &dst[0], sc) &&
		jxrPackFloat16RGB4NEON(&src[16], &src[272], &src[528], &dst[12], sc)
}

// jxrPackFloat16RGBA8 将八像素YCoCg与透明度单趟交织组装为RGBA半精度浮点位模式，使用ARM64 NEON路径
// 入参: src 主平面首微块分量零起始切片, alpha 透明度首微块起始切片, dst 目标三十二元素交织切片, scaled 主平面是否缩放, aScaled 透明度是否缩放
// 返回: bool 全部八像素无溢出并写出时为真
func jxrPackFloat16RGBA8(src, alpha []int32, dst []uint16, scaled, aScaled bool) bool {
	_ = src[531]
	_ = alpha[19]
	_ = dst[31]
	var sc, asc uint32
	if scaled {
		sc = 1
	}
	if aScaled {
		asc = 1
	}
	return jxrPackFloat16RGBA4NEON(&src[0], &src[256], &src[512], &alpha[0], &dst[0], sc, asc) &&
		jxrPackFloat16RGBA4NEON(&src[16], &src[272], &src[528], &alpha[16], &dst[16], sc, asc)
}

// jxrPackFloat16PlanarRGB8 将八像素YCoCg逆变换并分平面组装为RGB半精度浮点位模式，使用ARM64 NEON路径
// 入参: src 首微块分量零起始切片, d0, d1, d2 三个目标八元素十六位切片, scaled 是否缩放
// 返回: bool 全部八像素无溢出并写出时为真
func jxrPackFloat16PlanarRGB8(src []int32, d0, d1, d2 []uint16, scaled bool) bool {
	_ = src[531]
	_ = d0[7]
	_ = d1[7]
	_ = d2[7]
	var sc uint32
	if scaled {
		sc = 1
	}
	return jxrPackFloat16PlanarRGB4NEON(&src[0], &src[256], &src[512], &d0[0], &d1[0], &d2[0], sc) &&
		jxrPackFloat16PlanarRGB4NEON(&src[16], &src[272], &src[528], &d0[4], &d1[4], &d2[4], sc)
}

// jxrPackGrayAInterleaved8 将八像素灰度与透明度单趟交织打包为十六位无符号切片，使用ARM64 NEON路径
// 入参: src 主平面首微块起始切片, alpha 透明度首微块起始切片, dst 目标十六元素切片, offRound 主偏置舍入, aOffRound 透明偏置舍入, high 主上限, aHigh 透明上限, scale 主移位, aScale 透明移位
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackGrayAInterleaved8(src, alpha []int32, dst []uint16, offRound, aOffRound, high, aHigh int32, scale, aScale uint8) bool {
	_ = src[19]
	_ = alpha[19]
	_ = dst[15]
	return jxrPackGrayAInterleaved4NEON(&src[0], &alpha[0], &dst[0], offRound, aOffRound, high, aHigh, uint32(scale), uint32(aScale)) &&
		jxrPackGrayAInterleaved4NEON(&src[16], &alpha[16], &dst[8], offRound, aOffRound, high, aHigh, uint32(scale), uint32(aScale))
}

// jxrPackRGBInterleaved8 将八像素YCoCg逆变换并交织打包为RGB十六位无符号切片，使用ARM64 NEON路径
// 入参: src 首微块分量零起始切片, dst 目标二十四元素切片, offRound 偏置与舍入之和, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGBInterleaved8(src []int32, dst []uint16, offRound, high int32, scale uint8) bool {
	_ = src[531]
	_ = dst[23]
	return jxrPackRGBInterleaved4NEON(&src[0], &src[256], &src[512], &dst[0], offRound, high, uint32(scale)) &&
		jxrPackRGBInterleaved4NEON(&src[16], &src[272], &src[528], &dst[12], offRound, high, uint32(scale))
}

// jxrPackRGBAInterleaved8 将八像素YCoCg与透明度单趟交织打包为RGBA十六位无符号切片，使用ARM64 NEON路径
// 入参: src 主平面首微块分量零起始切片, alpha 透明度首微块起始切片, dst 目标三十二元素切片, offRound 主偏置舍入, aOffRound 透明偏置舍入, high 主上限, aHigh 透明上限, scale 主移位, aScale 透明移位
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGBAInterleaved8(src, alpha []int32, dst []uint16, offRound, aOffRound, high, aHigh int32, scale, aScale uint8) bool {
	_ = src[531]
	_ = alpha[19]
	_ = dst[31]
	return jxrPackRGBAInterleaved4NEON(&src[0], &src[256], &src[512], &alpha[0], &dst[0], offRound, aOffRound, high, aHigh, uint32(scale), uint32(aScale)) &&
		jxrPackRGBAInterleaved4NEON(&src[16], &src[272], &src[528], &alpha[16], &dst[16], offRound, aOffRound, high, aHigh, uint32(scale), uint32(aScale))
}

// jxrPackCMYKInterleaved8 将八像素YUVK逆变换并交织打包为CMYK十六位无符号切片，使用ARM64 NEON路径
// 入参: src 首微块分量零起始切片, dst 目标三十二元素切片, halfOff 半偏置, round 舍入量, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackCMYKInterleaved8(src []int32, dst []uint16, halfOff, round, high int32, scale uint8) bool {
	_ = src[787]
	_ = dst[31]
	return jxrPackCMYKInterleaved4NEON(&src[0], &src[256], &src[512], &src[768], &dst[0], halfOff, round, high, uint32(scale)) &&
		jxrPackCMYKInterleaved4NEON(&src[16], &src[272], &src[528], &src[784], &dst[16], halfOff, round, high, uint32(scale))
}

// jxrPackCMYKDirectInterleaved8 将八像素CMYKDirect重排并交织打包为十六位无符号切片，使用ARM64 NEON路径
// 入参: src 首微块分量零起始切片, dst 目标三十二元素切片, offRound 偏置与舍入之和, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackCMYKDirectInterleaved8(src []int32, dst []uint16, offRound, high int32, scale uint8) bool {
	_ = src[787]
	_ = dst[31]
	return jxrPackCMYKDirectInterleaved4NEON(&src[0], &src[256], &src[512], &src[768], &dst[0], offRound, high, uint32(scale)) &&
		jxrPackCMYKDirectInterleaved4NEON(&src[16], &src[272], &src[528], &src[784], &dst[16], offRound, high, uint32(scale))
}

// jxrInverse4Batch4x2Int32 校验并合并执行两组各四个四乘四块的逆变换，使用两次满载四路NEON核
// 入参: dst0, src0, dc0 第一组目标、源高通与低通切片, dst1, src1, dc1 第二组目标、源高通与低通切片, longWord 是否使用三十二位范围
// 返回: bool 全部八块均处于安全范围内并完成写入时为真
func jxrInverse4Batch4x2Int32(dst0, src0, dc0, dst1, src1, dc1 []int32, longWord bool) bool {
	_ = dst0[63]
	_ = src0[63]
	_ = dc0[3]
	_ = dst1[63]
	_ = src1[63]
	_ = dc1[3]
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
	jxrInverse4Batch4Int32UncheckedNEON(&dst0[0], &src0[0], &dc0[0])
	jxrInverse4Batch4Int32UncheckedNEON(&dst1[0], &src1[0], &dc1[0])
	return true
}

// jxrForward4Batch4x2Int32 校验并合并执行两组各四个四乘四块的正变换，使用两次满载四路NEON核
// 入参: dst0, src0, dc0 第一组目标、源样本与直流切片, dst1, src1, dc1 第二组目标、源样本与直流切片, longWord 是否使用三十二位范围
// 返回: bool 全部八块均处于安全范围内并完成写入时为真
func jxrForward4Batch4x2Int32(dst0, src0, dc0, dst1, src1, dc1 []int32, longWord bool) bool {
	_ = dst0[63]
	_ = src0[63]
	_ = dst1[63]
	_ = src1[63]
	var dc0Ptr, dc1Ptr *int32
	if dc0 != nil && dc1 != nil {
		_ = dc0[3]
		_ = dc1[3]
		dc0Ptr, dc1Ptr = &dc0[0], &dc1[0]
	}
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
	jxrForward4Batch4Int32UncheckedNEON(&dst0[0], &src0[0], dc0Ptr)
	jxrForward4Batch4Int32UncheckedNEON(&dst1[0], &src1[0], dc1Ptr)
	return true
}

// jxrOverlap4V4Int32 对左右四列垂直边缘执行安全检测与一维四点重叠后滤波，使用ARM64 NEON路径
// 入参: topL, botL 左两列上下微块切片, topR, botR 右两列上下微块切片, longWord 是否使用三十二位范围
// 返回: bool 全部四列处于安全范围内并完成原地滤波时为真
func jxrOverlap4V4Int32(topL, botL, topR, botR []int32, longWord bool) bool {
	_ = topL[5]
	_ = botL[5]
	_ = topR[5]
	_ = botR[5]
	return jxrOverlap4V4Int32NEON(&topL[0], &botL[0], &topR[0], &botR[0], jxrSafeLimitInt32(longWord))
}

// jxrPrefilter4V4Int32 对左右四列垂直边缘执行安全检测与一维四点重叠预滤波，使用ARM64 NEON路径
// 入参: topL, botL 左两列上下微块切片, topR, botR 右两列上下微块切片, longWord 是否使用三十二位范围
// 返回: bool 全部四列处于安全范围内并完成原地滤波时为真
func jxrPrefilter4V4Int32(topL, botL, topR, botR []int32, longWord bool) bool {
	_ = topL[5]
	_ = botL[5]
	_ = topR[5]
	_ = botR[5]
	return jxrPrefilter4V4Int32NEON(&topL[0], &botL[0], &topR[0], &botR[0], jxrSafeLimitInt32(longWord))
}

// jxrOverlap4H2RowInt32 校验首末边界后扫描双行水平边缘一维四点重叠后滤波条带，使用ARM64 NEON路径
// 入参: base 起始宏块行基址切片, stride 宏块步长, startSub 起始子块号, blocksPerMB 每宏块子块数, count 总块数, longWord 是否使用三十二位范围
// 返回: int 已完成的水平块数
func jxrOverlap4H2RowInt32(base []int32, stride, startSub, blocksPerMB, count int, longWord bool) int {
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
	_ = base[max(lastOff0, lastOff1)+5]
	return jxrOverlap4H2RowInt32NEON(&base[0], stride*4, startSub, blocksPerMB, count, jxrSafeLimitInt32(longWord))
}

// jxrPrefilter4H2RowInt32 校验首末边界后扫描双行水平边缘一维四点重叠预滤波条带，使用ARM64 NEON路径
// 入参: base 起始宏块行基址切片, stride 宏块步长, startSub 起始子块号, blocksPerMB 每宏块子块数, count 总块数, longWord 是否使用三十二位范围
// 返回: int 已完成的水平块数
func jxrPrefilter4H2RowInt32(base []int32, stride, startSub, blocksPerMB, count int, longWord bool) int {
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
	_ = base[max(lastOff0, lastOff1)+5]
	return jxrPrefilter4H2RowInt32NEON(&base[0], stride*4, startSub, blocksPerMB, count, jxrSafeLimitInt32(longWord))
}

// jxrLoadGrayPlanar8 批量装载多行八像素单平面无符号灰度样本至微块布局，使用ARM64 NEON路径
// 入参: src 源首行切片, dst 目标微块切片, rows 行数, rowStride 源行元素步长, mask8 位宽超界掩码, scale 左移位数, biasScaled 缩放偏置
// 返回: bool 全部样本通过位宽校验并写出时为真
func jxrLoadGrayPlanar8(src []uint16, dst []int32, rows, rowStride int, mask8 uint16, scale uint8, biasScaled int32) bool {
	if rows <= 0 {
		return true
	}
	_ = src[(rows-1)*rowStride+7]
	_ = dst[(rows-1)*4+19]
	p := jxrLoadUnsignedParams{s0: &src[0], dst: &dst[0], rowStrideBytes: int64(rowStride) * 2, rows: int64(rows), mask8: uint32(mask8), scale: uint32(scale), biasScaled: biasScaled}
	return jxrLoadGrayPlanar8NEON(&p)
}

// jxrLoadStrided8 批量装载带通道步长的多行八像素无符号样本至微块布局，使用ARM64 NEON路径
// 入参: src 源首行偏移切片, dst 目标微块切片, stride 源像素步长, rows 行数, rowStride 源行元素步长, mask8 位宽超界掩码, scale 左移位数, biasScaled 缩放偏置
// 返回: bool 全部样本通过位宽校验并写出时为真
func jxrLoadStrided8(src []uint16, dst []int32, stride, rows, rowStride int, mask8 uint16, scale uint8, biasScaled int32) bool {
	if rows <= 0 {
		return true
	}
	_ = src[(rows-1)*rowStride+7*stride]
	_ = dst[(rows-1)*4+19]
	if stride == 2 || stride == 3 || stride == 4 {
		p := jxrLoadUnsignedParams{s0: &src[0], dst: &dst[0], rowStrideBytes: int64(rowStride) * 2, rows: int64(rows), stride: uint32(stride), mask8: uint32(mask8), scale: uint32(scale), biasScaled: biasScaled}
		return jxrLoadStrided8NEON(&p)
	}
	return jxrLoadStrided8Scalar(src, dst, stride, rows, rowStride, mask8, scale, biasScaled)
}

// jxrLoadRGBPlanar8 批量装载多行八像素三平面RGB并执行正向YCoCg变换，使用ARM64 NEON路径
// 入参: r0, g0, b0 三个平面首行切片, dst 目标微块分量零切片, rows 行数, rowStride 源行元素步长, mask8 位宽超界掩码, scale 左移位数, biasScaled 缩放偏置
// 返回: bool 全部样本通过位宽校验并写出时为真
func jxrLoadRGBPlanar8(r0, g0, b0 []uint16, dst []int32, rows, rowStride int, mask8 uint16, scale uint8, biasScaled int32) bool {
	if rows <= 0 {
		return true
	}
	_ = r0[(rows-1)*rowStride+7]
	_ = g0[(rows-1)*rowStride+7]
	_ = b0[(rows-1)*rowStride+7]
	_ = dst[(rows-1)*4+531]
	p := jxrLoadUnsignedParams{s0: &r0[0], s1: &g0[0], s2: &b0[0], dst: &dst[0], rowStrideBytes: int64(rowStride) * 2, rows: int64(rows), mask8: uint32(mask8), scale: uint32(scale), biasScaled: biasScaled}
	return jxrLoadRGBPlanar8NEON(&p)
}

// jxrLoadRGBInterleaved8 批量去交错装载多行八像素交织RGB或RGBA并执行正向YCoCg变换，使用ARM64 NEON路径
// 入参: src 源首行切片, dst 目标微块分量零切片, stride 源像素步长, rows 行数, rowStride 源行元素步长, mask8 位宽超界掩码, scale 左移位数, biasScaled 缩放偏置
// 返回: bool 全部样本通过位宽校验并写出时为真
func jxrLoadRGBInterleaved8(src []uint16, dst []int32, stride, rows, rowStride int, mask8 uint16, scale uint8, biasScaled int32) bool {
	if rows <= 0 {
		return true
	}
	_ = src[(rows-1)*rowStride+7*stride+2]
	_ = dst[(rows-1)*4+531]
	if stride == 3 || stride == 4 {
		if stride == 4 {
			_ = src[(rows-1)*rowStride+31]
		}
		p := jxrLoadUnsignedParams{s0: &src[0], dst: &dst[0], rowStrideBytes: int64(rowStride) * 2, rows: int64(rows), stride: uint32(stride), mask8: uint32(mask8), scale: uint32(scale), biasScaled: biasScaled}
		return jxrLoadRGBInterleaved8NEON(&p)
	}
	return jxrLoadRGBInterleaved8Scalar(src, dst, stride, rows, rowStride, mask8, scale, biasScaled)
}

// jxrLoadCMYKPlanar8 批量装载多行八像素四平面CMYK并执行正向YUVK变换，使用ARM64 NEON路径
// 入参: c0, m0, y0, k0 四个平面首行切片, dst 目标微块分量零切片, rows 行数, rowStride 源行元素步长, mask8 位宽超界掩码, scale 左移位数, halfBiasScaled 半缩放偏置
// 返回: bool 全部样本通过位宽校验并写出时为真
func jxrLoadCMYKPlanar8(c0, m0, y0, k0 []uint16, dst []int32, rows, rowStride int, mask8 uint16, scale uint8, halfBiasScaled int32) bool {
	if rows <= 0 {
		return true
	}
	_ = c0[(rows-1)*rowStride+7]
	_ = m0[(rows-1)*rowStride+7]
	_ = y0[(rows-1)*rowStride+7]
	_ = k0[(rows-1)*rowStride+7]
	_ = dst[(rows-1)*4+787]
	p := jxrLoadUnsignedParams{s0: &c0[0], s1: &m0[0], s2: &y0[0], s3: &k0[0], dst: &dst[0], rowStrideBytes: int64(rowStride) * 2, rows: int64(rows), mask8: uint32(mask8), scale: uint32(scale), biasScaled: halfBiasScaled}
	return jxrLoadCMYKPlanar8NEON(&p)
}

// jxrLoadCMYKInterleaved8 批量去交错装载多行八像素交织CMYK并执行正向YUVK变换，使用ARM64 NEON路径
// 入参: src 源首行切片, dst 目标微块分量零切片, rows 行数, rowStride 源行元素步长, mask8 位宽超界掩码, scale 左移位数, halfBiasScaled 半缩放偏置
// 返回: bool 全部样本通过位宽校验并写出时为真
func jxrLoadCMYKInterleaved8(src []uint16, dst []int32, rows, rowStride int, mask8 uint16, scale uint8, halfBiasScaled int32) bool {
	if rows <= 0 {
		return true
	}
	_ = src[(rows-1)*rowStride+31]
	_ = dst[(rows-1)*4+787]
	p := jxrLoadUnsignedParams{s0: &src[0], dst: &dst[0], rowStrideBytes: int64(rowStride) * 2, rows: int64(rows), stride: 4, mask8: uint32(mask8), scale: uint32(scale), biasScaled: halfBiasScaled}
	return jxrLoadCMYKInterleaved8NEON(&p)
}

// jxrPackUint16ToByteRow 将十六位切片低字节连续收缩写入八位字节切片，使用ARM64 NEON路径
// 入参: src 源十六位切片, dst 目标八位字节切片
func jxrPackUint16ToByteRow(src []uint16, dst []byte) {
	n := min(len(src), len(dst))
	if n <= 0 {
		return
	}
	if n >= 16 {
		vec := n &^ 15
		_ = src[vec-1]
		_ = dst[vec-1]
		jxrPackUint16ToByteRowNEON(&src[0], &dst[0], vec)
		if vec < n {
			jxrPackUint16ToByteRowScalar(src[vec:n], dst[vec:n])
		}
		return
	}
	jxrPackUint16ToByteRowScalar(src[:n], dst[:n])
}

// jxrPackPlanar8ToRGBA8Row 将三或四平面十六位低字节交织打包为八位RGBA切片，使用ARM64 NEON路径
// 入参: r0, g0, b0 三个颜色平面切片, a0 可选透明度平面切片，为nil时填充255, dst 目标八位RGBA字节切片
func jxrPackPlanar8ToRGBA8Row(r0, g0, b0, a0 []uint16, dst []byte) {
	n := min(len(r0), len(g0), len(b0), len(dst)/4)
	if a0 != nil {
		n = min(n, len(a0))
	}
	if n <= 0 {
		return
	}
	if n >= 8 {
		vec := n &^ 7
		_ = r0[vec-1]
		_ = g0[vec-1]
		_ = b0[vec-1]
		_ = dst[vec*4-1]
		var ap *uint16
		if a0 != nil {
			_ = a0[vec-1]
			ap = &a0[0]
		}
		jxrPackPlanar8ToRGBA8RowNEON(&r0[0], &g0[0], &b0[0], ap, &dst[0], vec)
		if vec < n {
			var at []uint16
			if a0 != nil {
				at = a0[vec:n]
			}
			jxrPackPlanar8ToRGBA8RowScalar(r0[vec:n], g0[vec:n], b0[vec:n], at, dst[vec*4:n*4])
		}
		return
	}
	jxrPackPlanar8ToRGBA8RowScalar(r0[:n], g0[:n], b0[:n], a0, dst[:n*4])
}

// jxrScaleChroma2xBlocksInt32 按块位图对最多八个十六元素色度块原地执行二倍缩放，使用ARM64 NEON路径
// 入参: chunk 连续十六元素块切片, mask 低八位中置位对应需乘二缩放的块
func jxrScaleChroma2xBlocksInt32(chunk []int32, mask uint8) {
	if mask == 0 {
		return
	}
	hi := bits.Len8(mask)
	_ = chunk[hi*16-1]
	jxrScaleChroma2xBlocksInt32NEON(&chunk[0], uint32(mask))
}

// jxrDequantHighChannel32 按物理块脏位图校验并原地反量化单通道三十二位高通块，使用ARM64 NEON路径
// 入参: values 单通道长度二百五十六的三十二位高通系数切片, mask 非零物理块位图, factor 量化步长, minV, maxV 允许上下界
// 返回: bool 全部脏块均处于合法范围并完成反量化时为真
func jxrDequantHighChannel32(values []int32, mask uint16, factor, minV, maxV int32) bool {
	if mask == 0 {
		return true
	}
	hi := bits.Len16(mask)
	_ = values[hi*16-1]
	return jxrDequantHighChannel32NEON(&values[0], uint32(mask), factor, minV, maxV)
}

// jxrQuantHighChannel32Fast 执行高通块安全检查、原地量化并同步计算各物理块最大绝对值，使用ARM64 NEON路径
// 入参: values 单通道高通系数切片, blocks 有效块数, factor 量化步长, minQ, maxQ 量化上下界, longWord 是否使用三十二位范围, maxAbs 可选输出逐块最大绝对值
// 返回: bool 全部输入处于安全范围并完成量化时为真
func jxrQuantHighChannel32Fast(values []int32, blocks int, factor, minQ, maxQ int32, longWord bool, maxAbs *[16]int32) bool {
	if blocks <= 0 {
		return true
	}
	_ = values[blocks*16-1]
	limit := uint32(32768)
	if longWord {
		limit = 1 << 30
	}
	var mp *int32
	if maxAbs != nil {
		mp = &maxAbs[0]
	}
	p := jxrQuantHighParams{
		values: &values[0],
		maxAbs: mp,
		blocks: int64(blocks),
		factor: factor,
		half:   factor >> 1,
		minQ:   minQ,
		maxQ:   maxQ,
		limit:  limit,
	}
	if factor&(factor-1) == 0 {
		p.isPow2 = 1
		p.shift = uint32(bits.TrailingZeros32(uint32(factor)))
		p.evenMask = (factor >> 1) - 1
	} else {
		sh := uint32(bits.Len32(uint32(factor)) - 1)
		p.inv32 = uint32(((uint64(1) << (32 + sh)) + uint64(factor) - 1) / uint64(factor))
		p.shift = 32 + sh
		p.evenMask = int32(1 - factor&1)
	}
	return jxrQuantHighChannel32FastNEON(&p)
}
