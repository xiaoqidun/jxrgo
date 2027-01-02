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

//go:build (!amd64 && !arm64) || purego

package jxrgo

// jxrInverse4Int32 在无SIMD回退平台执行单个四乘四块的纯三十二位标量逆变换
// 入参: v 处于安全范围的十六个三十二位变换系数指针
func jxrInverse4Int32(v *[16]int32) {
	jxrInverse4Int32Scalar(v)
}

// jxrInverse4Batch8Int32 在无SIMD回退平台校验并执行八个连续四乘四块的纯三十二位标量逆变换
// 入参: dst 目标样本切片, src 源高通切片, dc 低通切片, longWord 是否使用三十二位范围
// 返回: bool 全部八块均处于安全范围内并完成写入时为真
func jxrInverse4Batch8Int32(dst, src, dc []int32, longWord bool) bool {
	return jxrInverse4BatchScalar(dst, src, dc, 8, longWord)
}

// jxrInverse4Batch4Int32 在无SIMD回退平台校验并执行四个连续四乘四块的纯三十二位标量逆变换
// 入参: dst 目标样本切片, src 源高通切片, dc 低通切片, longWord 是否使用三十二位范围
// 返回: bool 全部四块均处于安全范围内并完成写入时为真
func jxrInverse4Batch4Int32(dst, src, dc []int32, longWord bool) bool {
	return jxrInverse4BatchScalar(dst, src, dc, 4, longWord)
}

// jxrForward4Int32 在无SIMD回退平台执行单个四乘四块的纯三十二位标量正变换
// 入参: v 处于安全范围的十六个三十二位样本指针
func jxrForward4Int32(v *[16]int32) {
	jxrForward4Int32Scalar(v)
}

// jxrForward4Batch8Int32 在无SIMD回退平台校验并执行八个连续四乘四块的纯三十二位标量正变换
// 入参: dst 目标系数切片, src 源样本切片, dc 非空时接收八个直流并将目标块首位置零, longWord 是否使用三十二位范围
// 返回: bool 全部八块均处于安全范围内并完成写入时为真
func jxrForward4Batch8Int32(dst, src, dc []int32, longWord bool) bool {
	return jxrForward4BatchScalar(dst, src, dc, 8, longWord)
}

// jxrForward4Batch4Int32 在无SIMD回退平台校验并执行四个连续四乘四块的纯三十二位标量正变换
// 入参: dst 目标系数切片, src 源样本切片, dc 非空时接收四个直流并将目标块首位置零, longWord 是否使用三十二位范围
// 返回: bool 全部四块均处于安全范围内并完成写入时为真
func jxrForward4Batch4Int32(dst, src, dc []int32, longWord bool) bool {
	return jxrForward4BatchScalar(dst, src, dc, 4, longWord)
}

// jxrOverlap4x4Int32 在无SIMD回退平台执行单个四乘四块的纯三十二位标量重叠后滤波
// 入参: v 处于安全范围的十六个三十二位输入值指针
func jxrOverlap4x4Int32(v *[16]int32) {
	jxrOverlap4x4Int32Scalar(v)
}

// jxrOverlap4x4PatchInt32 在无SIMD回退平台对四个二乘二微块执行安全检测与纯三十二位标量原地重叠后滤波
// 入参: s00, s01, s10, s11 四个长度不少于六的三十二位子块切片, longWord 是否使用三十二位范围
// 返回: bool 处于安全范围内并完成原地滤波时为真
func jxrOverlap4x4PatchInt32(s00, s01, s10, s11 []int32, longWord bool) bool {
	return jxrOverlap4x4PatchInt32Scalar(s00, s01, s10, s11, longWord)
}

// jxrOverlap4x4BandInt32 在无SIMD回退平台扫描整行四乘四重叠后滤波条带
// 入参: topBase 上半行首宏块切片, botBase 下半行首宏块切片, stride 宏块步长, startSub 起始子块号, blocksPerMB 每宏块子块数, count 总块数, longWord 是否使用三十二位范围
// 返回: int 已完成的重叠块数
func jxrOverlap4x4BandInt32(topBase, botBase []int32, stride, startSub, blocksPerMB, count int, longWord bool) int {
	return jxrOverlap4x4BandInt32Scalar(topBase, botBase, stride, startSub, blocksPerMB, count, longWord)
}

// jxrOverlap2x2BandInt32 在无SIMD回退平台扫描整行子采样色度二乘二重叠后滤波条带
// 入参: top 上行首宏块切片, bot 下行首宏块切片, stride 宏块步长, count 总块数, longWord 是否使用三十二位范围
// 返回: int 已完成的色度重叠块数
func jxrOverlap2x2BandInt32(top, bot []int32, stride, count int, longWord bool) int {
	return jxrOverlap2x2BandInt32Scalar(top, bot, stride, count, longWord)
}

// jxrPrefilter4x4Int32 在无SIMD回退平台执行单个四乘四块的纯三十二位标量重叠预滤波
// 入参: v 处于安全范围的十六个三十二位输入值指针
func jxrPrefilter4x4Int32(v *[16]int32) {
	jxrPrefilter4x4Int32Scalar(v)
}

// jxrPrefilter4x4PatchInt32 在无SIMD回退平台对四个二乘二微块执行安全检测与纯三十二位标量原地重叠预滤波
// 入参: s00, s01, s10, s11 四个长度不少于六的三十二位子块切片, longWord 是否使用三十二位范围
// 返回: bool 处于安全范围内并完成原地滤波时为真
func jxrPrefilter4x4PatchInt32(s00, s01, s10, s11 []int32, longWord bool) bool {
	return jxrPrefilter4x4PatchInt32Scalar(s00, s01, s10, s11, longWord)
}

// jxrPrefilter4x4BandInt32 在无SIMD回退平台扫描整行四乘四重叠预滤波条带
// 入参: topBase 上半行首宏块切片, botBase 下半行首宏块切片, stride 宏块步长, startSub 起始子块号, blocksPerMB 每宏块子块数, count 总块数, longWord 是否使用三十二位范围
// 返回: int 已完成的重叠块数
func jxrPrefilter4x4BandInt32(topBase, botBase []int32, stride, startSub, blocksPerMB, count int, longWord bool) int {
	return jxrPrefilter4x4BandInt32Scalar(topBase, botBase, stride, startSub, blocksPerMB, count, longWord)
}

// jxrPrefilter2x2BandInt32 在无SIMD回退平台扫描整行子采样色度二乘二重叠预滤波条带
// 入参: top 上行首宏块切片, bot 下行首宏块切片, stride 宏块步长, count 总块数, longWord 是否使用三十二位范围
// 返回: int 已完成的色度重叠块数
func jxrPrefilter2x2BandInt32(top, bot []int32, stride, count int, longWord bool) int {
	return jxrPrefilter2x2BandInt32Scalar(top, bot, stride, count, longWord)
}

// jxrPackGrayPlanar8 在无SIMD回退平台将同宏块相邻两微块共八像素安全打包为单平面无符号十六位样本
// 入参: src 首微块起始切片, dst 目标平面切片, offRound 偏置与舍入之和, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackGrayPlanar8(src []int32, dst []uint16, offRound, high int32, scale uint8) bool {
	return jxrPackGrayPlanar8Scalar(src, dst, offRound, high, scale)
}

// jxrPackRGBPlanar8 在无SIMD回退平台将同宏块相邻两微块共八像素执行YCoCg到RGB逆变换并写入三平面
// 入参: src 首微块分量零起始切片, d0, d1, d2 三个目标平面切片, offRound 偏置与舍入之和, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGBPlanar8(src []int32, d0, d1, d2 []uint16, offRound, high int32, scale uint8) bool {
	return jxrPackRGBPlanar8Scalar(src, d0, d1, d2, offRound, high, scale)
}

// jxrPackCMYKPlanar8 在无SIMD回退平台将同宏块相邻两微块共八像素执行YUVK到CMYK逆变换并写入四平面
// 入参: src 首微块分量零起始切片, d0, d1, d2, d3 四个目标平面切片, halfOff 半偏置, round 舍入量, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackCMYKPlanar8(src []int32, d0, d1, d2, d3 []uint16, halfOff, round, high int32, scale uint8) bool {
	return jxrPackCMYKPlanar8Scalar(src, d0, d1, d2, d3, halfOff, round, high, scale)
}

// jxrPackGrayPlanar4 在无SIMD回退平台将单个四像素微块安全打包为单平面无符号十六位样本
// 入参: src 源样本切片, dst 目标平面切片, offRound 偏置与舍入之和, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackGrayPlanar4(src []int32, dst []uint16, offRound, high int32, scale uint8) bool {
	return jxrPackGrayPlanar4Scalar(src, dst, offRound, high, scale)
}

// jxrPackRGBPlanar4 在无SIMD回退平台将单个四像素微块执行YCoCg到RGB逆变换并写入三平面
// 入参: s0, s1, s2 三分量源样本切片, d0, d1, d2 三个目标平面切片, offRound 偏置与舍入之和, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGBPlanar4(s0, s1, s2 []int32, d0, d1, d2 []uint16, offRound, high int32, scale uint8) bool {
	return jxrPackRGBPlanar4Scalar(s0, s1, s2, d0, d1, d2, offRound, high, scale)
}

// jxrPackCMYKPlanar4 在无SIMD回退平台将单个四像素微块执行YUVK到CMYK逆变换并写入四平面
// 入参: s0, s1, s2, s3 四分量源样本切片, d0, d1, d2, d3 四个目标平面切片, halfOff 半偏置, round 舍入量, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackCMYKPlanar4(s0, s1, s2, s3 []int32, d0, d1, d2, d3 []uint16, halfOff, round, high int32, scale uint8) bool {
	return jxrPackCMYKPlanar4Scalar(s0, s1, s2, s3, d0, d1, d2, d3, halfOff, round, high, scale)
}

// jxrPackGray8 在无SIMD回退平台将同宏块相邻两微块共八像素安全打包为八位灰度字节
// 入参: src 首微块起始切片, dst 目标字节切片, offRound 偏置与舍入之和, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackGray8(src []int32, dst []byte, offRound int32, scale uint8) bool {
	return jxrPackGray8Scalar(src, dst, offRound, scale)
}

// jxrPackRGB8 在无SIMD回退平台将同宏块相邻两微块共八像素执行YCoCg到RGB逆变换并交织写入八位不透明RGBA字节
// 入参: src 首微块分量零起始切片, dst 目标字节切片, offRound 偏置与舍入之和, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGB8(src []int32, dst []byte, offRound int32, scale uint8) bool {
	return jxrPackRGB8Scalar(src, dst, offRound, scale)
}

// jxrPackRGBA8 在无SIMD回退平台将同宏块相邻两微块共八像素及透明度执行YCoCg到RGB逆变换并交织写入八位非预乘RGBA字节
// 入参: src 主平面首微块分量零起始切片, alpha 透明度首微块起始切片, dst 目标字节切片, offRound 主平面偏置与舍入之和, aOffRound 透明度偏置与舍入之和, scale 主平面右移位数, aScale 透明度右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGBA8(src, alpha []int32, dst []byte, offRound, aOffRound int32, scale, aScale uint8) bool {
	return jxrPackRGBA8Scalar(src, alpha, dst, offRound, aOffRound, scale, aScale)
}

// jxrPackGray4 在无SIMD回退平台将单个四像素微块安全打包为八位灰度字节
// 入参: src 源样本切片, dst 目标字节切片, offRound 偏置与舍入之和, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackGray4(src []int32, dst []byte, offRound int32, scale uint8) bool {
	return jxrPackGray4Scalar(src, dst, offRound, scale)
}

// jxrPackRGB4 在无SIMD回退平台将单个四像素微块执行YCoCg到RGB逆变换并交织写入八位不透明RGBA字节
// 入参: s0, s1, s2 三分量源样本切片, dst 目标字节切片, offRound 偏置与舍入之和, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGB4(s0, s1, s2 []int32, dst []byte, offRound int32, scale uint8) bool {
	return jxrPackRGB4Scalar(s0, s1, s2, dst, offRound, scale)
}

// jxrPackRGBA4 在无SIMD回退平台将单个四像素微块及透明度执行YCoCg到RGB逆变换并交织写入八位非预乘RGBA字节
// 入参: s0, s1, s2, a 四分量源样本切片, dst 目标字节切片, offRound 主平面偏置与舍入之和, aOffRound 透明度偏置与舍入之和, scale 主平面右移位数, aScale 透明度右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGBA4(s0, s1, s2, a []int32, dst []byte, offRound, aOffRound int32, scale, aScale uint8) bool {
	return jxrPackRGBA4Scalar(s0, s1, s2, a, dst, offRound, aOffRound, scale, aScale)
}

// jxrPackCMYK8NRGBA64 在无SIMD回退平台将同宏块相邻两微块共八像素执行YUVK到CMYK逆变换并写入大端十六位NRGBA64字节
// 入参: src 首微块分量零起始切片, dst 目标字节切片, halfOff 半偏置, round 舍入量, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackCMYK8NRGBA64(src []int32, dst []byte, halfOff, round int32, scale uint8) bool {
	return jxrPackCMYK8NRGBA64Scalar(src, dst, halfOff, round, scale)
}

// jxrPackRGB16NRGBA64 在无SIMD回退平台对同宏块相邻两微块共八像素执行YCoCg到RGB逆变换并写入大端十六位NRGBA64字节
// 入参: src 首微块分量零起始切片, dst 目标字节切片, offRound 偏置与舍入之和, high 裁剪上限, scale 右移位数, scale8 是否按八位重复扩展至十六位
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGB16NRGBA64(src []int32, dst []byte, offRound, high int32, scale uint8, scale8 bool) bool {
	return jxrPackRGB16NRGBA64Scalar(src, dst, offRound, high, scale, scale8)
}

// jxrPackUpsampledRGB8Row 在无SIMD回退平台融合执行子采样宏块行的色度上采样、YCoCg逆变换与不透明RGBA8打包
// 入参: args 子采样宏块行参数
// 返回: int 已安全完成的完整宏块数
func jxrPackUpsampledRGB8Row(args *jxrUpsampleRowArgs) int {
	return jxrPackUpsampledRGB8RowScalar(args)
}

// jxrPackUpsampledRGBA8Row 在无SIMD回退平台融合执行子采样宏块行的色度上采样、YCoCg逆变换与含透明度NRGBA8打包
// 入参: args 子采样宏块行参数
// 返回: int 已安全完成的完整宏块数
func jxrPackUpsampledRGBA8Row(args *jxrUpsampleRowArgs) int {
	return jxrPackUpsampledRGBA8RowScalar(args)
}

// jxrPackUpsampledRGBPlanarRow 在无SIMD回退平台融合执行子采样宏块行的色度上采样、YCoCg逆变换并写入三平面十六位切片
// 入参: args 子采样宏块行参数
// 返回: int 已安全完成的完整宏块数
func jxrPackUpsampledRGBPlanarRow(args *jxrUpsampleRowArgs) int {
	return jxrPackUpsampledRGBPlanarRowScalar(args)
}

// jxrPackUpsampledRGBNRGBA64Row 在无SIMD回退平台融合执行子采样宏块行的色度上采样、YCoCg逆变换与大端NRGBA64打包
// 入参: args 子采样宏块行参数
// 返回: int 已安全完成的完整宏块数
func jxrPackUpsampledRGBNRGBA64Row(args *jxrUpsampleRowArgs) int {
	return jxrPackUpsampledRGBNRGBA64RowScalar(args)
}

// jxrICCFast8LinearRow 在无SIMD回退平台使用纯Go标量预乘列矩阵将整行八位RGB转换为线性scRGB浮点切片
// 入参: f 预乘列查找表指针, r0, g0, b0 源三通道切片, a0 可选透明度切片, step 像素步长, width 行宽, dst 目标线性浮点切片
func jxrICCFast8LinearRow(f *jxrICCMatrixFast8, r0, g0, b0, a0 []uint16, step, width int, dst []float64) {
	jxrICCFast8LinearRowScalar(f, r0, g0, b0, a0, step, width, dst)
}

// jxrICCFast8NRGBA8Row 在无SIMD回退平台使用纯Go标量预乘列矩阵将整行八位RGB转换为八位非预乘NRGBA字节
// 入参: f 预乘列查找表指针, r0, g0, b0 源三通道切片, a0 可选透明度切片, step 像素步长, width 行宽, dst 目标八位RGBA字节切片
func jxrICCFast8NRGBA8Row(f *jxrICCMatrixFast8, r0, g0, b0, a0 []uint16, step, width int, dst []byte) {
	jxrICCFast8NRGBA8RowScalar(f, r0, g0, b0, a0, step, width, dst)
}

// jxrICCFast8NRGBA64Row 在无SIMD回退平台使用纯Go标量预乘列矩阵将整行八位RGB转换为大端十六位NRGBA64字节
// 入参: f 预乘列查找表指针, r0, g0, b0 源三通道切片, a0 可选透明度切片, step 像素步长, width 行宽, dst 目标十六位大端RGBA字节切片
func jxrICCFast8NRGBA64Row(f *jxrICCMatrixFast8, r0, g0, b0, a0 []uint16, step, width int, dst []byte) {
	jxrICCFast8NRGBA64RowScalar(f, r0, g0, b0, a0, step, width, dst)
}

// jxrMat3RowF64 在无SIMD回退平台使用纯Go标量原地执行双精度三通道3x3矩阵乘
// 入参: x, y, z 待原地变换的三通道双精度切片, mat 三阶行优先变换矩阵指针, n 元素数量
func jxrMat3RowF64(x, y, z []float64, mat *[3][3]float64, n int) {
	jxrMat3RowF64Scalar(x, y, z, mat, n)
}

// jxrEvalCLUT3DRow 在无SIMD回退平台使用纯Go标量对三维整数ICC查找表执行整行四面体插值
// 入参: grid 已校验三维整数网格指针, in0, in1, in2 输入三通道切片, out0, out1, out2 输出三通道切片, n 像素数量
func jxrEvalCLUT3DRow(grid *jxrICCGrid, in0, in1, in2, out0, out1, out2 []float64, n int) {
	jxrEvalCLUT3DRowScalar(grid, in0, in1, in2, out0, out1, out2, n)
}

// jxrEvalCLUT4DRow 在无SIMD回退平台使用纯Go标量对四维整数ICC查找表执行整行轴零线性加三轴四面体插值
// 入参: grid 已校验四维整数网格指针, in0, in1, in2, in3 输入四通道切片, out0, out1, out2 输出三通道切片, n 像素数量
func jxrEvalCLUT4DRow(grid *jxrICCGrid, in0, in1, in2, in3, out0, out1, out2 []float64, n int) {
	jxrEvalCLUT4DRowScalar(grid, in0, in1, in2, in3, out0, out1, out2, n)
}

// jxrPackFloat32Gray8 在无SIMD回退平台将八像素常规灰度样本组装为单精度浮点位模式
// 入参: src 首微块起始切片, dst 目标八元素浮点位切片, p 只读位域常量表
// 返回: bool 全部八像素命中常规路径时为真
func jxrPackFloat32Gray8(src []int32, dst []uint32, p *jxrFloat32PackParams) bool {
	return jxrPackFloat32Gray8Scalar(src, dst, p)
}

// jxrPackFloat32GrayA8 在无SIMD回退平台将八像素灰度与透明度单趟交织组装为单精度浮点位模式
// 入参: src 主平面首微块起始切片, alpha 透明度首微块起始切片, dst 目标十六元素交织切片, p 只读位域常量表
// 返回: bool 全部八像素命中常规路径时为真
func jxrPackFloat32GrayA8(src, alpha []int32, dst []uint32, p *jxrFloat32PackParams) bool {
	return jxrPackFloat32GrayA8Scalar(src, alpha, dst, p)
}

// jxrPackFloat32RGB8 在无SIMD回退平台将八像素YCoCg逆变换并交织组装为RGB单精度浮点位模式
// 入参: src 首微块分量零起始切片, dst 目标二十四元素交织切片, p 只读位域常量表
// 返回: bool 全部八像素命中常规路径时为真
func jxrPackFloat32RGB8(src []int32, dst []uint32, p *jxrFloat32PackParams) bool {
	return jxrPackFloat32RGB8Scalar(src, dst, p)
}

// jxrPackFloat32RGBA8 在无SIMD回退平台将八像素YCoCg与透明度单趟交织组装为RGBA单精度浮点位模式
// 入参: src 主平面首微块分量零起始切片, alpha 透明度首微块起始切片, dst 目标三十二元素交织切片, p 只读位域常量表
// 返回: bool 全部八像素命中常规路径时为真
func jxrPackFloat32RGBA8(src, alpha []int32, dst []uint32, p *jxrFloat32PackParams) bool {
	return jxrPackFloat32RGBA8Scalar(src, alpha, dst, p)
}

// jxrPackFloat32PlanarRGB8 在无SIMD回退平台将八像素YCoCg逆变换并分平面组装为RGB单精度浮点位模式
// 入参: src 首微块分量零起始切片, d0, d1, d2 三个目标八元素浮点位切片, p 只读位域常量表
// 返回: bool 全部八像素命中常规路径时为真
func jxrPackFloat32PlanarRGB8(src []int32, d0, d1, d2 []uint32, p *jxrFloat32PackParams) bool {
	return jxrPackFloat32PlanarRGB8Scalar(src, d0, d1, d2, p)
}

// jxrDisplayFloat32ToWord8 在无SIMD回退平台将八个单精度浮点位模式转换为十六位显示样本
// 入参: bits 八元素单精度浮点位切片, dst 目标八元素十六位显示切片, linear 是否执行线性到sRGB转换
// 返回: bool 完成转换时为真
func jxrDisplayFloat32ToWord8(bits []uint32, dst []uint16, linear bool) bool {
	return jxrDisplayFloat32ToWord8Scalar(bits, dst, linear)
}

// jxrPackFloat16Gray8 在无SIMD回退平台将八像素灰度样本组装为半精度浮点位模式
// 入参: src 首微块起始切片, dst 目标八元素十六位切片, scaled 是否缩放
// 返回: bool 完成写出时为真
func jxrPackFloat16Gray8(src []int32, dst []uint16, scaled bool) bool {
	return jxrPackFloat16Gray8Scalar(src, dst, scaled)
}

// jxrPackFloat16GrayA8 在无SIMD回退平台将八像素灰度与透明度单趟交织组装为半精度浮点位模式
// 入参: src 主平面首微块起始切片, alpha 透明度首微块起始切片, dst 目标十六元素交织切片, scaled 主平面是否缩放, aScaled 透明度是否缩放
// 返回: bool 完成写出时为真
func jxrPackFloat16GrayA8(src, alpha []int32, dst []uint16, scaled, aScaled bool) bool {
	return jxrPackFloat16GrayA8Scalar(src, alpha, dst, scaled, aScaled)
}

// jxrPackFloat16RGB8 在无SIMD回退平台将八像素YCoCg逆变换并交织组装为RGB半精度浮点位模式
// 入参: src 首微块分量零起始切片, dst 目标二十四元素交织切片, scaled 是否缩放
// 返回: bool 全部八像素无溢出并写出时为真
func jxrPackFloat16RGB8(src []int32, dst []uint16, scaled bool) bool {
	return jxrPackFloat16RGB8Scalar(src, dst, scaled)
}

// jxrPackFloat16RGBA8 在无SIMD回退平台将八像素YCoCg与透明度单趟交织组装为RGBA半精度浮点位模式
// 入参: src 主平面首微块分量零起始切片, alpha 透明度首微块起始切片, dst 目标三十二元素交织切片, scaled 主平面是否缩放, aScaled 透明度是否缩放
// 返回: bool 全部八像素无溢出并写出时为真
func jxrPackFloat16RGBA8(src, alpha []int32, dst []uint16, scaled, aScaled bool) bool {
	return jxrPackFloat16RGBA8Scalar(src, alpha, dst, scaled, aScaled)
}

// jxrPackFloat16PlanarRGB8 在无SIMD回退平台将八像素YCoCg逆变换并分平面组装为RGB半精度浮点位模式
// 入参: src 首微块分量零起始切片, d0, d1, d2 三个目标八元素十六位切片, scaled 是否缩放
// 返回: bool 全部八像素无溢出并写出时为真
func jxrPackFloat16PlanarRGB8(src []int32, d0, d1, d2 []uint16, scaled bool) bool {
	return jxrPackFloat16PlanarRGB8Scalar(src, d0, d1, d2, scaled)
}

// jxrPackGrayAInterleaved8 在无SIMD回退平台将八像素灰度与透明度单趟交织打包为十六位无符号切片
// 入参: src 主平面首微块起始切片, alpha 透明度首微块起始切片, dst 目标十六元素切片, offRound 主偏置舍入, aOffRound 透明偏置舍入, high 主上限, aHigh 透明上限, scale 主移位, aScale 透明移位
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackGrayAInterleaved8(src, alpha []int32, dst []uint16, offRound, aOffRound, high, aHigh int32, scale, aScale uint8) bool {
	return jxrPackGrayAInterleaved8Scalar(src, alpha, dst, offRound, aOffRound, high, aHigh, scale, aScale)
}

// jxrPackRGBInterleaved8 在无SIMD回退平台将八像素YCoCg逆变换并交织打包为RGB十六位无符号切片
// 入参: src 首微块分量零起始切片, dst 目标二十四元素切片, offRound 偏置与舍入之和, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGBInterleaved8(src []int32, dst []uint16, offRound, high int32, scale uint8) bool {
	return jxrPackRGBInterleaved8Scalar(src, dst, offRound, high, scale)
}

// jxrPackRGBAInterleaved8 在无SIMD回退平台将八像素YCoCg与透明度单趟交织打包为RGBA十六位无符号切片
// 入参: src 主平面首微块分量零起始切片, alpha 透明度首微块起始切片, dst 目标三十二元素切片, offRound 主偏置舍入, aOffRound 透明偏置舍入, high 主上限, aHigh 透明上限, scale 主移位, aScale 透明移位
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackRGBAInterleaved8(src, alpha []int32, dst []uint16, offRound, aOffRound, high, aHigh int32, scale, aScale uint8) bool {
	return jxrPackRGBAInterleaved8Scalar(src, alpha, dst, offRound, aOffRound, high, aHigh, scale, aScale)
}

// jxrPackCMYKInterleaved8 在无SIMD回退平台将八像素YUVK逆变换并交织打包为CMYK十六位无符号切片
// 入参: src 首微块分量零起始切片, dst 目标三十二元素切片, halfOff 半偏置, round 舍入量, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackCMYKInterleaved8(src []int32, dst []uint16, halfOff, round, high int32, scale uint8) bool {
	return jxrPackCMYKInterleaved8Scalar(src, dst, halfOff, round, high, scale)
}

// jxrPackCMYKDirectInterleaved8 在无SIMD回退平台将八像素CMYKDirect重排并交织打包为十六位无符号切片
// 入参: src 首微块分量零起始切片, dst 目标三十二元素切片, offRound 偏置与舍入之和, high 裁剪上限, scale 右移位数
// 返回: bool 全部输入处于安全范围内并完成写入时为真
func jxrPackCMYKDirectInterleaved8(src []int32, dst []uint16, offRound, high int32, scale uint8) bool {
	return jxrPackCMYKDirectInterleaved8Scalar(src, dst, offRound, high, scale)
}

// jxrInverse4Batch4x2Int32 在无SIMD回退平台校验并合并执行两组各四个四乘四块的逆变换
// 入参: dst0, src0, dc0 第一组目标、源高通与低通切片, dst1, src1, dc1 第二组目标、源高通与低通切片, longWord 是否使用三十二位范围
// 返回: bool 全部八块均处于安全范围内并完成写入时为真
func jxrInverse4Batch4x2Int32(dst0, src0, dc0, dst1, src1, dc1 []int32, longWord bool) bool {
	return jxrInverse4Batch4x2Scalar(dst0, src0, dc0, dst1, src1, dc1, longWord)
}

// jxrForward4Batch4x2Int32 在无SIMD回退平台校验并合并执行两组各四个四乘四块的正变换
// 入参: dst0, src0, dc0 第一组目标、源样本与直流切片, dst1, src1, dc1 第二组目标、源样本与直流切片, longWord 是否使用三十二位范围
// 返回: bool 全部八块均处于安全范围内并完成写入时为真
func jxrForward4Batch4x2Int32(dst0, src0, dc0, dst1, src1, dc1 []int32, longWord bool) bool {
	return jxrForward4Batch4x2Scalar(dst0, src0, dc0, dst1, src1, dc1, longWord)
}

// jxrOverlap4V4Int32 在无SIMD回退平台对左右四列垂直边缘执行安全检测与一维四点重叠后滤波
// 入参: topL, botL 左两列上下微块切片, topR, botR 右两列上下微块切片, longWord 是否使用三十二位范围
// 返回: bool 全部四列均在安全范围内并完成原地滤波时为真
func jxrOverlap4V4Int32(topL, botL, topR, botR []int32, longWord bool) bool {
	return jxrOverlap4V4Int32Scalar(topL, botL, topR, botR, longWord)
}

// jxrPrefilter4V4Int32 在无SIMD回退平台对左右四列垂直边缘执行安全检测与一维四点重叠预滤波
// 入参: topL, botL 左两列上下微块切片, topR, botR 右两列上下微块切片, longWord 是否使用三十二位范围
// 返回: bool 全部四列均在安全范围内并完成原地滤波时为真
func jxrPrefilter4V4Int32(topL, botL, topR, botR []int32, longWord bool) bool {
	return jxrPrefilter4V4Int32Scalar(topL, botL, topR, botR, longWord)
}

// jxrOverlap4H2RowInt32 在无SIMD回退平台扫描双行水平边缘一维四点重叠后滤波条带
// 入参: base 起始宏块行基址切片, stride 宏块步长, startSub 起始子块号, blocksPerMB 每宏块子块数, count 总块数, longWord 是否使用三十二位范围
// 返回: int 已完成的水平块数
func jxrOverlap4H2RowInt32(base []int32, stride, startSub, blocksPerMB, count int, longWord bool) int {
	return jxrOverlap4H2RowInt32Scalar(base, stride, startSub, blocksPerMB, count, longWord)
}

// jxrPrefilter4H2RowInt32 在无SIMD回退平台扫描双行水平边缘一维四点重叠预滤波条带
// 入参: base 起始宏块行基址切片, stride 宏块步长, startSub 起始子块号, blocksPerMB 每宏块子块数, count 总块数, longWord 是否使用三十二位范围
// 返回: int 已完成的水平块数
func jxrPrefilter4H2RowInt32(base []int32, stride, startSub, blocksPerMB, count int, longWord bool) int {
	return jxrPrefilter4H2RowInt32Scalar(base, stride, startSub, blocksPerMB, count, longWord)
}

// jxrLoadGrayPlanar8 在无SIMD回退平台批量装载多行八像素单平面无符号灰度样本
// 入参: src 源首行切片, dst 目标微块切片, rows 行数, rowStride 源行元素步长, mask8 位宽超界掩码, scale 左移位数, biasScaled 缩放偏置
// 返回: bool 全部样本通过位宽校验并写出时为真
func jxrLoadGrayPlanar8(src []uint16, dst []int32, rows, rowStride int, mask8 uint16, scale uint8, biasScaled int32) bool {
	return jxrLoadGrayPlanar8Scalar(src, dst, rows, rowStride, mask8, scale, biasScaled)
}

// jxrLoadStrided8 在无SIMD回退平台批量装载带通道步长的多行八像素无符号样本
// 入参: src 源首行偏移切片, dst 目标微块切片, stride 源像素步长, rows 行数, rowStride 源行元素步长, mask8 位宽超界掩码, scale 左移位数, biasScaled 缩放偏置
// 返回: bool 全部样本通过位宽校验并写出时为真
func jxrLoadStrided8(src []uint16, dst []int32, stride, rows, rowStride int, mask8 uint16, scale uint8, biasScaled int32) bool {
	return jxrLoadStrided8Scalar(src, dst, stride, rows, rowStride, mask8, scale, biasScaled)
}

// jxrLoadRGBPlanar8 在无SIMD回退平台批量装载多行八像素三平面RGB并执行正向YCoCg变换
// 入参: r0, g0, b0 三个平面首行切片, dst 目标微块分量零切片, rows 行数, rowStride 源行元素步长, mask8 位宽超界掩码, scale 左移位数, biasScaled 缩放偏置
// 返回: bool 全部样本通过位宽校验并写出时为真
func jxrLoadRGBPlanar8(r0, g0, b0 []uint16, dst []int32, rows, rowStride int, mask8 uint16, scale uint8, biasScaled int32) bool {
	return jxrLoadRGBPlanar8Scalar(r0, g0, b0, dst, rows, rowStride, mask8, scale, biasScaled)
}

// jxrLoadRGBInterleaved8 在无SIMD回退平台批量装载多行八像素交织RGB或RGBA并执行正向YCoCg变换
// 入参: src 源首行切片, dst 目标微块分量零切片, stride 源像素步长, rows 行数, rowStride 源行元素步长, mask8 位宽超界掩码, scale 左移位数, biasScaled 缩放偏置
// 返回: bool 全部样本通过位宽校验并写出时为真
func jxrLoadRGBInterleaved8(src []uint16, dst []int32, stride, rows, rowStride int, mask8 uint16, scale uint8, biasScaled int32) bool {
	return jxrLoadRGBInterleaved8Scalar(src, dst, stride, rows, rowStride, mask8, scale, biasScaled)
}

// jxrLoadCMYKPlanar8 在无SIMD回退平台批量装载多行八像素四平面CMYK并执行正向YUVK变换
// 入参: c0, m0, y0, k0 四个平面首行切片, dst 目标微块分量零切片, rows 行数, rowStride 源行元素步长, mask8 位宽超界掩码, scale 左移位数, halfBiasScaled 半缩放偏置
// 返回: bool 全部样本通过位宽校验并写出时为真
func jxrLoadCMYKPlanar8(c0, m0, y0, k0 []uint16, dst []int32, rows, rowStride int, mask8 uint16, scale uint8, halfBiasScaled int32) bool {
	return jxrLoadCMYKPlanar8Scalar(c0, m0, y0, k0, dst, rows, rowStride, mask8, scale, halfBiasScaled)
}

// jxrLoadCMYKInterleaved8 在无SIMD回退平台批量装载多行八像素交织CMYK并执行正向YUVK变换
// 入参: src 源首行切片, dst 目标微块分量零切片, rows 行数, rowStride 源行元素步长, mask8 位宽超界掩码, scale 左移位数, halfBiasScaled 半缩放偏置
// 返回: bool 全部样本通过位宽校验并写出时为真
func jxrLoadCMYKInterleaved8(src []uint16, dst []int32, rows, rowStride int, mask8 uint16, scale uint8, halfBiasScaled int32) bool {
	return jxrLoadCMYKInterleaved8Scalar(src, dst, rows, rowStride, mask8, scale, halfBiasScaled)
}

// jxrPackUint16ToByteRow 在无SIMD回退平台将十六位切片低字节连续收缩写入八位字节切片
// 入参: src 源十六位切片, dst 目标八位字节切片
func jxrPackUint16ToByteRow(src []uint16, dst []byte) {
	jxrPackUint16ToByteRowScalar(src, dst)
}

// jxrPackPlanar8ToRGBA8Row 在无SIMD回退平台将三或四平面十六位低字节交织打包为八位RGBA切片
// 入参: r0, g0, b0 三个颜色平面切片, a0 可选透明度平面切片，为nil时填充255, dst 目标八位RGBA字节切片
func jxrPackPlanar8ToRGBA8Row(r0, g0, b0, a0 []uint16, dst []byte) {
	jxrPackPlanar8ToRGBA8RowScalar(r0, g0, b0, a0, dst)
}

// jxrScaleChroma2xBlocksInt32 在无SIMD回退平台按块位图对最多八个十六元素色度块原地执行二倍缩放
// 入参: chunk 连续十六元素块切片, mask 低八位中置位对应需乘二缩放的块
func jxrScaleChroma2xBlocksInt32(chunk []int32, mask uint8) {
	jxrScaleChroma2xBlocksInt32Scalar(chunk, mask)
}

// jxrDequantHighChannel32 在无SIMD回退平台按物理块脏位图校验并原地反量化单通道三十二位高通块
// 入参: values 单通道长度二百五十六的三十二位高通系数切片, mask 非零物理块位图, factor 量化步长, minV, maxV 允许上下界
// 返回: bool 全部脏块均处于合法范围并完成反量化时为真
func jxrDequantHighChannel32(values []int32, mask uint16, factor, minV, maxV int32) bool {
	return jxrDequantHighChannel32Scalar(values, mask, factor, minV, maxV)
}

// jxrQuantHighChannel32Fast 在无SIMD回退平台执行高通块安全检查、原地量化并同步计算各物理块最大绝对值
// 入参: values 单通道高通系数切片, blocks 有效块数, factor 量化步长, minQ, maxQ 量化上下界, longWord 是否使用三十二位范围, maxAbs 可选输出逐块最大绝对值
// 返回: bool 全部输入处于安全范围并完成量化时为真
func jxrQuantHighChannel32Fast(values []int32, blocks int, factor, minQ, maxQ int32, longWord bool, maxAbs *[16]int32) bool {
	return jxrQuantHighChannel32FastScalar(values, blocks, factor, minQ, maxQ, longWord, maxAbs)
}
