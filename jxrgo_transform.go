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

import "context"

// jxrInversePermutation 保存逆变换系数重排位置表
var jxrInversePermutation = [16]uint8{0, 8, 4, 13, 2, 15, 3, 14, 1, 12, 5, 9, 7, 11, 6, 10}

// jxrInverse4 执行四乘四整数逆变换，阶段内各子变换使用独立系数
// 入参: values 有界的十六个变换系数，原地替换为重建值, check 局部变量校验状态
func jxrInverse4(values *[16]int64, check *jxrArithmetic) {
	if check == nil || jxrSafeBlock16(values, check.longWord) {
		jxrInverse4Fast(values)
		return
	}
	var v [16]int64
	for i, at := range jxrInversePermutation {
		v[at] = check.value(values[i])
	}
	v[0], v[1], v[4], v[5] = jxrT2x2(v[0], v[1], v[4], v[5], 1, check)
	v[2], v[3], v[6], v[7] = jxrInverseOdd(v[2], v[3], v[6], v[7], check)
	v[8], v[12], v[9], v[13] = jxrInverseOdd(v[8], v[12], v[9], v[13], check)
	v[10], v[11], v[14], v[15] = jxrInverseOddOdd(v[10], v[11], v[14], v[15], false, check)
	v[0], v[3], v[12], v[15] = jxrT2x2(v[0], v[3], v[12], v[15], 0, check)
	v[5], v[6], v[9], v[10] = jxrT2x2(v[5], v[6], v[9], v[10], 0, check)
	v[1], v[2], v[13], v[14] = jxrT2x2(v[1], v[2], v[13], v[14], 0, check)
	v[4], v[7], v[8], v[11] = jxrT2x2(v[4], v[7], v[8], v[11], 0, check)
	*values = v
}

// jxrT2x2 执行带指定舍入量的四点整数变换
// 入参: a, b, c, d 有界输入值, round 零或一的舍入量, check 局部变量校验状态
// 返回: int64 四个变换值
func jxrT2x2(a, b, c, d, round int64, check *jxrArithmetic) (int64, int64, int64, int64) {
	a = check.value(a + d)
	b = check.value(b - c)
	t := check.value((a - b + round) >> 1)
	oldC := c
	c, d = check.value(t-d), check.value(t-oldC)
	a = check.value(a - d)
	b = check.value(b + c)
	return a, b, c, d
}

// jxrInverseOdd 执行单奇频分量的四点整数逆变换
// 入参: a, b, c, d 有界输入值, check 局部变量校验状态
// 返回: int64 四个变换值
func jxrInverseOdd(a, b, c, d int64, check *jxrArithmetic) (int64, int64, int64, int64) {
	b = check.value(b + d)
	a = check.value(a - c)
	d = check.value(d - (b >> 1))
	c = check.value(c + ((a + 1) >> 1))
	a = check.value(a - ((3*b + 4) >> 3))
	b = check.value(b + ((3*a + 4) >> 3))
	c = check.value(c - ((3*d + 4) >> 3))
	d = check.value(d + ((3*c + 4) >> 3))
	c = check.value(c - ((b + 1) >> 1))
	d = check.value(((a + 1) >> 1) - d)
	b = check.value(b + c)
	a = check.value(a - d)
	return a, b, c, d
}

// jxrInverseOddOdd 执行双奇频分量的逆变换或重叠后滤波变换
// 入参: a, b, c, d 有界输入值, post 是否采用重叠后滤波的舍入和符号规则, check 局部变量校验状态
// 返回: int64 四个变换值
func jxrInverseOddOdd(a, b, c, d int64, post bool, check *jxrArithmetic) (int64, int64, int64, int64) {
	d = check.value(d + a)
	c = check.value(c - b)
	t1, t2 := check.value(d>>1), check.value(c>>1)
	a = check.value(a - t1)
	b = check.value(b + t2)
	r1, r2 := int64(3), int64(3)
	if post {
		r1, r2 = 6, 2
	}
	a = check.value(a - ((b*3 + r1) >> 3))
	b = check.value(b + ((a*3 + r2) >> 2))
	a = check.value(a - ((b*3 + 4) >> 3))
	b = check.value(b - t2)
	a = check.value(a + t1)
	c = check.value(c + b)
	d = check.value(d - a)
	if !post {
		b, c = check.value(-b), check.value(-c)
	}
	return a, b, c, d
}

// jxrT2 执行两点整数逆变换
// 入参: a, b 有界输入值, check 局部变量校验状态
// 返回: int64 两个变换值
func jxrT2(a, b int64, check *jxrArithmetic) (int64, int64) {
	a = check.value(a - ((b + 1) >> 1))
	b = check.value(b + a)
	return a, b
}

// jxrInverse4Fast 执行无校验的四乘四整数逆变换六十四位快路径
// 入参: values 处于安全范围的十六个变换系数，原地替换为重建值
func jxrInverse4Fast(values *[16]int64) {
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

// jxrInverseFirstBlock 原地执行单个通道块的首级逆变换，安全范围内走三十二位快路，超界回退六十四位精确校验路径
// 入参: src 长度十六的系数切片, i 通道下标, color 内部颜色格式, scaled 是否存在色度缩放, longWord 是否使用三十二位范围
// 返回: error 数值范围错误
func jxrInverseFirstBlock(src []int32, i int, color uint8, scaled, longWord bool) error {
	block := (*[16]int32)(src)
	if jxrSafeBlock16Int32(block, longWord) {
		if i != 0 && color == 1 {
			a, b, cv, d := jxrT2x2FastInt32(block[0], block[1], block[2], block[3], 0)
			b, cv = cv, b
			if scaled {
				a *= 2
				b *= 2
				cv *= 2
				d *= 2
			}
			block[0], block[1], block[2], block[3] = a, b, cv, d
		} else if i != 0 && color == 2 {
			v0, v4 := jxrT2FastInt32(block[0], block[4])
			v0, v1, v2, v3 := jxrT2x2FastInt32(v0, block[1], block[2], block[3], 0)
			v1, v2 = v2, v1
			v4, v6, v5, v7 := jxrT2x2FastInt32(v4, block[6], block[5], block[7], 0)
			v5, v6 = v6, v5
			if scaled {
				v0 *= 2
				v1 *= 2
				v2 *= 2
				v3 *= 2
				v4 *= 2
				v5 *= 2
				v6 *= 2
				v7 *= 2
			}
			block[0], block[1], block[2], block[3] = v0, v1, v2, v3
			block[4], block[5], block[6], block[7] = v4, v5, v6, v7
		} else {
			jxrInverse4Int32(block)
			if i != 0 && scaled {
				for j := range 16 {
					block[j] *= 2
				}
			}
		}
		return nil
	}
	values := [16]int64{
		int64(src[0]), int64(src[1]), int64(src[2]), int64(src[3]),
		int64(src[4]), int64(src[5]), int64(src[6]), int64(src[7]),
		int64(src[8]), int64(src[9]), int64(src[10]), int64(src[11]),
		int64(src[12]), int64(src[13]), int64(src[14]), int64(src[15]),
	}
	if err := checkJXRWords(values[:], longWord); err != nil {
		return err
	}
	check := newJXRArithmetic(longWord)
	count := 16
	if i != 0 && color == 1 {
		values[0], values[1], values[2], values[3] = jxrT2x2(values[0], values[1], values[2], values[3], 0, &check)
		values[1], values[2] = values[2], values[1]
		count = 4
	} else if i != 0 && color == 2 {
		values[0], values[4] = jxrT2(values[0], values[4], &check)
		values[0], values[1], values[2], values[3] = jxrT2x2(values[0], values[1], values[2], values[3], 0, &check)
		values[1], values[2] = values[2], values[1]
		values[4], values[6], values[5], values[7] = jxrT2x2(values[4], values[6], values[5], values[7], 0, &check)
		values[5], values[6] = values[6], values[5]
		count = 8
	} else {
		jxrInverse4(&values, &check)
	}
	if err := check.error(); err != nil {
		return err
	}
	if i != 0 && scaled {
		for j := range count {
			values[j] *= 2
		}
	}
	if err := checkJXRWords(values[:count], longWord); err != nil {
		return err
	}
	for j := range count {
		src[j] = int32(values[j])
	}
	return nil
}

// jxrInverseSecondBlocksFallback 在批处理触发安全边界回退时逐块执行三十二位快路或六十四位精确范围校验
// 入参: outHigh 目标连续样本切片, srcHigh 源连续高通切片, dc 连续低通重建切片, count 块数, longWord 是否使用三十二位范围
// 返回: error 数值范围错误
func jxrInverseSecondBlocksFallback(outHigh, srcHigh, dc []int32, count int, longWord bool) error {
	for b := range count {
		src := srcHigh[b*16 : b*16+16]
		dst := outHigh[b*16 : b*16+16]
		v32 := [16]int32{
			dc[b], src[1], src[2], src[3],
			src[4], src[5], src[6], src[7],
			src[8], src[9], src[10], src[11],
			src[12], src[13], src[14], src[15],
		}
		if jxrSafeBlock16Int32(&v32, longWord) {
			jxrInverse4Int32(&v32)
			copy(dst, v32[:])
			continue
		}
		values := [16]int64{
			int64(v32[0]), int64(v32[1]), int64(v32[2]), int64(v32[3]),
			int64(v32[4]), int64(v32[5]), int64(v32[6]), int64(v32[7]),
			int64(v32[8]), int64(v32[9]), int64(v32[10]), int64(v32[11]),
			int64(v32[12]), int64(v32[13]), int64(v32[14]), int64(v32[15]),
		}
		if err := checkJXRWords(values[:], longWord); err != nil {
			return err
		}
		check := newJXRArithmetic(longWord)
		jxrInverse4(&values, &check)
		if err := check.error(); err != nil {
			return err
		}
		if err := checkJXRWords(values[:], longWord); err != nil {
			return err
		}
		for j := range 16 {
			dst[j] = int32(values[j])
		}
	}
	return nil
}

// jxrForward4 执行四乘四可逆整数正变换，输出排列对应解码端的系数顺序
// 入参: values 有界的十六个样本，原地替换为变换系数, check 局部变量校验状态
func jxrForward4(values *[16]int64, check *jxrArithmetic) {
	if check == nil || jxrSafeBlock16(values, check.longWord) {
		jxrForward4Fast(values)
		return
	}
	v := *values
	v[0], v[3], v[12], v[15] = jxrT2x2(v[0], v[3], v[12], v[15], 0, check)
	v[5], v[6], v[9], v[10] = jxrT2x2(v[5], v[6], v[9], v[10], 0, check)
	v[1], v[2], v[13], v[14] = jxrT2x2(v[1], v[2], v[13], v[14], 0, check)
	v[4], v[7], v[8], v[11] = jxrT2x2(v[4], v[7], v[8], v[11], 0, check)
	v[0], v[1], v[4], v[5] = jxrT2x2(v[0], v[1], v[4], v[5], 1, check)
	v[2], v[3], v[6], v[7] = jxrForwardOdd(v[2], v[3], v[6], v[7], check)
	v[8], v[12], v[9], v[13] = jxrForwardOdd(v[8], v[12], v[9], v[13], check)
	v[10], v[11], v[14], v[15] = jxrForwardOddOdd(v[10], v[11], v[14], v[15], false, check)
	for index, from := range jxrInversePermutation {
		values[index] = check.value(v[from])
	}
}

// jxrForwardOdd 执行单奇频四点整数正变换
// 入参: a, b, c, d 有界输入值, check 局部变量校验状态
// 返回: int64 四个变换值
func jxrForwardOdd(a, b, c, d int64, check *jxrArithmetic) (int64, int64, int64, int64) {
	b = check.value(b - c)
	a = check.value(a + d)
	c = check.value(c + ((b + 1) >> 1))
	d = check.value(((a + 1) >> 1) - d)
	b = check.value(b - ((3*a + 4) >> 3))
	a = check.value(a + ((3*b + 4) >> 3))
	d = check.value(d - ((3*c + 4) >> 3))
	c = check.value(c + ((3*d + 4) >> 3))
	d = check.value(d + (b >> 1))
	c = check.value(c - ((a + 1) >> 1))
	b = check.value(b - d)
	a = check.value(a + c)
	return a, b, c, d
}

// jxrForwardOddOdd 执行双奇频正变换或重叠预滤波中的对应变换
// 入参: a, b, c, d 有界输入值, pre 是否采用重叠预滤波的舍入和符号规则, check 局部变量校验状态
// 返回: int64 四个变换值
func jxrForwardOddOdd(a, b, c, d int64, pre bool, check *jxrArithmetic) (int64, int64, int64, int64) {
	if !pre {
		b, c = check.value(-b), check.value(-c)
	}
	d = check.value(d + a)
	c = check.value(c - b)
	t1, t2 := check.value(d>>1), check.value(c>>1)
	a = check.value(a - t1)
	b = check.value(b + t2)
	r1, r2 := int64(3), int64(3)
	if pre {
		r1, r2 = 6, 2
	}
	a = check.value(a + ((b*3 + 4) >> 3))
	b = check.value(b - ((a*3 + r2) >> 2))
	a = check.value(a + ((b*3 + r1) >> 3))
	b = check.value(b - t2)
	a = check.value(a + t1)
	c = check.value(c + b)
	d = check.value(d - a)
	return a, b, c, d
}

// jxrForward2 执行两点整数逆变换的可逆正向运算
// 入参: a, b 有界输入值, check 局部变量校验状态
// 返回: int64 两个变换值
func jxrForward2(a, b int64, check *jxrArithmetic) (int64, int64) {
	b = check.value(b - a)
	a = check.value(a + ((b + 1) >> 1))
	return a, b
}

// jxrForward4Fast 执行无校验的四乘四整数正变换快路径
// 入参: values 处于安全范围的十六个样本，原地替换为变换系数
func jxrForward4Fast(values *[16]int64) {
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

// inverseFirstContext 执行首级逆变换并恢复缩放色度，按宏块和分量响应取消
// 入参: ctx Context, h 图像头
// 返回: []jxrComponentView 首级重建系数视图, error 数值范围或取消错误
func (c *jxrCoefficients) inverseFirstContext(ctx context.Context, h *jxrHeader) ([]jxrComponentView, error) {
	if err := c.inverseFirstValuesContext(ctx, h); err != nil {
		return nil, err
	}
	return c.componentViews(h, false), nil
}

// inverseFirstValuesContext 原地执行首级数值步骤，不为不使用视图的连续行处理分配描述数组
// 入参: ctx Context, h 图像头
// 返回: error 数值范围或取消错误
func (c *jxrCoefficients) inverseFirstValuesContext(ctx context.Context, h *jxrHeader) error {
	total := len(c.info)
	if c.workers > 1 && total >= 64 {
		workers, chunkSize, tasks := jxrMacroChunkPlan(total, 32, c.workers)
		if workers > 1 {
			return runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
				start := task * chunkSize
				return c.inverseFirstRange(runCtx, h, start, min(start+chunkSize, total))
			})
		}
	}
	return c.inverseFirstRange(ctx, h, 0, total)
}

// inverseFirstRange 原地执行指定宏块区间的首级逆变换并恢复缩放色度，连续安全块聚合为4/8块SIMD批处理
// 入参: ctx Context, h 图像头, start 起始宏块, end 结束宏块
// 返回: error 数值范围或取消错误
func (c *jxrCoefficients) inverseFirstRange(ctx context.Context, h *jxrHeader, start, end int) error {
	longWord := h.longWord
	channels := c.plane.channels
	color := c.plane.color
	scaled := c.plane.scaled
	if color != 1 && color != 2 && (jxrUseAVX2 || jxrUseNEON) {
		for segStart := start; segStart < end; segStart += 64 {
			if err := ctx.Err(); err != nil {
				return err
			}
			segEnd := min(segStart+64, end)
			totalBlocks := (segEnd - segStart) * channels
			segLow := c.low[segStart*channels*16 : segEnd*channels*16]
			b := 0
			if jxrUseAVX2 {
				for ; b+8 <= totalBlocks; b += 8 {
					chunk := segLow[b*16 : b*16+128]
					dc := [8]int32{chunk[0], chunk[16], chunk[32], chunk[48], chunk[64], chunk[80], chunk[96], chunk[112]}
					if jxrInverse4Batch8Int32(chunk, chunk, dc[:], longWord) {
						if scaled && channels > 1 {
							for k := range 8 {
								if (b+k)%channels != 0 {
									blk := chunk[k*16 : k*16+16]
									for j := range 16 {
										blk[j] *= 2
									}
								}
							}
						}
						continue
					}
					for k := range 8 {
						if err := jxrInverseFirstBlock(chunk[k*16:k*16+16], (b+k)%channels, color, scaled, longWord); err != nil {
							return err
						}
					}
				}
			} else if jxrUseNEON {
				for ; b+4 <= totalBlocks; b += 4 {
					chunk := segLow[b*16 : b*16+64]
					dc := [4]int32{chunk[0], chunk[16], chunk[32], chunk[48]}
					if jxrInverse4Batch4Int32(chunk, chunk, dc[:], longWord) {
						if scaled && channels > 1 {
							for k := range 4 {
								if (b+k)%channels != 0 {
									blk := chunk[k*16 : k*16+16]
									for j := range 16 {
										blk[j] *= 2
									}
								}
							}
						}
						continue
					}
					for k := range 4 {
						if err := jxrInverseFirstBlock(chunk[k*16:k*16+16], (b+k)%channels, color, scaled, longWord); err != nil {
							return err
						}
					}
				}
			}
			for ; b < totalBlocks; b++ {
				if err := jxrInverseFirstBlock(segLow[b*16:b*16+16], b%channels, color, scaled, longWord); err != nil {
					return err
				}
			}
		}
		return ctx.Err()
	}
	if (color == 1 || color == 2) && (jxrUseAVX2 || jxrUseNEON) {
		batch := 4
		if jxrUseAVX2 {
			batch = 8
		}
		var lumaBuf [128]int32
		var dc [8]int32
		for segStart := start; segStart < end; segStart += 64 {
			if err := ctx.Err(); err != nil {
				return err
			}
			segEnd := min(segStart+64, end)
			at := segStart
			for ; at+batch <= segEnd; at += batch {
				for k := range batch {
					src := c.low[(at+k)*channels*16 : (at+k)*channels*16+16]
					dc[k] = src[0]
					copy(lumaBuf[k*16:k*16+16], src)
				}
				var ok bool
				if batch == 8 {
					ok = jxrInverse4Batch8Int32(lumaBuf[:128], lumaBuf[:128], dc[:8], longWord)
				} else {
					ok = jxrInverse4Batch4Int32(lumaBuf[:64], lumaBuf[:64], dc[:4], longWord)
				}
				if ok {
					for k := range batch {
						copy(c.low[(at+k)*channels*16:(at+k)*channels*16+16], lumaBuf[k*16:k*16+16])
					}
				} else {
					for k := range batch {
						if err := jxrInverseFirstBlock(c.low[(at+k)*channels*16:(at+k)*channels*16+16], 0, color, scaled, longWord); err != nil {
							return err
						}
					}
				}
				for k := range batch {
					low := c.lowMacro(at + k)
					for i := 1; i < channels; i++ {
						if err := jxrInverseFirstBlock(low[i*16:i*16+16], i, color, scaled, longWord); err != nil {
							return err
						}
					}
				}
			}
			for ; at < segEnd; at++ {
				low := c.lowMacro(at)
				for i := range channels {
					if err := jxrInverseFirstBlock(low[i*16:i*16+16], i, color, scaled, longWord); err != nil {
						return err
					}
				}
			}
		}
		return ctx.Err()
	}
	for at := start; at < end; at++ {
		if (at-start)&63 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		low := c.lowMacro(at)
		for i := range channels {
			if err := jxrInverseFirstBlock(low[i*16:i*16+16], i, color, scaled, longWord); err != nil {
				return err
			}
		}
	}
	return ctx.Err()
}

// inverseSecondContext 组合首级重建值与高通系数，原地执行二级逆变换并响应取消
// 入参: ctx Context, h 图像头
// 返回: []jxrComponentView 二级重建样本视图, error 数值范围或取消错误
func (c *jxrCoefficients) inverseSecondContext(ctx context.Context, h *jxrHeader) ([]jxrComponentView, error) {
	if err := c.inverseSecondValuesContext(ctx, h); err != nil {
		return nil, err
	}
	return c.componentViews(h, true), nil
}

// inverseSecondValuesContext 原地组合低通及高通执行二级数值步骤，调用方可复用既有样本视图
// 入参: ctx Context, h 图像头
// 返回: error 数值范围或取消错误
func (c *jxrCoefficients) inverseSecondValuesContext(ctx context.Context, h *jxrHeader) error {
	total := len(c.info)
	if c.workers > 1 && total >= 64 {
		workers, chunkSize, tasks := jxrMacroChunkPlan(total, 32, c.workers)
		if workers > 1 {
			return runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
				start := task * chunkSize
				return c.inverseSecondRange(runCtx, h, start, min(start+chunkSize, total))
			})
		}
	}
	return c.inverseSecondRange(ctx, h, 0, total)
}

// inverseSecondRange 原地执行指定宏块区间的二级逆变换
// 入参: ctx Context, h 图像头, start 起始宏块, end 结束宏块
// 返回: error 数值范围或取消错误
func (c *jxrCoefficients) inverseSecondRange(ctx context.Context, h *jxrHeader, start, end int) error {
	return c.inverseSecondRangeInto(ctx, h, start, end, c.high)
}

// inverseSecondRangeInto 执行指定宏块区间的二级逆变换并将结果直接写入dstHigh，dstHigh与c.high相同时为原地写入
// 入参: ctx Context, h 图像头, start 起始宏块, end 结束宏块, dstHigh 目标样本切片
// 返回: error 数值范围或取消错误
func (c *jxrCoefficients) inverseSecondRangeInto(ctx context.Context, h *jxrHeader, start, end int, dstHigh []int32) error {
	longWord := h.longWord
	channels := c.plane.channels
	color := c.plane.color
	highStride := channels * 256
	for at := start; at < end; at++ {
		if (at-start)&63 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		low := c.lowMacro(at)
		srcHigh := c.high[at*highStride : (at+1)*highStride]
		outHigh := dstHigh[at*highStride : (at+1)*highStride]
		for i := 0; i < channels; i++ {
			if i == 1 && color == 1 && channels >= 3 {
				if !jxrInverse4Batch4x2Int32(outHigh[256:320], srcHigh[256:320], low[16:20], outHigh[512:576], srcHigh[512:576], low[32:36], longWord) {
					if err := jxrInverseSecondBlocksFallback(outHigh[256:], srcHigh[256:], low[16:], 4, longWord); err != nil {
						return err
					}
					if err := jxrInverseSecondBlocksFallback(outHigh[512:], srcHigh[512:], low[32:], 4, longWord); err != nil {
						return err
					}
				}
				i++
				continue
			}
			blocks := 16
			if i != 0 && color == 1 {
				blocks = 4
			} else if i != 0 && color == 2 {
				blocks = 8
			}
			lowBase := i * 16
			highBase := i * 256
			block := 0
			if jxrUseAVX2 {
				for ; block+8 <= blocks; block += 8 {
					from := highBase + block*16
					if !jxrInverse4Batch8Int32(outHigh[from:from+128], srcHigh[from:from+128], low[lowBase+block:lowBase+block+8], longWord) {
						if err := jxrInverseSecondBlocksFallback(outHigh[from:], srcHigh[from:], low[lowBase+block:], 8, longWord); err != nil {
							return err
						}
					}
				}
			}
			for ; block+4 <= blocks; block += 4 {
				from := highBase + block*16
				if !jxrInverse4Batch4Int32(outHigh[from:from+64], srcHigh[from:from+64], low[lowBase+block:lowBase+block+4], longWord) {
					if err := jxrInverseSecondBlocksFallback(outHigh[from:], srcHigh[from:], low[lowBase+block:], 4, longWord); err != nil {
						return err
					}
				}
			}
		}
	}
	return ctx.Err()
}
