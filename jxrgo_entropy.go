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
	"fmt"
	"math/bits"
)

// jxrLongWordMin与jxrLongWordMax保存三十二位有符号系数的允许上下界
const (
	jxrLongWordMin = -int64(1) << 31
	jxrLongWordMax = int64(1)<<31 - 1
)

// jxrLevelBase 保存绝对值编码初值
var jxrLevelBase = [6]int64{2, 3, 4, 6, 10, 14}

// jxrLevelBits 保存绝对值初值对应的细化位数
var jxrLevelBits = [6]uint8{0, 0, 1, 2, 2, 2}

// jxrDCFlagsWriteCode 保存DC联合非零标志前缀码
var jxrDCFlagsWriteCode = jxrMakeWriteVLC(jxrMakeVLC([]string{"10", "001", "00001", "0001", "11", "010", "00000", "011"}))

// jxrAbsoluteWriteCode 保存双绝对值前缀码
var jxrAbsoluteWriteCode = [2][16]jxrWriteCode{
	jxrMakeWriteVLC(jxrMakeVLC([]string{"01", "10", "11", "001", "0001", "00000", "00001"})),
	jxrMakeWriteVLC(jxrMakeVLC([]string{"1", "01", "001", "0001", "00001", "000000", "000001"})),
}

// jxrLPTranspose 保存各分量尺寸对应的低通细化顺序
var jxrLPTranspose = [3][16]uint8{{0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15}, {0, 2, 1, 3, 4, 6, 5, 7}, {0, 2, 1, 3}}

// jxrLPChromaRemap 保存抽样色度联合编码的系数映射
var jxrLPChromaRemap = [7]uint8{4, 1, 2, 3, 5, 6, 7}

// jxrLPPatternWriteCode 保存低通联合非零标志前缀码
var jxrLPPatternWriteCode = [2][16]jxrWriteCode{
	jxrMakeWriteVLC(jxrMakeVLC([]string{"0", "100", "1010", "1011", "1100", "1101", "1110", "1111"})),
	jxrMakeWriteVLC(jxrMakeVLC([]string{"0", "10", "110", "111"})),
}

// jxrHPBlockOrder 保存四乘四高通块的分组扫描到行优先位置的映射
var jxrHPBlockOrder = [16]uint8{0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15}

// jxrCBPGroupCode 保存高通组及非抽样单分量块的双编码表
var jxrCBPGroupCode = [2][256]jxrCode{jxrMakeVLC([]string{"1", "01", "001", "0000", "0001"}), jxrMakeVLC([]string{"1", "000", "001", "010", "011"})}

// jxrCBPChromaCode 保存亮色联合高通块的双编码表
var jxrCBPChromaCode = [2][256]jxrCode{
	jxrMakeVLC([]string{"010", "00000", "0010", "00001", "00010", "1", "011", "00011", "0011"}),
	jxrMakeVLC([]string{"1", "001", "010", "0001", "000001", "011", "00001", "0000000", "0000001"}),
}

// jxrCBPGroupDelta 保存单分量高通组及块的编码表判别增量
var jxrCBPGroupDelta = [5]int{0, -1, 0, 1, 1}

// jxrCBPChromaDelta 保存亮色联合高通块的编码表判别增量
var jxrCBPChromaDelta = [9]int{2, 2, 1, 1, -1, -2, -2, -2, -3}

// jxrCBPRefineBits 保存块组位置细化的位数
var jxrCBPRefineBits = [6]uint8{0, 2, 1, 2, 2, 0}

// jxrCBPRefineOffset 保存块组位置细化的初始索引
var jxrCBPRefineOffset = [6]uint8{0, 4, 2, 8, 12, 1}

// jxrCBPRefineValue 保存块组非零位置的位掩码
var jxrCBPRefineValue = [16]uint8{0, 15, 3, 12, 1, 2, 4, 8, 5, 6, 9, 10, 7, 11, 13, 14}

// jxrCBP422Shift 保存4:2:2色度块组的行优先位偏移
var jxrCBP422Shift = [4]uint8{0, 1, 4, 5}

// jxrCBPGroupWriteCode 保存高通组及独立分量块数量的逐符号编码
var jxrCBPGroupWriteCode = [2][16]jxrWriteCode{jxrMakeWriteVLC(jxrCBPGroupCode[0]), jxrMakeWriteVLC(jxrCBPGroupCode[1])}

// jxrCBPChromaWriteCode 保存亮色联合高通块标志的逐符号编码
var jxrCBPChromaWriteCode = [2][16]jxrWriteCode{jxrMakeWriteVLC(jxrCBPChromaCode[0]), jxrMakeWriteVLC(jxrCBPChromaCode[1])}

// jxrThirdWriteCode 保存三符号前缀码
var jxrThirdWriteCode = jxrMakeWriteVLC(jxrMakeVLC([]string{"1", "01", "00"}))

// jxrChromaCountWriteCode 保存色度非零块数量前缀码
var jxrChromaCountWriteCode = jxrMakeWriteVLC(jxrMakeVLC([]string{"1", "01", "000", "001"}))

// jxrCBPRefineWriteCode 保存双非零块位置前缀码
var jxrCBPRefineWriteCode = [16]jxrWriteCode{3: {0, 2}, 5: {1, 2}, 6: {4, 3}, 9: {5, 3}, 10: {6, 3}, 12: {7, 3}}

// jxrCBPNibbleClass 保存四位掩码对应的标准位置细化类别
var jxrCBPNibbleClass = [16]uint8{0, 1, 1, 2, 1, 3, 3, 4, 1, 3, 3, 4, 2, 4, 4, 5}

// jxrCBPNibbleRef 保存四位掩码在对应细化类别中的索引
var jxrCBPNibbleRef = [16]uint8{0, 0, 1, 0, 2, 0, 1, 0, 3, 2, 3, 1, 1, 2, 3, 0}

// jxrRunBase 保存游程初值
var jxrRunBase = [15]uint8{1, 2, 3, 5, 7, 1, 2, 3, 5, 7, 1, 2, 3, 4, 5}

// jxrRunBits 保存游程细化位数
var jxrRunBits = [15]uint8{0, 0, 1, 1, 3, 0, 0, 1, 1, 2, 0, 0, 0, 0, 1}

// jxrRunBin 保存按最大游程选择的编码区间
var jxrRunBin = [15]int8{-1, -1, -1, -1, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0}

// jxrRunWriteCode 保存游程索引前缀码
var jxrRunWriteCode = jxrMakeWriteVLC(jxrMakeVLC([]string{"1", "01", "001", "0000", "0001"}))

// jxrLastIndexWriteCode 保存倒数第二位置索引前缀码
var jxrLastIndexWriteCode = jxrMakeWriteVLC(jxrMakeVLC([]string{"0", "110", "10", "111"}))

// jxrRunCombinedCode 保存按最大游程与游程值直接索引的合并游程编码表
var jxrRunCombinedCode = jxrMakeRunWriteTable()

// jxrAbsCodeTable 保存双表六位前缀索引的系数绝对值解码表
var jxrAbsCodeTable = jxrMakeAbsCodeTable()

// jxrAbsWriteTable 保存双表二至十七非逃逸绝对值的合并编码与判别增量查表
var jxrAbsWriteTable = jxrMakeAbsWriteTable()

// jxrAbsCode 保存绝对值六位前缀查表项的基值、位长、细化位数及判别增量
type jxrAbsCode struct {
	base  uint8
	used  uint8
	extra uint8
	delta int8
}

// jxrAbsWriteCode 保存非逃逸绝对值的合并码字、总位数及判别增量
type jxrAbsWriteCode struct {
	value uint16
	bits  uint8
	delta int8
}

// jxrFastBitSrc 保存内存切片寄存器化读取期间共享的只读码流上下文，缩小高频调用参数个数至寄存器上限内
type jxrFastBitSrc struct {
	b      *jxrBits
	data   []byte
	limit4 uint64
}

// jxrFastBits 保存单块或单通道快速位写入期间的六十四位局部累加寄存器与缓冲视图
type jxrFastBits struct {
	buf     []byte
	bytePos uint64
	acc     uint64
	used    uint
}

// jxrPairVLC 保存双编码表选择及累积判别值
type jxrPairVLC struct {
	table        uint8
	discriminant int
}

// jxrDC 保存分块DC系数的独立归一化和亮色编码状态
type jxrDC struct {
	model  jxrModel
	luma   jxrPairVLC
	chroma jxrPairVLC
}

// jxrLP 保存分块低通系数的编码、归一化、扫描及零块计数状态
type jxrLP struct {
	block     jxrBlock
	model     jxrModel
	scan      jxrScan
	countZero int
	countMax  int
}

// jxrHPControl 保存宏块高通的扫描方向、状态调整、空间模式及按需清零控制
type jxrHPControl struct {
	vertical bool
	reset    bool
	adapt    bool
	spatial  bool
	clean    bool
	trim     uint8
	dirty    []uint16
}

// jxrHP 保存高通频带的独立编码、归一化、双向扫描及块标志状态
type jxrHP struct {
	block jxrBlock
	model jxrModel
	scan  [2]jxrScan
	cbp   jxrCBP
}

// jxrCBP 保存高通块标志的编码表与逐分量组预测状态
type jxrCBP struct {
	group  jxrPairVLC
	block  jxrPairVLC
	state  [2]uint8
	ones   [2]int
	zeroes [2]int
}

// jxrRunValue 保存一个非零系数前的游程及有符号值
type jxrRunValue struct {
	run   uint8
	value int64
}

// jxrBlock 保存低通或高通频带独立的亮色编码状态
type jxrBlock struct {
	first [2]jxrMultiVLC
	index [2][2]jxrMultiVLC
	level [2]jxrPairVLC
}

// jxrMakeAbsCodeTable 展开双组绝对值六位前缀查找表，覆盖全部非逃逸及逃逸符号
// 返回: [2][64]jxrAbsCode 双表六十四项绝对值前缀查表
func jxrMakeAbsCodeTable() [2][64]jxrAbsCode {
	var table [2][64]jxrAbsCode
	codes := [2][7]string{
		{"01", "10", "11", "001", "0001", "00000", "00001"},
		{"1", "01", "001", "0001", "00001", "000000", "000001"},
	}
	for t := range 2 {
		for sym, code := range codes[t] {
			prefix := 0
			for _, bit := range code {
				prefix = prefix<<1 | int(bit-'0')
			}
			entry := jxrAbsCode{used: uint8(len(code))}
			if sym == 0 {
				entry.delta = 1
			} else if sym > 1 {
				entry.delta = -1
			}
			if sym < 6 {
				entry.base = uint8(jxrLevelBase[sym])
				entry.extra = jxrLevelBits[sym]
			}
			span := 1 << (6 - len(code))
			for at := prefix * span; at < (prefix+1)*span; at++ {
				table[t][at] = entry
			}
		}
	}
	return table
}

// newJXRDC 初始化分块DC系数的熵编解码状态
// 返回: jxrDC 初始状态
func newJXRDC() jxrDC {
	return jxrDC{model: newJXRModel(0)}
}

// readJXRFlexBlockTail 从指定系数索引起使用逐位读取完成高通块精细位并检查三十二位范围
// 入参: b 码流读取器, blockValues 长度为十六的块系数切片, width 模型细化位数, trim 截断位数, remaining 实际读取位数, startN 起始扫描索引
func readJXRFlexBlockTail(b *jxrBits, blockValues []int32, width, trim uint8, remaining uint, startN int) {
	for n := startN; n < 16; n++ {
		at := jxrLPTranspose[0][n]
		value := int64(blockValues[at])
		ref := int64(b.read(remaining))
		if value < 0 || value == 0 && ref != 0 && b.flag() {
			ref = -ref
		}
		combined := value<<width + ref<<trim
		if combined < jxrLongWordMin || combined > jxrLongWordMax {
			b.fail(fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid))
			return
		}
		blockValues[at] = int32(combined)
	}
}

// readJXRFlexZeroBlockTail 从指定系数索引起使用逐位读取完成零高通块精细位
// 入参: b 码流读取器, blockValues 长度为十六的块系数切片, trim 截断位数, remaining 实际读取位数, startN 起始扫描索引, wrote 已写入非零标志
// 返回: bool 块内是否写入任意非零精细位系数
func readJXRFlexZeroBlockTail(b *jxrBits, blockValues []int32, trim uint8, remaining uint, startN int, wrote bool) bool {
	for n := startN; n < 16; n++ {
		ref := int64(b.read(remaining))
		if ref != 0 {
			if b.flag() {
				ref = -ref
			}
			blockValues[jxrLPTranspose[0][n]] = int32(ref << trim)
			wrote = true
		}
	}
	return wrote
}

// readJXRFlexBlockReg 在寄存器位流状态上读取单个四乘四高通块的十五个高频系数的精细位，remaining不超过八时按四系数批量无分支移位拆解
// 入参: src 共享只读码流上下文, bytePos 下次填充字节偏移, cache 高位对齐位缓冲, avail 有效位数, dst 长度为十六的块系数指针, width 模型细化位数, trim 截断位数, remaining 实际读取位数
// 返回: uint64 更新后字节偏移, uint64 更新后位缓冲, uint 更新后有效位数, bool 是否仍在寄存器快路径
func readJXRFlexBlockReg(src *jxrFastBitSrc, bytePos, cache uint64, avail uint, dst *[16]int32, width, trim uint8, remaining uint) (uint64, uint64, uint, bool) {
	data, limit4 := src.data, src.limit4
	shift := 64 - remaining
	var ov uint64
	if remaining <= 8 {
		rem4 := remaining * 4
		need4 := (remaining + 1) * 4
		mask := int64(1)<<remaining - 1
		for g := range 3 {
			v0, v1, v2, v3 := int64(dst[g+4]), int64(dst[g+8]), int64(dst[g+12]), int64(dst[g+1])
			if v0 != 0 && v1 != 0 && v2 != 0 && v3 != 0 {
				if avail < rem4 {
					if bytePos <= limit4 {
						cache |= uint64(binary.BigEndian.Uint32(data[bytePos:bytePos+4])) << (32 - avail)
						bytePos += 4
						avail += 32
					}
					if avail < rem4 {
						src.b.syncFast(bytePos, cache, avail)
						if ov>>32 != 0 {
							src.b.fail(fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid))
							return 0, 0, 0, false
						}
						readJXRFlexBlockTail(src.b, dst[:], width, trim, remaining, g*4+1)
						return 0, 0, 0, false
					}
				}
				raw := cache >> (64 - rem4)
				cache <<= rem4
				avail -= rem4
				r0 := int64(raw>>(remaining*3)) & mask
				r1 := int64(raw>>(remaining*2)) & mask
				r2 := int64(raw>>remaining) & mask
				r3 := int64(raw) & mask
				s0, s1, s2, s3 := v0>>63, v1>>63, v2>>63, v3>>63
				c0 := v0<<width + ((r0^s0)-s0)<<trim
				c1 := v1<<width + ((r1^s1)-s1)<<trim
				c2 := v2<<width + ((r2^s2)-s2)<<trim
				c3 := v3<<width + ((r3^s3)-s3)<<trim
				ov |= (uint64(c0) + jxrInt32Bias) | (uint64(c1) + jxrInt32Bias) | (uint64(c2) + jxrInt32Bias) | (uint64(c3) + jxrInt32Bias)
				dst[g+4], dst[g+8], dst[g+12], dst[g+1] = int32(c0), int32(c1), int32(c2), int32(c3)
				continue
			}
			if v0|v1|v2|v3 == 0 {
				if avail < rem4 && bytePos <= limit4 {
					cache |= uint64(binary.BigEndian.Uint32(data[bytePos:bytePos+4])) << (32 - avail)
					bytePos += 4
					avail += 32
				}
				if avail >= rem4 && cache>>(64-rem4) == 0 {
					cache <<= rem4
					avail -= rem4
					continue
				}
			}
			if avail < need4 {
				if avail <= 32 && bytePos <= limit4 {
					cache |= uint64(binary.BigEndian.Uint32(data[bytePos:bytePos+4])) << (32 - avail)
					bytePos += 4
					avail += 32
				}
				if avail < need4 {
					if remaining == 8 && avail >= 18 {
						r0 := int64(cache >> shift)
						cache <<= remaining
						avail -= remaining
						ns0 := ^((v0 | -v0) >> 63) & ((r0 | -r0) >> 63)
						s0 := (v0 >> 63) | (ns0 & (int64(cache) >> 63))
						nb0 := uint(ns0 & 1)
						cache <<= nb0
						avail -= nb0
						c0 := v0<<width + ((r0^s0)-s0)<<trim
						r1 := int64(cache >> shift)
						cache <<= remaining
						avail -= remaining
						ns1 := ^((v1 | -v1) >> 63) & ((r1 | -r1) >> 63)
						s1 := (v1 >> 63) | (ns1 & (int64(cache) >> 63))
						nb1 := uint(ns1 & 1)
						cache <<= nb1
						avail -= nb1
						c1 := v1<<width + ((r1^s1)-s1)<<trim
						ov |= (uint64(c0) + jxrInt32Bias) | (uint64(c1) + jxrInt32Bias)
						dst[g+4], dst[g+8] = int32(c0), int32(c1)
						if avail < 18 && bytePos <= limit4 {
							cache |= uint64(binary.BigEndian.Uint32(data[bytePos:bytePos+4])) << (32 - avail)
							bytePos += 4
							avail += 32
						}
						if avail < 18 {
							src.b.syncFast(bytePos, cache, avail)
							if ov>>32 != 0 {
								src.b.fail(fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid))
								return 0, 0, 0, false
							}
							readJXRFlexBlockTail(src.b, dst[:], width, trim, remaining, g*4+3)
							return 0, 0, 0, false
						}
						r2 := int64(cache >> shift)
						cache <<= remaining
						avail -= remaining
						ns2 := ^((v2 | -v2) >> 63) & ((r2 | -r2) >> 63)
						s2 := (v2 >> 63) | (ns2 & (int64(cache) >> 63))
						nb2 := uint(ns2 & 1)
						cache <<= nb2
						avail -= nb2
						c2 := v2<<width + ((r2^s2)-s2)<<trim
						r3 := int64(cache >> shift)
						cache <<= remaining
						avail -= remaining
						ns3 := ^((v3 | -v3) >> 63) & ((r3 | -r3) >> 63)
						s3 := (v3 >> 63) | (ns3 & (int64(cache) >> 63))
						nb3 := uint(ns3 & 1)
						cache <<= nb3
						avail -= nb3
						c3 := v3<<width + ((r3^s3)-s3)<<trim
						ov |= (uint64(c2) + jxrInt32Bias) | (uint64(c3) + jxrInt32Bias)
						dst[g+12], dst[g+1] = int32(c2), int32(c3)
						continue
					}
					src.b.syncFast(bytePos, cache, avail)
					if ov>>32 != 0 {
						src.b.fail(fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid))
						return 0, 0, 0, false
					}
					readJXRFlexBlockTail(src.b, dst[:], width, trim, remaining, g*4+1)
					return 0, 0, 0, false
				}
			}
			r0 := int64(cache >> shift)
			cache <<= remaining
			avail -= remaining
			ns0 := ^((v0 | -v0) >> 63) & ((r0 | -r0) >> 63)
			s0 := (v0 >> 63) | (ns0 & (int64(cache) >> 63))
			nb0 := uint(ns0 & 1)
			cache <<= nb0
			avail -= nb0
			c0 := v0<<width + ((r0^s0)-s0)<<trim
			r1 := int64(cache >> shift)
			cache <<= remaining
			avail -= remaining
			ns1 := ^((v1 | -v1) >> 63) & ((r1 | -r1) >> 63)
			s1 := (v1 >> 63) | (ns1 & (int64(cache) >> 63))
			nb1 := uint(ns1 & 1)
			cache <<= nb1
			avail -= nb1
			c1 := v1<<width + ((r1^s1)-s1)<<trim
			r2 := int64(cache >> shift)
			cache <<= remaining
			avail -= remaining
			ns2 := ^((v2 | -v2) >> 63) & ((r2 | -r2) >> 63)
			s2 := (v2 >> 63) | (ns2 & (int64(cache) >> 63))
			nb2 := uint(ns2 & 1)
			cache <<= nb2
			avail -= nb2
			c2 := v2<<width + ((r2^s2)-s2)<<trim
			r3 := int64(cache >> shift)
			cache <<= remaining
			avail -= remaining
			ns3 := ^((v3 | -v3) >> 63) & ((r3 | -r3) >> 63)
			s3 := (v3 >> 63) | (ns3 & (int64(cache) >> 63))
			nb3 := uint(ns3 & 1)
			cache <<= nb3
			avail -= nb3
			c3 := v3<<width + ((r3^s3)-s3)<<trim
			ov |= (uint64(c0) + jxrInt32Bias) | (uint64(c1) + jxrInt32Bias) | (uint64(c2) + jxrInt32Bias) | (uint64(c3) + jxrInt32Bias)
			dst[g+4], dst[g+8], dst[g+12], dst[g+1] = int32(c0), int32(c1), int32(c2), int32(c3)
		}
		rem3 := remaining * 3
		need3 := (remaining + 1) * 3
		v0, v1, v2 := int64(dst[7]), int64(dst[11]), int64(dst[15])
		if v0 != 0 && v1 != 0 && v2 != 0 {
			if avail < rem3 {
				if bytePos <= limit4 {
					cache |= uint64(binary.BigEndian.Uint32(data[bytePos:bytePos+4])) << (32 - avail)
					bytePos += 4
					avail += 32
				}
				if avail < rem3 {
					src.b.syncFast(bytePos, cache, avail)
					if ov>>32 != 0 {
						src.b.fail(fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid))
						return 0, 0, 0, false
					}
					readJXRFlexBlockTail(src.b, dst[:], width, trim, remaining, 13)
					return 0, 0, 0, false
				}
			}
			raw := cache >> (64 - rem3)
			cache <<= rem3
			avail -= rem3
			r0 := int64(raw>>(remaining*2)) & mask
			r1 := int64(raw>>remaining) & mask
			r2 := int64(raw) & mask
			s0, s1, s2 := v0>>63, v1>>63, v2>>63
			c0 := v0<<width + ((r0^s0)-s0)<<trim
			c1 := v1<<width + ((r1^s1)-s1)<<trim
			c2 := v2<<width + ((r2^s2)-s2)<<trim
			ov |= (uint64(c0) + jxrInt32Bias) | (uint64(c1) + jxrInt32Bias) | (uint64(c2) + jxrInt32Bias)
			dst[7], dst[11], dst[15] = int32(c0), int32(c1), int32(c2)
		} else {
			skip3 := false
			if v0|v1|v2 == 0 {
				if avail < rem3 && bytePos <= limit4 {
					cache |= uint64(binary.BigEndian.Uint32(data[bytePos:bytePos+4])) << (32 - avail)
					bytePos += 4
					avail += 32
				}
				if avail >= rem3 && cache>>(64-rem3) == 0 {
					cache <<= rem3
					avail -= rem3
					skip3 = true
				}
			}
			if !skip3 {
				if avail < need3 {
					if bytePos <= limit4 {
						cache |= uint64(binary.BigEndian.Uint32(data[bytePos:bytePos+4])) << (32 - avail)
						bytePos += 4
						avail += 32
					}
					if avail < need3 {
						src.b.syncFast(bytePos, cache, avail)
						if ov>>32 != 0 {
							src.b.fail(fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid))
							return 0, 0, 0, false
						}
						readJXRFlexBlockTail(src.b, dst[:], width, trim, remaining, 13)
						return 0, 0, 0, false
					}
				}
				r0 := int64(cache >> shift)
				cache <<= remaining
				avail -= remaining
				ns0 := ^((v0 | -v0) >> 63) & ((r0 | -r0) >> 63)
				s0 := (v0 >> 63) | (ns0 & (int64(cache) >> 63))
				nb0 := uint(ns0 & 1)
				cache <<= nb0
				avail -= nb0
				c0 := v0<<width + ((r0^s0)-s0)<<trim
				r1 := int64(cache >> shift)
				cache <<= remaining
				avail -= remaining
				ns1 := ^((v1 | -v1) >> 63) & ((r1 | -r1) >> 63)
				s1 := (v1 >> 63) | (ns1 & (int64(cache) >> 63))
				nb1 := uint(ns1 & 1)
				cache <<= nb1
				avail -= nb1
				c1 := v1<<width + ((r1^s1)-s1)<<trim
				r2 := int64(cache >> shift)
				cache <<= remaining
				avail -= remaining
				ns2 := ^((v2 | -v2) >> 63) & ((r2 | -r2) >> 63)
				s2 := (v2 >> 63) | (ns2 & (int64(cache) >> 63))
				nb2 := uint(ns2 & 1)
				cache <<= nb2
				avail -= nb2
				c2 := v2<<width + ((r2^s2)-s2)<<trim
				ov |= (uint64(c0) + jxrInt32Bias) | (uint64(c1) + jxrInt32Bias) | (uint64(c2) + jxrInt32Bias)
				dst[7], dst[11], dst[15] = int32(c0), int32(c1), int32(c2)
			}
		}
		if ov>>32 != 0 {
			src.b.syncFast(bytePos, cache, avail)
			src.b.fail(fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid))
			return 0, 0, 0, false
		}
		return bytePos, cache, avail, true
	}
	need := remaining + 1
	for n := 1; n < 16; n++ {
		if avail < need {
			if bytePos <= limit4 {
				cache |= uint64(binary.BigEndian.Uint32(data[bytePos:bytePos+4])) << (32 - avail)
				bytePos += 4
				avail += 32
			}
			if avail < need {
				src.b.syncFast(bytePos, cache, avail)
				if ov>>32 != 0 {
					src.b.fail(fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid))
					return 0, 0, 0, false
				}
				readJXRFlexBlockTail(src.b, dst[:], width, trim, remaining, n)
				return 0, 0, 0, false
			}
		}
		at := jxrLPTranspose[0][n]
		value := int64(dst[at])
		ref := int64(cache >> shift)
		cache <<= remaining
		avail -= remaining
		ns := ^((value | -value) >> 63) & ((ref | -ref) >> 63)
		sign := (value >> 63) | (ns & (int64(cache) >> 63))
		nb := uint(ns & 1)
		cache <<= nb
		avail -= nb
		combined := value<<width + ((ref^sign)-sign)<<trim
		ov |= uint64(combined) + jxrInt32Bias
		dst[at] = int32(combined)
	}
	if ov>>32 != 0 {
		src.b.syncFast(bytePos, cache, avail)
		src.b.fail(fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid))
		return 0, 0, 0, false
	}
	return bytePos, cache, avail, true
}

// readJXRFlexZeroBlockReg 在寄存器位流状态上读取零高通块精细位，支持整块及四系数全零快跳与无分支展开
// 入参: src 共享只读码流上下文, bytePos 下次填充字节偏移, cache 高位对齐位缓冲, avail 有效位数, dst 长度为十六且已清零的块系数指针, trim 截断位数, remaining 实际读取位数
// 返回: uint64 更新后字节偏移, uint64 更新后位缓冲, uint 更新后有效位数, bool 是否写入任意非零系数, bool 是否仍在寄存器快路径
func readJXRFlexZeroBlockReg(src *jxrFastBitSrc, bytePos, cache uint64, avail uint, dst *[16]int32, trim uint8, remaining uint) (uint64, uint64, uint, bool, bool) {
	data, limit4 := src.data, src.limit4
	if remaining <= 2 {
		rem15 := remaining * 15
		if avail < rem15 && bytePos <= limit4 {
			cache |= uint64(binary.BigEndian.Uint32(data[bytePos:bytePos+4])) << (32 - avail)
			bytePos += 4
			avail += 32
		}
		if avail >= rem15 && cache>>(64-rem15) == 0 {
			cache <<= rem15
			avail -= rem15
			return bytePos, cache, avail, false, true
		}
	}
	wrote := false
	shift := 64 - remaining
	if remaining <= 8 {
		rem4 := remaining * 4
		need4 := (remaining + 1) * 4
		for g := range 3 {
			if avail < rem4 && bytePos <= limit4 {
				cache |= uint64(binary.BigEndian.Uint32(data[bytePos:bytePos+4])) << (32 - avail)
				bytePos += 4
				avail += 32
			}
			if avail >= rem4 && cache>>(64-rem4) == 0 {
				cache <<= rem4
				avail -= rem4
				continue
			}
			if avail < need4 {
				if avail <= 32 && bytePos <= limit4 {
					cache |= uint64(binary.BigEndian.Uint32(data[bytePos:bytePos+4])) << (32 - avail)
					bytePos += 4
					avail += 32
				}
				if avail < need4 {
					if remaining == 8 && avail >= 18 {
						r0 := int64(cache >> shift)
						cache <<= remaining
						avail -= remaining
						ns0 := (r0 | -r0) >> 63
						s0 := ns0 & (int64(cache) >> 63)
						nb0 := uint(ns0 & 1)
						cache <<= nb0
						avail -= nb0
						dst[g+4] = int32(((r0 ^ s0) - s0) << trim)
						r1 := int64(cache >> shift)
						cache <<= remaining
						avail -= remaining
						ns1 := (r1 | -r1) >> 63
						s1 := ns1 & (int64(cache) >> 63)
						nb1 := uint(ns1 & 1)
						cache <<= nb1
						avail -= nb1
						dst[g+8] = int32(((r1 ^ s1) - s1) << trim)
						wrote = wrote || (r0|r1) != 0
						if avail < 18 && bytePos <= limit4 {
							cache |= uint64(binary.BigEndian.Uint32(data[bytePos:bytePos+4])) << (32 - avail)
							bytePos += 4
							avail += 32
						}
						if avail < 18 {
							src.b.syncFast(bytePos, cache, avail)
							return 0, 0, 0, readJXRFlexZeroBlockTail(src.b, dst[:], trim, remaining, g*4+3, wrote), false
						}
						r2 := int64(cache >> shift)
						cache <<= remaining
						avail -= remaining
						ns2 := (r2 | -r2) >> 63
						s2 := ns2 & (int64(cache) >> 63)
						nb2 := uint(ns2 & 1)
						cache <<= nb2
						avail -= nb2
						dst[g+12] = int32(((r2 ^ s2) - s2) << trim)
						r3 := int64(cache >> shift)
						cache <<= remaining
						avail -= remaining
						ns3 := (r3 | -r3) >> 63
						s3 := ns3 & (int64(cache) >> 63)
						nb3 := uint(ns3 & 1)
						cache <<= nb3
						avail -= nb3
						dst[g+1] = int32(((r3 ^ s3) - s3) << trim)
						wrote = true
						continue
					}
					src.b.syncFast(bytePos, cache, avail)
					return 0, 0, 0, readJXRFlexZeroBlockTail(src.b, dst[:], trim, remaining, g*4+1, wrote), false
				}
			}
			r0 := int64(cache >> shift)
			cache <<= remaining
			avail -= remaining
			ns0 := (r0 | -r0) >> 63
			s0 := ns0 & (int64(cache) >> 63)
			nb0 := uint(ns0 & 1)
			cache <<= nb0
			avail -= nb0
			dst[g+4] = int32(((r0 ^ s0) - s0) << trim)
			r1 := int64(cache >> shift)
			cache <<= remaining
			avail -= remaining
			ns1 := (r1 | -r1) >> 63
			s1 := ns1 & (int64(cache) >> 63)
			nb1 := uint(ns1 & 1)
			cache <<= nb1
			avail -= nb1
			dst[g+8] = int32(((r1 ^ s1) - s1) << trim)
			r2 := int64(cache >> shift)
			cache <<= remaining
			avail -= remaining
			ns2 := (r2 | -r2) >> 63
			s2 := ns2 & (int64(cache) >> 63)
			nb2 := uint(ns2 & 1)
			cache <<= nb2
			avail -= nb2
			dst[g+12] = int32(((r2 ^ s2) - s2) << trim)
			r3 := int64(cache >> shift)
			cache <<= remaining
			avail -= remaining
			ns3 := (r3 | -r3) >> 63
			s3 := ns3 & (int64(cache) >> 63)
			nb3 := uint(ns3 & 1)
			cache <<= nb3
			avail -= nb3
			dst[g+1] = int32(((r3 ^ s3) - s3) << trim)
			wrote = true
		}
		rem3 := remaining * 3
		need3 := (remaining + 1) * 3
		if avail < rem3 && bytePos <= limit4 {
			cache |= uint64(binary.BigEndian.Uint32(data[bytePos:bytePos+4])) << (32 - avail)
			bytePos += 4
			avail += 32
		}
		if avail >= rem3 && cache>>(64-rem3) == 0 {
			cache <<= rem3
			avail -= rem3
			return bytePos, cache, avail, wrote, true
		}
		if avail < need3 {
			if bytePos <= limit4 {
				cache |= uint64(binary.BigEndian.Uint32(data[bytePos:bytePos+4])) << (32 - avail)
				bytePos += 4
				avail += 32
			}
			if avail < need3 {
				src.b.syncFast(bytePos, cache, avail)
				return 0, 0, 0, readJXRFlexZeroBlockTail(src.b, dst[:], trim, remaining, 13, wrote), false
			}
		}
		r0 := int64(cache >> shift)
		cache <<= remaining
		avail -= remaining
		ns0 := (r0 | -r0) >> 63
		s0 := ns0 & (int64(cache) >> 63)
		nb0 := uint(ns0 & 1)
		cache <<= nb0
		avail -= nb0
		dst[7] = int32(((r0 ^ s0) - s0) << trim)
		r1 := int64(cache >> shift)
		cache <<= remaining
		avail -= remaining
		ns1 := (r1 | -r1) >> 63
		s1 := ns1 & (int64(cache) >> 63)
		nb1 := uint(ns1 & 1)
		cache <<= nb1
		avail -= nb1
		dst[11] = int32(((r1 ^ s1) - s1) << trim)
		r2 := int64(cache >> shift)
		cache <<= remaining
		avail -= remaining
		ns2 := (r2 | -r2) >> 63
		s2 := ns2 & (int64(cache) >> 63)
		nb2 := uint(ns2 & 1)
		cache <<= nb2
		avail -= nb2
		dst[15] = int32(((r2 ^ s2) - s2) << trim)
		return bytePos, cache, avail, true, true
	}
	need := remaining + 1
	for n := 1; n < 16; n++ {
		if avail < need {
			if bytePos <= limit4 {
				cache |= uint64(binary.BigEndian.Uint32(data[bytePos:bytePos+4])) << (32 - avail)
				bytePos += 4
				avail += 32
			}
			if avail < need {
				src.b.syncFast(bytePos, cache, avail)
				return 0, 0, 0, readJXRFlexZeroBlockTail(src.b, dst[:], trim, remaining, n, wrote), false
			}
		}
		ref := int64(cache >> shift)
		cache <<= remaining
		avail -= remaining
		if ref != 0 {
			sign := int64(cache) >> 63
			ref = (ref ^ sign) - sign
			cache <<= 1
			avail--
			dst[jxrLPTranspose[0][n]] = int32(ref << trim)
			wrote = true
		}
	}
	return bytePos, cache, avail, wrote, true
}

// readJXRAbsoluteEscape 读取前缀逃逸后的变长幅值
// 入参: b 码流读取器
// 返回: int64 系数绝对值，错误保存在读取器中
func readJXRAbsoluteEscape(b *jxrBits) int64 {
	width := b.read(4) + 4
	if width == 19 {
		width += b.read(2)
		if width == 22 {
			width += b.read(3)
		}
	}
	return 2 + (int64(1) << width) + int64(b.read(uint(width)))
}

// readJXRDCFlags 读取亮度和双路色度的联合非零标志
// 入参: b 码流读取器
// 返回: uint8 三分量标志，错误保存在读取器中
func readJXRDCFlags(b *jxrBits) uint8 {
	if b.ensure(5) {
		cache := b.cache
		lz := uint(bits.LeadingZeros64(cache))
		var value uint8
		var used uint
		switch lz {
		case 0:
			value = uint8((cache>>62)&1) * 4
			used = 2
		case 1:
			value = 5 + uint8((cache>>61)&1)*2
			used = 3
		case 2:
			value = 1
			used = 3
		case 3:
			value = 3
			used = 4
		default:
			if (cache>>59)&1 != 0 {
				value = 2
			} else {
				value = 6
			}
			used = 5
		}
		b.cache <<= used
		b.avail -= uint64(used)
		b.bit += uint64(used)
		return value
	}
	switch b.read(2) {
	case 2:
		return 0
	case 3:
		return 4
	case 1:
		return 5 + uint8(b.read(1))*2
	default:
		if b.flag() {
			return 1
		}
		if b.flag() {
			return 3
		}
		if b.flag() {
			return 2
		}
		return 6
	}
}

// readJXRDCValue 组合绝对值编码、细化位及符号位，使用宽整数避免32位平台溢出
// 入参: b 码流读取器, level 绝对值编码状态, bits 细化位数, present 是否存在变长编码部分
// 返回: int64 有符号DC残差，错误保存在读取器中
func readJXRDCValue(b *jxrBits, level *jxrPairVLC, bits uint8, present bool) int64 {
	value := int64(0)
	if present {
		value = level.absolute(b) - 1
	}
	if bits != 0 {
		value = value<<bits | int64(b.read(uint(bits)))
	}
	if value != 0 && b.flag() {
		value = -value
	}
	return value
}

// writeJXRDCValue 写入DC绝对值、细化位及符号位，零系数不写符号
// 入参: b 位写入器, level 绝对值编码状态, modelBits 细化位数, value DC残差
func writeJXRDCValue(b *jxrBitWriter, level *jxrPairVLC, modelBits uint8, value int64) {
	if b.err != nil {
		return
	}
	if modelBits > 15 {
		b.err = fmt.Errorf("%w: JPEG XR DC refinement width", ErrInvalid)
		return
	}
	if value < jxrLongWordMin || value > jxrLongWordMax {
		b.err = fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
		return
	}
	magnitude := jxrAbs(value)
	coarse := magnitude >> modelBits
	if coarse != 0 {
		level.writeAbsolute(b, coarse+1)
	}
	if modelBits != 0 {
		b.write(uint32(magnitude&(int64(1)<<modelBits-1)), uint(modelBits))
	}
	if magnitude != 0 {
		b.flag(value < 0)
	}
}

// jxrMakeAbsWriteTable 预计算二至十七非逃逸绝对值的合并编码与判别增量查找表
// 返回: [2][18]jxrAbsWriteCode 双表合并编码查表
func jxrMakeAbsWriteTable() [2][18]jxrAbsWriteCode {
	var table [2][18]jxrAbsWriteCode
	for t := range 2 {
		for at := range 6 {
			prefix := jxrAbsoluteWriteCode[t][at]
			extraBits := jxrLevelBits[at]
			delta := int8(0)
			if at == 0 {
				delta = 1
			} else if at > 1 {
				delta = -1
			}
			span := 1 << extraBits
			for off := range span {
				val := int(jxrLevelBase[at]) + off
				table[t][val] = jxrAbsWriteCode{
					value: uint16(prefix.value)<<extraBits | uint16(off),
					bits:  prefix.bits + extraBits,
					delta: delta,
				}
			}
		}
	}
	return table
}

// beginJXRFastBits 在剩余已分配容量满足最坏需求时启动六十四位局部寄存器写位缓冲
// 入参: b 位写入器, maxBytes 本次批量写入的最坏字节上限
// 返回: jxrFastBits 局部写位寄存器, bool 是否满足快路径条件
func beginJXRFastBits(b *jxrBitWriter, maxBytes uint64) (jxrFastBits, bool) {
	if b.err != nil {
		return jxrFastBits{}, false
	}
	pos := b.bit
	if pos > ^uint64(0)-maxBytes*8-64 {
		return jxrFastBits{}, false
	}
	bytePos := pos >> 3
	if bytePos+maxBytes+4 > uint64(cap(b.data)) {
		return jxrFastBits{}, false
	}
	if !b.noCancel {
		if b.checks < 4 || b.checks&255 == 0 {
			if err := b.ctx.Err(); err != nil {
				b.err = err
				return jxrFastBits{}, false
			}
		}
		b.checks++
	}
	shift := uint(pos & 7)
	buf := b.data[:cap(b.data)]
	var acc uint64
	if shift != 0 {
		acc = uint64(buf[bytePos]) >> (8 - shift)
	}
	return jxrFastBits{buf: buf, bytePos: bytePos, acc: acc, used: shift}, true
}

// writeJXRQPIndex 写入非零标志及量化索引细化字段，不生成保留索引值
// 入参: b 位写入器, count 量化集合数量，范围为2到16, index 集合索引
func writeJXRQPIndex(b *jxrBitWriter, count, index int) {
	if b.err != nil {
		return
	}
	if count < 2 || count > 16 || index < 0 || index >= count {
		b.err = fmt.Errorf("%w: JPEG XR output quantization index", ErrInvalid)
		return
	}
	b.flag(index != 0)
	if index != 0 {
		b.write(uint32(index-1), uint(jxrQPBits[count]))
	}
}

// newJXRLP 初始化分块低通系数的独立状态
// 返回: jxrLP 初始状态
func newJXRLP() jxrLP {
	return jxrLP{block: newJXRBlock(), model: newJXRModel(1), scan: newJXRScan(false), countZero: 1, countMax: 1}
}

// readJXRLPPattern 读取联合低通非零标志
// 入参: b 码流读取器, subsampled 是否采用抽样色度的二组编码
// 返回: uint32 联合标志，错误保存在读取器中
func readJXRLPPattern(b *jxrBits, subsampled bool) uint32 {
	if !b.flag() {
		return 0
	}
	if subsampled {
		if !b.flag() {
			return 1
		}
		return 2 + b.read(1)
	}
	prefix := b.read(2)
	if prefix == 0 {
		return 1
	}
	return prefix*2 + b.read(1)
}

// refineJXRLP 组合低通变长编码值及固定长度细化位，零值单独读取符号
// 入参: b 码流读取器, value 变长编码值, bits 细化位数
// 返回: int64 完整有符号系数，错误保存在读取器中
func refineJXRLP(b *jxrBits, value int64, bits uint8) int64 {
	ref := int64(b.read(uint(bits)))
	if value > 0 {
		return value<<bits + ref
	}
	if value < 0 {
		return value<<bits - ref
	}
	if ref != 0 && b.flag() {
		return -ref
	}
	return ref
}

// writeJXRLPRefinement 写入低通系数的固定长度细化位，变长部分为零时另写符号
// 入参: b 位写入器, value 完整有符号系数, width 细化位数，范围为1到15
func writeJXRLPRefinement(b *jxrBitWriter, value int64, width uint8) {
	if b.err != nil {
		return
	}
	if width < 1 || width > 15 {
		b.err = fmt.Errorf("%w: JPEG XR lowpass output refinement width", ErrInvalid)
		return
	}
	if value < jxrLongWordMin || value > jxrLongWordMax {
		b.err = fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
		return
	}
	magnitude := jxrAbs(value)
	b.write(uint32(magnitude&(int64(1)<<width-1)), uint(width))
	if magnitude != 0 && magnitude>>width == 0 {
		b.flag(value < 0)
	}
}

// newJXRHP 初始化分块高通系数的独立状态
// 返回: jxrHP 初始状态
func newJXRHP() jxrHP {
	return jxrHP{block: newJXRBlock(), model: newJXRModel(2), scan: [2]jxrScan{newJXRScan(false), newJXRScan(true)}, cbp: newJXRCBP()}
}

// readJXRFlexBlock 读取单个四乘四高通块的十五个高频系数的精细位并原地组合三十二位系数
// 入参: b 码流读取器, blockValues 长度为十六的块系数切片, width 模型细化位数, trim 截断位数, remaining 实际读取位数
func readJXRFlexBlock(b *jxrBits, blockValues []int32, width, trim uint8, remaining uint) {
	if data, bytePos, cache, avail, ok := b.fastState(); ok {
		src := jxrFastBitSrc{b: b, data: data, limit4: uint64(len(data)) - 4}
		bytePos, cache, avail, ok = readJXRFlexBlockReg(&src, bytePos, cache, avail, (*[16]int32)(blockValues), width, trim, remaining)
		if ok {
			b.syncFast(bytePos, cache, avail)
		}
		return
	}
	_ = blockValues[15]
	need := uint64(remaining + 1)
	if b.ensure(need) {
		cache, avail, cacheEnd := b.cache, b.avail, b.cacheEnd
		rem64 := uint64(remaining)
		shift := 64 - remaining
		var ov uint64
		for n := 1; n < 16; n++ {
			if avail < need {
				b.cache, b.avail, b.bit = cache, avail, cacheEnd-avail
				if ov>>32 != 0 {
					b.fail(fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid))
					return
				}
				if !b.refill() {
					readJXRFlexBlockTail(b, blockValues, width, trim, remaining, n)
					return
				}
				cache, avail, cacheEnd = b.cache, b.avail, b.cacheEnd
			}
			at := jxrLPTranspose[0][n]
			value := int64(blockValues[at])
			ref := int64(cache >> shift)
			cache <<= remaining
			avail -= rem64
			if value != 0 {
				sign := value >> 63
				ref = (ref ^ sign) - sign
			} else if ref != 0 {
				sign := int64(cache) >> 63
				ref = (ref ^ sign) - sign
				cache <<= 1
				avail--
			}
			combined := value<<width + ref<<trim
			ov |= uint64(combined) + jxrInt32Bias
			blockValues[at] = int32(combined)
		}
		b.cache, b.avail, b.bit = cache, avail, cacheEnd-avail
		if ov>>32 != 0 {
			b.fail(fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid))
		}
		return
	}
	readJXRFlexBlockTail(b, blockValues, width, trim, remaining, 1)
}

// readJXRFlexZeroBlock 读取无变长非零系数的四乘四高通块精细位并写入带符号三十二位系数
// 入参: b 码流读取器, blockValues 长度为十六且已清零的块系数切片, trim 截断位数, remaining 实际读取位数
// 返回: bool 块内是否写入任意非零精细位系数
func readJXRFlexZeroBlock(b *jxrBits, blockValues []int32, trim uint8, remaining uint) bool {
	if data, bytePos, cache, avail, ok := b.fastState(); ok {
		src := jxrFastBitSrc{b: b, data: data, limit4: uint64(len(data)) - 4}
		var wrote bool
		bytePos, cache, avail, wrote, ok = readJXRFlexZeroBlockReg(&src, bytePos, cache, avail, (*[16]int32)(blockValues), trim, remaining)
		if ok {
			b.syncFast(bytePos, cache, avail)
		}
		return wrote
	}
	_ = blockValues[15]
	wrote := false
	need := uint64(remaining + 1)
	if b.ensure(need) {
		cache, avail, cacheEnd := b.cache, b.avail, b.cacheEnd
		rem64 := uint64(remaining)
		shift := 64 - remaining
		for n := 1; n < 16; n++ {
			if avail < need {
				b.cache, b.avail, b.bit = cache, avail, cacheEnd-avail
				if !b.refill() {
					return readJXRFlexZeroBlockTail(b, blockValues, trim, remaining, n, wrote)
				}
				cache, avail, cacheEnd = b.cache, b.avail, b.cacheEnd
			}
			ref := int64(cache >> shift)
			cache <<= remaining
			avail -= rem64
			if ref != 0 {
				sign := int64(cache) >> 63
				ref = (ref ^ sign) - sign
				cache <<= 1
				avail--
				blockValues[jxrLPTranspose[0][n]] = int32(ref << trim)
				wrote = true
			}
		}
		b.cache, b.avail, b.bit = cache, avail, cacheEnd-avail
		return wrote
	}
	return readJXRFlexZeroBlockTail(b, blockValues, trim, remaining, 1, false)
}

// refineJXRHigh 读取一个宏块的精细位并原地组合高通系数，缺失精细位时仅保留变长部分
// 入参: b 精细位读取器, p 图像平面, bits 当前宏块的双组细化位数, trim 包截断量，缺失精细位时为15, values 分量步长为256的高通系数
// 返回: error 数据或缓冲错误
func refineJXRHigh(b *jxrBits, p *jxrPlane, bits [2]uint8, trim uint8, values []int32) error {
	if len(values) < p.channels*256 {
		return fmt.Errorf("%w: JPEG XR flex coefficient buffer", ErrInvalid)
	}
	var src jxrFastBitSrc
	var bytePos, cache uint64
	var avail uint
	fast := false
	needStream := bits[0] > trim || p.channels > 1 && bits[1] > trim
	if needStream {
		var data []byte
		data, bytePos, cache, avail, fast = b.fastState()
		if fast {
			src = jxrFastBitSrc{b: b, data: data, limit4: uint64(len(data)) - 4}
		}
	}
	for i := range p.channels {
		group, blocks := 0, 16
		if i != 0 {
			group = 1
			if p.color == 1 {
				blocks = 4
			} else if p.color == 2 {
				blocks = 8
			}
		}
		width := bits[group]
		if width == 0 {
			continue
		}
		chBase := i * 256
		if width <= trim {
			var ov uint64
			for block := range blocks {
				mapped := block
				if blocks == 16 {
					mapped = int(jxrHPBlockOrder[block])
				}
				dst := (*[16]int32)(values[chBase+mapped*16 : chBase+mapped*16+16])
				for n := 1; n < 16; n++ {
					shifted := int64(dst[n]) << width
					ov |= uint64(shifted) + jxrInt32Bias
					dst[n] = int32(shifted)
				}
			}
			if ov>>32 != 0 {
				if fast {
					b.syncFast(bytePos, cache, avail)
				}
				return fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
			}
			continue
		}
		remaining := uint(width - trim)
		for block := range blocks {
			mapped := block
			if blocks == 16 {
				mapped = int(jxrHPBlockOrder[block])
			}
			blockValues := values[chBase+mapped*16 : chBase+mapped*16+16]
			if fast {
				bytePos, cache, avail, fast = readJXRFlexBlockReg(&src, bytePos, cache, avail, (*[16]int32)(blockValues), width, trim, remaining)
			} else {
				readJXRFlexBlock(b, blockValues, width, trim, remaining)
			}
			if b.err != nil {
				return b.err
			}
		}
	}
	if fast {
		b.syncFast(bytePos, cache, avail)
	}
	return b.err
}

// makeJXRHighPattern 按当前细化位数生成层次扫描顺序的非零块标志，并校验系数布局与数值范围
// 入参: p 平面格式, values 完整高通残差, widths 亮度及其他分量细化位数, pattern 调用方提供的逐分量标志缓冲
// 返回: error 布局、数值、缓冲或逃逸范围错误，仅修改有效分量的输出
func makeJXRHighPattern(p *jxrPlane, values []int64, widths [2]uint8, pattern []uint16) error {
	if err := checkJXRPlaneComponents(p); err != nil {
		return err
	}
	if p.channels > len(pattern) {
		return fmt.Errorf("%w: JPEG XR highpass pattern component storage", ErrInvalid)
	}
	if widths[0] > 15 || widths[1] > 15 || len(values) < p.channels*256 {
		return fmt.Errorf("%w: JPEG XR highpass output coefficient layout", ErrInvalid)
	}
	if err := checkJXRWords(values[:p.channels*256], true); err != nil {
		return err
	}
	clear(pattern[:p.channels])
	for n := range p.channels {
		group, blocks := 0, 16
		if n != 0 {
			group = 1
			if p.color == 1 {
				blocks = 4
			} else if p.color == 2 {
				blocks = 8
			}
		}
		width := widths[group]
		threshold := int64(1) << width
		chValues := values[n*256 : (n+1)*256]
		var pat uint16
		for block := range 16 {
			mapped := block
			if blocks == 16 {
				mapped = int(jxrHPBlockOrder[block])
			}
			blockValues := chValues[mapped*16 : mapped*16+16]
			if block >= blocks {
				for _, value := range blockValues {
					if value != 0 {
						return fmt.Errorf("%w: JPEG XR highpass output reserved coefficient", ErrInvalid)
					}
				}
				continue
			}
			if blockValues[0] != 0 {
				return fmt.Errorf("%w: JPEG XR highpass output reserved coefficient", ErrInvalid)
			}
			if width == 0 {
				for k := 1; k < 16; k++ {
					value := blockValues[k]
					if value == 0 {
						continue
					}
					magnitude := value
					if magnitude < 0 {
						magnitude = -magnitude
					}
					if magnitude > 1<<30+1 {
						return fmt.Errorf("%w: JPEG XR highpass absolute level escape range", ErrUnsupported)
					}
					pat |= 1 << block
				}
				continue
			}
			for k := 1; k < 16; k++ {
				value := blockValues[k]
				if value >= threshold || value <= -threshold {
					pat |= 1 << block
					break
				}
			}
		}
		pattern[n] = pat
	}
	return nil
}

// makeJXRHighPatternChecked 在平面布局与三十二位残差范围已由准备阶段校验前提下生成非零块标志，保留块首零位与逃逸上限检查
// 入参: p 已校验平面格式, values 已校验完整三十二位高通残差, widths 亮度及其他分量细化位数, pattern 调用方提供的逐分量标志缓冲
// 返回: error 保留位或逃逸范围错误
func makeJXRHighPatternChecked(p *jxrPlane, values []int32, widths [2]uint8, pattern []uint16) error {
	for n := range p.channels {
		group, blocks := 0, 16
		if n != 0 {
			group = 1
			if p.color == 1 {
				blocks = 4
			} else if p.color == 2 {
				blocks = 8
			}
		}
		width := widths[group]
		threshold := int64(1) << width
		chValues := values[n*256 : (n+1)*256]
		var pat uint16
		for block := range blocks {
			mapped := block
			if blocks == 16 {
				mapped = int(jxrHPBlockOrder[block])
			}
			blockValues := chValues[mapped*16 : mapped*16+16]
			if blockValues[0] != 0 {
				return fmt.Errorf("%w: JPEG XR highpass output reserved coefficient", ErrInvalid)
			}
			if width == 0 {
				for k := 1; k < 16; k++ {
					value := int64(blockValues[k])
					if value == 0 {
						continue
					}
					magnitude := value
					if magnitude < 0 {
						magnitude = -magnitude
					}
					if magnitude > 1<<30+1 {
						return fmt.Errorf("%w: JPEG XR highpass absolute level escape range", ErrUnsupported)
					}
					pat |= 1 << block
				}
				continue
			}
			for k := 1; k < 16; k++ {
				value := int64(blockValues[k])
				if value >= threshold || value <= -threshold {
					pat |= 1 << block
					break
				}
			}
		}
		pattern[n] = pat
	}
	return nil
}

// makeJXRHighPatternFromMaxAbs 基于已预计算的逐块最大绝对值在常数时间内生成非零块标志，保留逃逸上限检查
// 入参: p 已校验平面格式, maxAbs 逐分量各物理块最大绝对值数组, widths 亮度及其他分量细化位数, pattern 调用方提供的逐分量标志缓冲
// 返回: error 逃逸范围错误
func makeJXRHighPatternFromMaxAbs(p *jxrPlane, maxAbs [][16]int32, widths [2]uint8, pattern []uint16) error {
	for n := range p.channels {
		group, blocks := 0, 16
		if n != 0 {
			group = 1
			if p.color == 1 {
				blocks = 4
			} else if p.color == 2 {
				blocks = 8
			}
		}
		width := widths[group]
		chMax := &maxAbs[n]
		var pat uint16
		if width == 0 {
			for block := range blocks {
				mapped := block
				if blocks == 16 {
					mapped = int(jxrHPBlockOrder[block])
				}
				mx := chMax[mapped]
				if mx == 0 {
					continue
				}
				if int64(mx) > 1<<30+1 {
					return fmt.Errorf("%w: JPEG XR highpass absolute level escape range", ErrUnsupported)
				}
				pat |= 1 << block
			}
		} else {
			threshold := int32(1) << width
			for block := range blocks {
				mapped := block
				if blocks == 16 {
					mapped = int(jxrHPBlockOrder[block])
				}
				if chMax[mapped] >= threshold {
					pat |= 1 << block
				}
			}
		}
		pattern[n] = pat
	}
	return nil
}

// newJXRCBP 初始化高通块标志的编码及预测计数
// 返回: jxrCBP 初始状态
func newJXRCBP() jxrCBP {
	return jxrCBP{ones: [2]int{-4, -4}, zeroes: [2]int{4, 4}}
}

// refineJXRCBP 按非零块数量读取四块组的位置标志
// 入参: b 码流读取器, count 非零块数量
// 返回: uint8 四块位置标志，错误保存在读取器中
func refineJXRCBP(b *jxrBits, count uint8) uint8 {
	switch count {
	case 1:
		return 1 << b.read(2)
	case 2:
		if b.ensure(3) {
			cache := b.cache
			prefix := cache >> 62
			if prefix < 2 {
				b.cache = cache << 2
				b.avail -= 2
				b.bit += 2
				return 3 + uint8(prefix)*2
			}
			b.cache = cache << 3
			b.avail -= 3
			b.bit += 3
			return [4]uint8{6, 9, 10, 12}[(cache>>61)&3]
		}
		prefix := b.read(2)
		if prefix < 2 {
			return 3 + uint8(prefix)*2
		}
		return [4]uint8{6, 9, 10, 12}[(prefix-2)*2+b.read(1)]
	case 3:
		return 15 ^ (1 << b.read(2))
	case 4:
		return 15
	default:
		return 0
	}
}

// readJXRThird 读取三符号前缀码
// 入参: b 码流读取器
// 返回: uint8 零至二的符号，错误保存在读取器中
func readJXRThird(b *jxrBits) uint8 {
	if b.ensure(2) {
		if b.cache>>63 != 0 {
			b.cache <<= 1
			b.avail--
			b.bit++
			return 0
		}
		v := 2 - uint8((b.cache>>62)&1)
		b.cache <<= 2
		b.avail -= 2
		b.bit += 2
		return v
	}
	if b.flag() {
		return 0
	}
	return 2 - uint8(b.read(1))
}

// writeJXRCBPRefinement 按非零块数量写入四块组的实际位置
// 入参: b 位写入器, pattern 四块位置掩码
func writeJXRCBPRefinement(b *jxrBitWriter, pattern uint8) {
	if b.err != nil {
		return
	}
	if pattern > 15 {
		b.err = fmt.Errorf("%w: JPEG XR output CBP refinement pattern", ErrInvalid)
		return
	}
	switch bits.OnesCount8(pattern) {
	case 1:
		b.write(uint32(bits.TrailingZeros8(pattern)), 2)
	case 2:
		writeJXRVLC(b, &jxrCBPRefineWriteCode, pattern)
	case 3:
		b.write(uint32(bits.TrailingZeros8(15^pattern)), 2)
	}
}

// newJXRBlock 初始化一个频带的亮色及自适应编码表
// 返回: jxrBlock 初始状态
func newJXRBlock() jxrBlock {
	var c jxrBlock
	for i := range 2 {
		c.first[i] = newJXRMultiVLC()
		for j := range 2 {
			c.index[i][j] = newJXRMultiVLC()
		}
	}
	return c
}

// readJXRRun 读取非零游程并校验范围
// 入参: b 码流读取器, maximum 当前扫描位置允许的最大游程
// 返回: uint8 游程，错误保存在读取器中
func readJXRRun(b *jxrBits, maximum int) uint8 {
	if maximum < 1 || maximum > 14 {
		b.fail(fmt.Errorf("%w: JPEG XR run range", ErrInvalid))
		return 0
	}
	if maximum == 1 {
		return 1
	}
	run := uint8(1)
	if b.ensure(7) {
		cache := b.cache
		lz := uint(bits.LeadingZeros64(cache))
		if maximum < 5 {
			limit := uint(maximum - 1)
			if lz < limit {
				used := lz + 1
				b.cache = cache << used
				b.avail -= uint64(used)
				b.bit += uint64(used)
				return uint8(used)
			}
			b.cache = cache << limit
			b.avail -= uint64(limit)
			b.bit += uint64(limit)
			return uint8(maximum)
		}
		var index int
		var used uint
		if lz < 3 {
			index = int(lz)
			used = lz + 1
		} else {
			index = 3 + int((cache>>60)&1)
			used = 4
		}
		index += 5 * int(jxrRunBin[maximum])
		run = jxrRunBase[index]
		if extra := uint(jxrRunBits[index]); extra != 0 {
			run += uint8((cache << used) >> (64 - extra))
			used += extra
		}
		b.cache = cache << used
		b.avail -= uint64(used)
		b.bit += uint64(used)
	} else if maximum < 5 {
		for int(run) < maximum && !b.flag() {
			run++
		}
	} else {
		index := 0
		for index < 3 && !b.flag() {
			index++
		}
		if index == 3 && b.flag() {
			index = 4
		}
		index += 5 * int(jxrRunBin[maximum])
		run = jxrRunBase[index]
		if extra := jxrRunBits[index]; extra != 0 {
			run += uint8(b.read(uint(extra)))
		}
	}
	if int(run) > maximum {
		b.fail(fmt.Errorf("%w: JPEG XR run exceeds block", ErrInvalid))
	}
	return run
}

// jxrMakeRunWriteTable 预计算全部有效游程的前缀与细化位合并编码
// 返回: [15][15]jxrWriteCode 按最大游程与游程索引的编码表
func jxrMakeRunWriteTable() [15][15]jxrWriteCode {
	var table [15][15]jxrWriteCode
	for maximum := 1; maximum <= 14; maximum++ {
		for run := uint8(1); int(run) <= maximum; run++ {
			if maximum < 5 {
				width := run
				value := uint8(1)
				if int(run) == maximum {
					width--
					value = 0
				}
				table[maximum][run] = jxrWriteCode{value: value, bits: width}
				continue
			}
			base := 5 * int(jxrRunBin[maximum])
			for index := range 5 {
				at := base + index
				if run >= jxrRunBase[at] && int(run-jxrRunBase[at]) < 1<<jxrRunBits[at] {
					prefix := jxrRunWriteCode[index]
					extraBits := jxrRunBits[at]
					extraValue := run - jxrRunBase[at]
					table[maximum][run] = jxrWriteCode{value: prefix.value<<extraBits | extraValue, bits: prefix.bits + extraBits}
					break
				}
			}
		}
	}
	return table
}

// writeJXRRun 写入非零游程的前缀及细化位，单一可选游程不占码位
// 入参: b 位写入器, maximum 当前位置允许的最大游程, run 非零游程
func writeJXRRun(b *jxrBitWriter, maximum int, run uint8) {
	if b.err != nil {
		return
	}
	if maximum < 1 || maximum > 14 || run == 0 || int(run) > maximum {
		b.err = fmt.Errorf("%w: JPEG XR output run range", ErrInvalid)
		return
	}
	if code := jxrRunCombinedCode[maximum][run]; code.bits != 0 {
		b.write(uint32(code.value), uint(code.bits))
	}
}

// writeJXRHighFlexChecked 在平面与系数缓冲静态布局已校验前提下写入宏块精细位，保留全部字长与精度检查
// 入参: b 位写入器, p 已校验平面格式, bits 当前宏块的双组细化位数, trim 包截断量, values 完整三十二位高通残差, exact 是否要求精确恢复
func writeJXRHighFlexChecked(b *jxrBitWriter, p *jxrPlane, bits [2]uint8, trim uint8, values []int32, exact bool) {
	if b.err != nil {
		return
	}
	for n := range p.channels {
		group, blocks := 0, 16
		if n != 0 {
			group = 1
			if p.color == 1 {
				blocks = 4
			} else if p.color == 2 {
				blocks = 8
			}
		}
		width := bits[group]
		chBase := n * 256
		if width <= trim {
			truncMask := int64(0)
			if exact && width != 0 {
				truncMask = int64(1)<<width - 1
			}
			for block := range blocks {
				mapped := block
				if blocks == 16 {
					mapped = int(jxrHPBlockOrder[block])
				}
				blockValues := values[chBase+mapped*16 : chBase+mapped*16+16]
				if truncMask == 0 {
					for k := 1; k < 16; k++ {
						if blockValues[k] == -1<<31 {
							b.err = fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
							return
						}
					}
					continue
				}
				for k := 1; k < 16; k++ {
					value := int64(blockValues[jxrLPTranspose[0][k]])
					if value < jxrLongWordMin || value > jxrLongWordMax {
						b.err = fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
						return
					}
					if value&truncMask != 0 {
						b.err = fmt.Errorf("%w: JPEG XR refinement truncation precision", ErrUnsupported)
						return
					}
				}
			}
			continue
		}
		remaining := uint(width - trim)
		refMask := int64(1)<<width - 1
		truncMask := int64(0)
		if exact && trim != 0 {
			truncMask = int64(1)<<trim - 1
		}
		for block := range blocks {
			mapped := block
			if blocks == 16 {
				mapped = int(jxrHPBlockOrder[block])
			}
			blockValues := values[chBase+mapped*16 : chBase+mapped*16+16]
			for k := 1; k < 16; k++ {
				value := int64(blockValues[jxrLPTranspose[0][k]])
				if value < jxrLongWordMin || value > jxrLongWordMax {
					b.err = fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
					return
				}
				if truncMask != 0 && value&truncMask != 0 {
					b.err = fmt.Errorf("%w: JPEG XR refinement truncation precision", ErrUnsupported)
					return
				}
				magnitude := value
				if magnitude < 0 {
					magnitude = -magnitude
				}
				ref := (magnitude & refMask) >> trim
				b.write(uint32(ref), remaining)
				if magnitude>>width == 0 && ref != 0 {
					b.flag(value < 0)
				}
			}
			if b.err != nil {
				return
			}
		}
	}
}

// readChecked 在平面静态布局已校验前提下读取DC残差并更新模型
// 入参: b 读取器, p 已校验平面格式, adapt 是否调整编码表, values 残差缓冲
func (c *jxrDC) readChecked(b *jxrBits, p *jxrPlane, adapt bool, values []int64) {
	if b.err != nil {
		return
	}
	mean := c.readResidualChecked(b, p, values)
	if b.err == nil {
		c.model.update(mean, p, 0)
		if adapt {
			c.luma.adapt()
			c.chroma.adapt()
		}
	}
}

// readResidualChecked 在平面分量已校验前提下读取逐分量DC残差语法
// 入参: b 读取器, p 已校验平面格式, values 调用方提供的残差缓冲
// 返回: [2]int 亮度及其他分量的非零计数，错误保存在读取器中
func (c *jxrDC) readResidualChecked(b *jxrBits, p *jxrPlane, values []int64) [2]int {
	var mean [2]int
	if len(values) < p.channels || c.model.bits[0] > 15 || c.model.bits[1] > 15 || c.luma.table > 1 || c.chroma.table > 1 {
		b.fail(fmt.Errorf("%w: JPEG XR DC input storage or state", ErrInvalid))
		return mean
	}
	clear(values[:p.channels])
	if p.color == 0 || p.color == 4 || p.color == 6 {
		for n := range p.channels {
			group := 0
			if n != 0 {
				group = 1
			}
			present := b.flag()
			if present {
				mean[group]++
			}
			values[n] = readJXRDCValue(b, &c.luma, c.model.bits[group], present)
			if b.err != nil {
				return mean
			}
		}
	} else {
		flags := readJXRDCFlags(b)
		for n := range 3 {
			group, level := 0, &c.luma
			if n != 0 {
				group, level = 1, &c.chroma
			}
			present := flags&(4>>n) != 0
			if present {
				mean[group]++
			}
			values[n] = readJXRDCValue(b, level, c.model.bits[group], present)
		}
	}
	return mean
}

// absolute 读取系数绝对值并累计编码表选择的判别值
// 入参: b 码流读取器
// 返回: int64 系数绝对值，错误保存在读取器中
func (v *jxrPairVLC) absolute(b *jxrBits) int64 {
	if b.ensure(8) {
		cache := b.cache
		ac := jxrAbsCodeTable[v.table&1][cache>>58]
		v.discriminant += int(ac.delta)
		used := uint(ac.used)
		if ac.base != 0 {
			val := int64(ac.base)
			if extra := uint(ac.extra); extra != 0 {
				val += int64((cache << used) >> (64 - extra))
				used += extra
			}
			b.cache = cache << used
			b.avail -= uint64(used)
			b.bit += uint64(used)
			return val
		}
		b.cache = cache << used
		b.avail -= uint64(used)
		b.bit += uint64(used)
	} else {
		var index uint8
		if v.table == 0 {
			if b.flag() {
				index = 1 + uint8(b.read(1))
			} else if b.flag() {
				index = 0
			} else if b.flag() {
				index = 3
			} else if b.flag() {
				index = 4
			} else {
				index = 5 + uint8(b.read(1))
			}
		} else {
			for index < 5 && !b.flag() {
				index++
			}
			if index == 5 {
				index += uint8(b.read(1))
			}
		}
		if b.err != nil {
			return 0
		}
		if index == 0 {
			v.discriminant++
		} else if index > 1 {
			v.discriminant--
		}
		if index < 6 {
			if extra := uint(jxrLevelBits[index]); extra != 0 {
				return jxrLevelBase[index] + int64(b.read(extra))
			}
			return jxrLevelBase[index]
		}
	}
	width := b.read(4) + 4
	if width == 19 {
		width += b.read(2)
		if width == 22 {
			width += b.read(3)
		}
	}
	return 2 + (int64(1) << width) + int64(b.read(uint(width)))
}

// adapt 根据判别值切换双编码表，未切换时限制累积判别值
func (v *jxrPairVLC) adapt() {
	if v.discriminant < -8 && v.table != 0 {
		v.table, v.discriminant = 0, 0
	} else if v.discriminant > 8 && v.table != 1 {
		v.table, v.discriminant = 1, 0
	} else {
		v.discriminant = min(64, max(-64, v.discriminant))
	}
}

// writeChecked 在平面静态布局已校验前提下写入宏块DC残差并更新模型
// 入参: b 位写入器, p 已校验平面格式, values DC残差, adapt 是否在宏块后调整编码表
func (c *jxrDC) writeChecked(b *jxrBitWriter, p *jxrPlane, values []int64, adapt bool) {
	if b.err != nil {
		return
	}
	mean := c.writeResidualChecked(b, p, values)
	if b.err == nil {
		c.model.update(mean, p, 0)
		if adapt {
			c.luma.adapt()
			c.chroma.adapt()
		}
	}
}

// writeResidualChecked 在平面分量和Context已校验前提下写入逐分量DC残差语法
// 入参: b 写入器, p 已校验平面格式, values 逐分量残差
// 返回: [2]int 亮度及其他分量的非零计数，错误保存在写入器中
func (c *jxrDC) writeResidualChecked(b *jxrBitWriter, p *jxrPlane, values []int64) [2]int {
	var mean [2]int
	if len(values) < p.channels {
		b.err = fmt.Errorf("%w: JPEG XR DC output component storage", ErrInvalid)
		return mean
	}
	if c.model.bits[0] > 15 || c.model.bits[1] > 15 || c.luma.table > 1 || c.chroma.table > 1 {
		b.err = fmt.Errorf("%w: JPEG XR DC output model state", ErrInvalid)
		return mean
	}
	if err := checkJXRWords(values[:p.channels], true); err != nil {
		b.err = err
		return mean
	}
	if p.color == 0 || p.color == 4 || p.color == 6 {
		for index := range p.channels {
			if !b.noCancel && index&63 == 0 {
				if err := b.ctx.Err(); err != nil {
					b.err = err
					return mean
				}
			}
			group := 0
			if index != 0 {
				group = 1
			}
			present := jxrAbs(values[index])>>c.model.bits[group] != 0
			b.flag(present)
			if present {
				mean[group]++
			}
			writeJXRDCValue(b, &c.luma, c.model.bits[group], values[index])
		}
	} else {
		flags := uint8(0)
		for index := range 3 {
			group := 0
			if index != 0 {
				group = 1
			}
			if jxrAbs(values[index])>>c.model.bits[group] != 0 {
				flags |= 4 >> index
				mean[group]++
			}
		}
		writeJXRVLC(b, &jxrDCFlagsWriteCode, flags)
		for index := range 3 {
			group, level := 0, &c.luma
			if index != 0 {
				group, level = 1, &c.chroma
			}
			writeJXRDCValue(b, level, c.model.bits[group], values[index])
		}
	}
	return mean
}

// put 将不超过三十二位的无符号码值压入局部六十四位寄存器，满三十二位即大端写出四字节
// 入参: val 字段值, n 字段位数
func (f *jxrFastBits) put(val uint32, n uint) {
	f.acc = f.acc<<n | uint64(val)
	f.used += n
	if f.used >= 32 {
		f.used -= 32
		binary.BigEndian.PutUint32(f.buf[f.bytePos:], uint32(f.acc>>f.used))
		f.bytePos += 4
		f.acc &= uint64(1)<<f.used - 1
	}
}

// commit 将局部寄存器中的残余位按高位优先写回位写入器并同步切片长度与位偏移
// 入参: b 目标位写入器
func (f *jxrFastBits) commit(b *jxrBitWriter) {
	for f.used >= 8 {
		f.used -= 8
		f.buf[f.bytePos] = byte(f.acc >> f.used)
		f.bytePos++
	}
	if f.used != 0 {
		f.buf[f.bytePos] = byte(f.acc << (8 - f.used))
		b.data = f.buf[:f.bytePos+1]
		b.bit = f.bytePos*8 + uint64(f.used)
	} else {
		b.data = f.buf[:f.bytePos]
		b.bit = f.bytePos * 8
	}
}

// writeAbsolute 写入标准绝对值前缀、逃逸长度及细化位，再累计编码表判别值
// 入参: b 位写入器, value 不小于2的绝对值
func (v *jxrPairVLC) writeAbsolute(b *jxrBitWriter, value int64) {
	if b.err != nil {
		return
	}
	if v.table > 1 || value < 2 {
		b.err = fmt.Errorf("%w: JPEG XR output absolute level", ErrInvalid)
		return
	}
	if value > 1<<30+1 {
		b.err = fmt.Errorf("%w: JPEG XR absolute level escape range", ErrUnsupported)
		return
	}
	if value < 18 {
		entry := jxrAbsWriteTable[v.table][value]
		b.write(uint32(entry.value), uint(entry.bits))
		if b.err == nil {
			v.discriminant += int(entry.delta)
		}
		return
	}
	writeJXRVLC(b, &jxrAbsoluteWriteCode[v.table], 6)
	width := uint(bits.Len64(uint64(value-2)) - 1)
	if width < 19 {
		b.write(uint32(width-4), 4)
	} else if width < 22 {
		b.write(uint32(15<<2|(width-19)), 6)
	} else {
		b.write(uint32(15<<5|3<<3|(width-22)), 9)
	}
	b.write(uint32(value-2-(int64(1)<<width)), width)
	if b.err == nil {
		v.discriminant--
	}
}

// writeAbsoluteFast 在六十四位局部写位寄存器上快速写入已校验的绝对值并更新判别值
// 入参: f 局部写位寄存器, value 处于二至二的三十次方加一范围内的绝对值
func (v *jxrPairVLC) writeAbsoluteFast(f *jxrFastBits, value int64) {
	if value < 18 {
		entry := jxrAbsWriteTable[v.table][value]
		f.put(uint32(entry.value), uint(entry.bits))
		v.discriminant += int(entry.delta)
		return
	}
	code := jxrAbsoluteWriteCode[v.table][6]
	f.put(uint32(code.value), uint(code.bits))
	width := uint(bits.Len64(uint64(value-2)) - 1)
	if width < 19 {
		f.put(uint32(width-4), 4)
	} else if width < 22 {
		f.put(uint32(15<<2|(width-19)), 6)
	} else {
		f.put(uint32(15<<5|3<<3|(width-22)), 9)
	}
	f.put(uint32(value-2-(int64(1)<<width)), width)
	v.discriminant--
}

// readChecked 在平面静态布局已校验前提下读取低通残差并更新模型
// 入参: b 读取器, p 已校验平面格式, reset, adapt 扫描及编码表控制, values 系数缓冲, flags 逐分量标志工作缓冲
func (c *jxrLP) readChecked(b *jxrBits, p *jxrPlane, reset, adapt bool, values [][16]int64, flags []bool) {
	if b.err != nil {
		return
	}
	mean := c.readResidualChecked(b, p, reset, values, flags)
	if b.err == nil {
		c.model.update(mean, p, 1)
		if adapt {
			c.block.adapt()
		}
	}
}

// readResidualChecked 在平面分量已校验前提下读取低通残差与细化语法
// 入参: b 读取器, p 已校验平面格式, reset 是否重置扫描累计, values 系数缓冲, flags 标志工作缓冲
// 返回: [2]int 亮度及其他分量的非零计数，错误保存在读取器中
func (c *jxrLP) readResidualChecked(b *jxrBits, p *jxrPlane, reset bool, values [][16]int64, flags []bool) [2]int {
	var mean [2]int
	if len(values) < p.channels || len(flags) < p.channels || c.model.bits[0] > 15 || c.model.bits[1] > 15 || c.countZero < -8 || c.countZero > 7 || c.countMax < -8 || c.countMax > 7 {
		b.fail(fmt.Errorf("%w: JPEG XR lowpass input storage or state", ErrInvalid))
		return mean
	}
	clear(values[:p.channels])
	clear(flags[:p.channels])
	if reset {
		c.scan.reset()
	}
	subsampled := p.color == 1 || p.color == 2
	planes := p.channels
	if subsampled {
		planes = 2
	}
	pattern := uint32(0)
	if p.color >= 1 && p.color <= 3 {
		maximum := planes*4 - 5
		if c.countZero <= 0 || c.countMax < 0 {
			pattern = readJXRLPPattern(b, subsampled)
			if c.countMax < c.countZero {
				pattern = uint32(maximum) - pattern
			}
		} else {
			pattern = b.read(uint(planes))
		}
		c.countZero++
		if pattern == 0 {
			c.countZero -= 4
		}
		c.countMax++
		if pattern == uint32(maximum) {
			c.countMax -= 4
		}
		c.countZero = max(-8, min(7, c.countZero))
		c.countMax = max(-8, min(7, c.countMax))
		for n := range planes {
			flags[n] = pattern>>n&1 != 0
		}
	} else {
		for n := range p.channels {
			flags[n] = b.flag()
		}
	}
	for n := range planes {
		group := 0
		if n != 0 {
			group = 1
		}
		if flags[n] {
			start := 1
			if n != 0 && subsampled {
				start = 2
				if p.color == 1 {
					start = 10
				}
			}
			runs, count := c.block.read(b, n != 0, start)
			if b.err != nil {
				return mean
			}
			mean[group] += count
			position := 1
			if n != 0 && subsampled {
				position = 0
			}
			for _, run := range runs[:count] {
				position += int(run.run)
				if n != 0 && subsampled {
					offset, transpose := 0, 1
					if p.color == 1 {
						offset, transpose = 1, 2
					}
					at := jxrLPTranspose[transpose][jxrLPChromaRemap[(position>>1)+offset]]
					values[(position&1)+1][at] = run.value
				} else {
					values[n][c.scan.place(position)] = run.value
				}
				position++
			}
		}
		bits := c.model.bits[group]
		if bits != 0 {
			if n != 0 && subsampled {
				count, transpose := 8, 1
				if p.color == 1 {
					count, transpose = 4, 2
				}
				for k := 1; k < count; k++ {
					at := jxrLPTranspose[transpose][k]
					values[1][at] = refineJXRLP(b, values[1][at], bits)
					values[2][at] = refineJXRLP(b, values[2][at], bits)
				}
			} else {
				for k := 1; k < 16; k++ {
					at := jxrLPTranspose[0][k]
					values[n][at] = refineJXRLP(b, values[n][at], bits)
				}
			}
		}
		if b.err != nil {
			return mean
		}
	}
	return mean
}

// writeChecked 在平面静态布局已校验前提下写入低通残差并更新模型
// 入参: b 位写入器, p 已校验平面格式, values 低通残差, reset, adapt 扫描及编码表控制, flags 逐分量标志工作缓冲
func (c *jxrLP) writeChecked(b *jxrBitWriter, p *jxrPlane, values [][16]int64, reset, adapt bool, flags []bool) {
	if b.err != nil {
		return
	}
	mean := c.writeResidualChecked(b, p, values, reset, flags)
	if b.err == nil {
		c.model.update(mean, p, 1)
		if adapt {
			c.block.adapt()
		}
	}
}

// writeResidualChecked 在平面分量和Context已校验前提下写入低通残差语法
// 入参: b 写入器, p 已校验平面格式, values 逐分量残差, reset 是否重置扫描累计, flags 标志工作缓冲
// 返回: [2]int 亮度及其他分量非零数量，错误保存在写入器中
func (c *jxrLP) writeResidualChecked(b *jxrBitWriter, p *jxrPlane, values [][16]int64, reset bool, flags []bool) [2]int {
	var mean [2]int
	if len(values) < p.channels || len(flags) < p.channels {
		b.err = fmt.Errorf("%w: JPEG XR lowpass output component storage", ErrInvalid)
		return mean
	}
	if c.model.bits[0] > 15 || c.model.bits[1] > 15 || c.countZero < -8 || c.countZero > 7 || c.countMax < -8 || c.countMax > 7 {
		b.err = fmt.Errorf("%w: JPEG XR lowpass output model state", ErrInvalid)
		return mean
	}
	subsampled := p.color == 1 || p.color == 2
	pattern := uint32(0)
	clear(flags[:p.channels])
	for n := range p.channels {
		if !b.noCancel && n&63 == 0 {
			if err := b.ctx.Err(); err != nil {
				b.err = err
				return mean
			}
		}
		if err := checkJXRWords(values[n][:], true); err != nil {
			b.err = err
			return mean
		}
		group, count := 0, 16
		if n != 0 {
			group = 1
			if p.color == 1 {
				count = 4
			} else if p.color == 2 {
				count = 8
			}
		}
		if values[n][0] != 0 {
			b.err = fmt.Errorf("%w: JPEG XR lowpass output DC slot", ErrInvalid)
			return mean
		}
		for k := 1; k < 16; k++ {
			if k >= count && values[n][k] != 0 {
				b.err = fmt.Errorf("%w: JPEG XR lowpass output component layout", ErrInvalid)
				return mean
			}
			coarse := jxrAbs(values[n][k]) >> c.model.bits[group]
			if coarse > 1<<30+1 {
				b.err = fmt.Errorf("%w: JPEG XR lowpass absolute level escape range", ErrUnsupported)
				return mean
			}
			if coarse != 0 {
				at := n
				if subsampled && n != 0 {
					at = 1
				}
				flags[at] = true
			}
		}
	}
	if reset {
		c.scan.reset()
	}
	planes := p.channels
	if subsampled {
		planes = 2
	}
	if p.color >= 1 && p.color <= 3 {
		for n := range planes {
			if flags[n] {
				pattern |= 1 << n
			}
		}
		maximum := uint32(planes*4 - 5)
		if c.countZero <= 0 || c.countMax < 0 {
			encoded := pattern
			if c.countMax < c.countZero {
				encoded = maximum - pattern
			}
			table := 0
			if subsampled {
				table = 1
			}
			writeJXRVLC(b, &jxrLPPatternWriteCode[table], uint8(encoded))
		} else {
			b.write(pattern, uint(planes))
		}
		c.countZero++
		if pattern == 0 {
			c.countZero -= 4
		}
		c.countMax++
		if pattern == maximum {
			c.countMax -= 4
		}
		c.countZero = max(-8, min(7, c.countZero))
		c.countMax = max(-8, min(7, c.countMax))
	} else {
		for n := range p.channels {
			b.flag(flags[n])
		}
	}
	var runs [15]jxrRunValue
	fastBlockOK := c.block.valid()
	for n := range planes {
		group := 0
		if n != 0 {
			group = 1
		}
		modelBits := c.model.bits[group]
		count, run, start := 0, uint8(0), 1
		if n != 0 && subsampled {
			limit, transpose, offset := 14, 1, 0
			start = 2
			if p.color == 1 {
				limit, transpose, offset, start = 6, 2, 1, 10
			}
			for k := range limit {
				at := jxrLPTranspose[transpose][jxrLPChromaRemap[(k>>1)+offset]]
				value := values[(k&1)+1][at]
				sign := value >> 63
				coarse := ((value ^ sign) - sign) >> modelBits
				if coarse != 0 {
					runs[count] = jxrRunValue{run: run, value: (coarse ^ sign) - sign}
					count++
					run = 0
				} else {
					run++
				}
			}
		} else {
			count = c.scan.gatherInto(values[n][:], modelBits, &runs)
		}
		mean[group] += count
		if fastBlockOK && modelBits <= 15 {
			if fb, ok := beginJXRFastBits(b, 148); ok {
				if count != 0 {
					c.block.writeFast(&fb, n != 0, start, runs[:count])
				}
				if modelBits != 0 {
					acc, used, bytePos, buf := fb.acc, fb.used, fb.bytePos, fb.buf
					refMask := int64(1)<<modelBits - 1
					thresh := int64(1) << modelBits
					rem := uint(modelBits)
					if n != 0 && subsampled {
						limit, transpose := 8, 1
						if p.color == 1 {
							limit, transpose = 4, 2
						}
						for k := 1; k < limit; k++ {
							at := jxrLPTranspose[transpose][k]
							for ch := 1; ch <= 2; ch++ {
								value := values[ch][at]
								sign := value >> 63
								mag := (value ^ sign) - sign
								ref := uint64(mag & refMask)
								if mag != 0 && mag < thresh {
									acc = acc<<(rem+1) | ref<<1 | uint64(sign&1)
									used += rem + 1
								} else {
									acc = acc<<rem | ref
									used += rem
								}
								if used >= 32 {
									used -= 32
									binary.BigEndian.PutUint32(buf[bytePos:], uint32(acc>>used))
									bytePos += 4
									acc &= uint64(1)<<used - 1
								}
							}
						}
					} else {
						src := &values[n]
						for k := 1; k < 16; k++ {
							value := src[jxrLPTranspose[0][k]]
							sign := value >> 63
							mag := (value ^ sign) - sign
							ref := uint64(mag & refMask)
							if mag != 0 && mag < thresh {
								acc = acc<<(rem+1) | ref<<1 | uint64(sign&1)
								used += rem + 1
							} else {
								acc = acc<<rem | ref
								used += rem
							}
							if used >= 32 {
								used -= 32
								binary.BigEndian.PutUint32(buf[bytePos:], uint32(acc>>used))
								bytePos += 4
								acc &= uint64(1)<<used - 1
							}
						}
					}
					fb.acc, fb.used, fb.bytePos = acc, used, bytePos
				}
				fb.commit(b)
				continue
			}
			if b.err != nil {
				return mean
			}
		}
		if count != 0 {
			c.block.write(b, n != 0, start, runs[:count])
		}
		if modelBits != 0 {
			if n != 0 && subsampled {
				limit, transpose := 8, 1
				if p.color == 1 {
					limit, transpose = 4, 2
				}
				for k := 1; k < limit; k++ {
					at := jxrLPTranspose[transpose][k]
					writeJXRLPRefinement(b, values[1][at], modelBits)
					writeJXRLPRefinement(b, values[2][at], modelBits)
				}
			} else {
				for k := 1; k < 16; k++ {
					writeJXRLPRefinement(b, values[n][jxrLPTranspose[0][k]], modelBits)
				}
			}
		}
		if b.err != nil {
			return mean
		}
	}
	return mean
}

// readChecked 在平面、块标志与系数缓冲布局已校验前提下按脏位图按需清零并读取宏块高通系数
// 入参: b 码流读取器, p 已校验图像平面, pattern 已校验逐分量块标志, control 宏块读取控制, values 系数缓冲
// 返回: [2]uint8 亮度及其他分量的细化位数，错误保存在读取器中
func (c *jxrHP) readChecked(b *jxrBits, p *jxrPlane, pattern []uint16, control jxrHPControl, values []int32) [2]uint8 {
	bits := c.model.bits
	if b.err != nil {
		return bits
	}
	dirty := control.dirty
	if !control.clean && dirty == nil {
		clear(values[:p.channels*256])
	}
	if control.reset {
		c.scan[0].reset()
		c.scan[1].reset()
	}
	direction := 0
	if control.vertical {
		direction = 1
	}
	scan := &c.scan[direction]
	trim := control.trim
	if p.bands != 0 {
		trim = 15
	}
	var src jxrFastBitSrc
	var bytePos, cache uint64
	var avail uint
	fast, fastInited := false, false
	var mean [2]int
	for i := range p.channels {
		group, blocks := 0, 16
		if i != 0 {
			group = 1
			if p.color == 1 {
				blocks = 4
			} else if p.color == 2 {
				blocks = 8
			}
		}
		width := bits[group]
		chBase := i * 256
		pat := pattern[i]
		shift := uint8(0)
		if control.spatial && width <= trim {
			shift = width
		}
		readFlex := control.spatial && width > trim
		remaining := uint(0)
		if readFlex {
			remaining = uint(width - trim)
		}
		prev := uint16(0)
		if !control.clean && dirty != nil {
			prev = dirty[i]
		}
		if !readFlex && prev == 0 && pat == 0 {
			if dirty != nil {
				dirty[i] = 0
			}
			continue
		}
		if !fastInited && (pat&uint16((uint32(1)<<blocks)-1) != 0 || readFlex) {
			fastInited = true
			var data []byte
			data, bytePos, cache, avail, fast = b.fastState()
			if fast {
				src = jxrFastBitSrc{b: b, data: data, limit4: uint64(len(data)) - 4}
			}
		}
		nextDirty := uint16(0)
		for block := range blocks {
			mapped := block
			if blocks == 16 {
				mapped = int(jxrHPBlockOrder[block])
			}
			bit := uint16(1) << mapped
			hasPat := pat>>block&1 != 0
			if !hasPat && !readFlex && prev&bit == 0 {
				continue
			}
			blockValues := values[chBase+mapped*16 : chBase+mapped*16+16]
			if prev&bit != 0 {
				clear(blockValues)
			}
			dst := (*[16]int32)(blockValues)
			if hasPat {
				var count int
				if fast {
					count, bytePos, cache, avail, fast = c.block.readIntoReg(&src, bytePos, cache, avail, scan, dst, i != 0, shift)
				} else {
					count = c.block.readInto(b, i != 0, scan, shift, blockValues)
				}
				if b.err != nil {
					return bits
				}
				mean[group] += count
				if readFlex {
					if fast {
						bytePos, cache, avail, fast = readJXRFlexBlockReg(&src, bytePos, cache, avail, dst, width, trim, remaining)
					} else {
						readJXRFlexBlock(b, blockValues, width, trim, remaining)
					}
					if b.err != nil {
						return bits
					}
				}
				nextDirty |= bit
			} else if readFlex {
				var wrote bool
				if fast {
					bytePos, cache, avail, wrote, fast = readJXRFlexZeroBlockReg(&src, bytePos, cache, avail, dst, trim, remaining)
				} else {
					wrote = readJXRFlexZeroBlock(b, blockValues, trim, remaining)
				}
				if b.err != nil {
					return bits
				}
				if wrote {
					nextDirty |= bit
				}
			}
		}
		if dirty != nil {
			dirty[i] = nextDirty
		}
	}
	if fast {
		b.syncFast(bytePos, cache, avail)
	}
	c.model.update(mean, p, 2)
	if control.adapt {
		c.block.adapt()
		c.cbp.adapt()
	}
	return bits
}

// writeChecked 在平面、模型与刚生成的非零块标志已校验前提下写入宏块三十二位高通残差，跳过重复全量重扫
// 入参: b 位写入器, p 已校验平面格式, pattern 已校验逐分量非零块标志, control 扫描及空间模式控制, values 完整三十二位高通残差, exact 是否拒绝细化位截断造成的精度损失
// 返回: [2]uint8 当前宏块的亮度及其他分量细化位数，错误保存在写入器中
func (c *jxrHP) writeChecked(b *jxrBitWriter, p *jxrPlane, pattern []uint16, control jxrHPControl, values []int32, exact bool) [2]uint8 {
	modelBits := c.model.bits
	if b.err != nil {
		return modelBits
	}
	trim := control.trim
	if p.bands != 0 {
		trim = 15
	}
	if exact && trim != 0 && (control.spatial || p.bands != 0) && (modelBits[0] != 0 || modelBits[1] != 0) {
		for n := range p.channels {
			group := 0
			if n != 0 {
				group = 1
			}
			mask := int32(1)<<min(modelBits[group], trim) - 1
			if mask == 0 {
				continue
			}
			for _, value := range values[n*256 : (n+1)*256] {
				if value&mask != 0 {
					b.err = fmt.Errorf("%w: JPEG XR omitted highpass refinement precision", ErrUnsupported)
					return modelBits
				}
			}
		}
	}
	if control.reset {
		c.scan[0].reset()
		c.scan[1].reset()
	}
	direction := 0
	if control.vertical {
		direction = 1
	}
	scan := &c.scan[direction]
	var mean [2]int
	var runs [15]jxrRunValue
	fastBlockOK := c.block.valid()
	for n := range p.channels {
		group, blocks := 0, 16
		if n != 0 {
			group = 1
			if p.color == 1 {
				blocks = 4
			} else if p.color == 2 {
				blocks = 8
			}
		}
		width := modelBits[group]
		chBase := n * 256
		pat := pattern[n]
		writeFlex := control.spatial && width > trim
		remaining := uint(0)
		refMask := int64(0)
		flexBytes := uint64(0)
		thresh := int64(1) << width
		if writeFlex {
			remaining = uint(width - trim)
			refMask = thresh - 1
			flexBytes = uint64((15*(remaining+1) + 7) >> 3)
		}
		if fastBlockOK {
			nzBlocks := uint64(bits.OnesCount16(pat))
			chMaxBytes := nzBlocks*112 + uint64(blocks)*flexBytes + 1
			if chMaxBytes == 1 {
				continue
			}
			if fb, ok := beginJXRFastBits(b, chMaxBytes); ok {
				for block := range blocks {
					mapped := block
					if blocks == 16 {
						mapped = int(jxrHPBlockOrder[block])
					}
					coefficients := values[chBase+mapped*16 : chBase+mapped*16+16]
					if pat>>block&1 != 0 {
						count := scan.gatherInto32(coefficients, width, &runs)
						if count == 0 {
							fb.commit(b)
							c.block.write(b, n != 0, 1, runs[:0])
							return modelBits
						}
						c.block.writeFast(&fb, n != 0, 1, runs[:count])
						mean[group] += count
					}
					if writeFlex {
						_ = coefficients[15]
						acc, used, bytePos, buf := fb.acc, fb.used, fb.bytePos, fb.buf
						for k := 1; k < 16; k++ {
							value := int64(coefficients[jxrLPTranspose[0][k]])
							sign := value >> 63
							mag := (value ^ sign) - sign
							ref := uint64((mag & refMask) >> trim)
							if mag < thresh && ref != 0 {
								acc = acc<<(remaining+1) | ref<<1 | uint64(sign&1)
								used += remaining + 1
							} else {
								acc = acc<<remaining | ref
								used += remaining
							}
							if used >= 32 {
								used -= 32
								binary.BigEndian.PutUint32(buf[bytePos:], uint32(acc>>used))
								bytePos += 4
								acc &= uint64(1)<<used - 1
							}
						}
						fb.acc, fb.used, fb.bytePos = acc, used, bytePos
					}
				}
				fb.commit(b)
				continue
			}
			if b.err != nil {
				return modelBits
			}
		}
		for block := range blocks {
			mapped := block
			if blocks == 16 {
				mapped = int(jxrHPBlockOrder[block])
			}
			coefficients := values[chBase+mapped*16 : chBase+mapped*16+16]
			hasNZ := pat>>block&1 != 0
			if !hasNZ && !writeFlex {
				continue
			}
			count := 0
			if hasNZ {
				count = scan.gatherInto32(coefficients, width, &runs)
			}
			if fastBlockOK && (!hasNZ || count > 0) {
				blkMaxBytes := uint64(count)*8 + flexBytes + 1
				if fb, ok := beginJXRFastBits(b, blkMaxBytes); ok {
					if hasNZ {
						c.block.writeFast(&fb, n != 0, 1, runs[:count])
						mean[group] += count
					}
					if writeFlex {
						_ = coefficients[15]
						acc, used, bytePos, buf := fb.acc, fb.used, fb.bytePos, fb.buf
						for k := 1; k < 16; k++ {
							value := int64(coefficients[jxrLPTranspose[0][k]])
							sign := value >> 63
							mag := (value ^ sign) - sign
							ref := uint64((mag & refMask) >> trim)
							if mag < thresh && ref != 0 {
								acc = acc<<(remaining+1) | ref<<1 | uint64(sign&1)
								used += remaining + 1
							} else {
								acc = acc<<remaining | ref
								used += remaining
							}
							if used >= 32 {
								used -= 32
								binary.BigEndian.PutUint32(buf[bytePos:], uint32(acc>>used))
								bytePos += 4
								acc &= uint64(1)<<used - 1
							}
						}
						fb.acc, fb.used, fb.bytePos = acc, used, bytePos
					}
					fb.commit(b)
					continue
				}
				if b.err != nil {
					return modelBits
				}
			}
			if hasNZ {
				c.block.write(b, n != 0, 1, runs[:count])
				mean[group] += count
			}
			if writeFlex {
				for k := 1; k < 16; k++ {
					value := int64(coefficients[jxrLPTranspose[0][k]])
					magnitude := value
					if magnitude < 0 {
						magnitude = -magnitude
					}
					ref := (magnitude & refMask) >> trim
					b.write(uint32(ref), remaining)
					if magnitude>>width == 0 && ref != 0 {
						b.flag(value < 0)
					}
				}
			}
			if b.err != nil {
				return modelBits
			}
		}
	}
	c.model.update(mean, p, 2)
	if control.adapt {
		c.block.adapt()
		c.cbp.adapt()
	}
	return modelBits
}

// readChecked 在平面、存储与编码表状态已校验前提下读取高通块标志残差
// 入参: b 码流读取器, p 已校验图像平面, values 逐分量块标志残差缓冲
func (c *jxrCBP) readChecked(b *jxrBits, p *jxrPlane, values []uint16) {
	if b.err != nil {
		return
	}
	clear(values[:p.channels])
	components := 1
	if p.color == 4 || p.color == 6 {
		components = p.channels
	}
	combined := p.color >= 1 && p.color <= 3
	for i := range components {
		count := readJXRVLC(b, &jxrCBPGroupCode[c.group.table])
		c.group.discriminant += jxrCBPGroupDelta[count]
		groups := refineJXRCBP(b, count)
		for block := range 4 {
			if groups>>block&1 == 0 {
				continue
			}
			table := &jxrCBPGroupCode[c.block.table]
			if combined {
				table = &jxrCBPChromaCode[c.block.table]
			}
			count = readJXRVLC(b, table)
			if combined {
				c.block.discriminant += jxrCBPChromaDelta[count]
			} else {
				c.block.discriminant += jxrCBPGroupDelta[count]
			}
			value := count + 1
			pattern := uint8(0)
			if value >= 6 {
				pattern = (readJXRThird(b) + 1) << 4
				if value >= 9 {
					value += readJXRThird(b)
				}
				value -= 6
			}
			index := jxrCBPRefineOffset[value]
			if refBits := jxrCBPRefineBits[value]; refBits != 0 {
				index += uint8(b.read(uint(refBits)))
			}
			pattern |= jxrCBPRefineValue[index]
			switch p.color {
			case 3:
				values[0] |= uint16(pattern&15) << (block * 4)
				for k := range 2 {
					if pattern>>(k+4)&1 != 0 {
						count := uint8(0)
						if b.ensure(3) {
							cache := b.cache
							lz := uint(bits.LeadingZeros64(cache))
							if lz < 2 {
								count = uint8(lz)
								used := lz + 1
								b.cache = cache << used
								b.avail -= uint64(used)
								b.bit += uint64(used)
							} else {
								count = 2 + uint8((cache>>61)&1)
								b.cache = cache << 3
								b.avail -= 3
								b.bit += 3
							}
						} else if !b.flag() {
							count = 1
							if !b.flag() {
								count = 2 + uint8(b.read(1))
							}
						}
						values[k+1] |= uint16(refineJXRCBP(b, count+1)) << (block * 4)
					}
				}
			case 2:
				values[0] |= uint16(pattern&15) << (block * 4)
				for k := range 2 {
					if pattern>>(k+4)&1 != 0 {
						mask := jxrCBP422Shift[readJXRThird(b)+1]
						values[k+1] |= uint16(mask) << jxrCBP422Shift[block]
					}
				}
			case 1:
				values[0] |= uint16(pattern&15) << (block * 4)
				values[1] |= uint16(pattern>>4&1) << block
				values[2] |= uint16(pattern>>5&1) << block
			default:
				values[i] |= uint16(pattern) << (block * 4)
			}
			if b.err != nil {
				return
			}
		}
	}
}

// predictChecked 在平面、相邻缓冲与预测状态已校验前提下重建高通块标志并更新模型
// 入参: p 已校验图像平面, residual 残差, left, top 相邻标志, firstColumn, firstRow 分块边缘, values 输出切片
func (c *jxrCBP) predictChecked(p *jxrPlane, residual, left, top []uint16, firstColumn, firstRow bool, values []uint16) {
	for i := range p.channels {
		group, count, leftBit, topBit := 0, 16, uint(5), uint(10)
		if i != 0 {
			group = 1
			if p.color == 2 {
				count, leftBit, topBit = 8, 1, 6
			} else if p.color == 1 {
				count, leftBit, topBit = 4, 1, 2
			}
		}
		value := residual[i]
		if c.state[group] == 0 {
			if firstColumn {
				if firstRow {
					value ^= 1
				} else {
					value ^= top[i] >> topBit & 1
				}
			} else {
				value ^= left[i] >> leftBit & 1
			}
			switch count {
			case 16:
				value ^= 2 & (value << 1)
				value ^= 16 & (value << 3)
				value ^= 32 & (value << 1)
				value ^= (value & 0x33) << 2
				value ^= (value & 0xcc) << 6
				value ^= (value & 0x3300) << 2
			case 8:
				value ^= (value & 1) << 1
				value ^= (value & 3) << 2
				value ^= (value & 12) << 2
				value ^= (value & 48) << 2
			case 4:
				value ^= 2 & (value << 1)
				value ^= (value & 3) << 2
			}
		} else if c.state[group] == 2 {
			value ^= uint16(1<<count - 1)
		}
		values[i] = value
		c.update(group, value, count)
	}
}

// update 按重建块标志的非零数量更新预测模型，抽样分量归一化到十六块
// 入参: group 亮度或其他分量组, value 重建块标志, count 分量的实际块数
func (c *jxrCBP) update(group int, value uint16, count int) {
	ones := bits.OnesCount16(value) * (16 / count)
	c.ones[group] = min(15, max(-16, c.ones[group]+ones-3))
	c.zeroes[group] = min(15, max(-16, c.zeroes[group]+16-ones-3))
	c.state[group] = 0
	if c.ones[group] < 0 {
		c.state[group] = 2
		if c.ones[group] < c.zeroes[group] {
			c.state[group] = 1
		}
	} else if c.zeroes[group] < 0 {
		c.state[group] = 2
	}
}

// adapt 更新高通块标志的双编码表
func (c *jxrCBP) adapt() {
	c.group.adapt()
	c.block.adapt()
}

// writeChecked 在平面、残差与编码表状态已校验前提下写入高通块标志残差
// 入参: b 位写入器, p 已校验平面格式, values 已校验逐分量块标志残差
func (c *jxrCBP) writeChecked(b *jxrBitWriter, p *jxrPlane, values []uint16) {
	if b.err != nil {
		return
	}
	components := 1
	if p.color == 4 || p.color == 6 {
		components = p.channels
	}
	combined := p.color >= 1 && p.color <= 3
	for n := range components {
		if !b.noCancel && n&63 == 0 {
			if err := b.ctx.Err(); err != nil {
				b.err = err
				return
			}
		}
		var layout [4][3]uint8
		groups := uint8(0)
		for block := range 4 {
			layout[block][0] = uint8(values[n] >> (block * 4) & 15)
			if combined {
				for k := range 2 {
					switch p.color {
					case 1:
						layout[block][k+1] = uint8(values[k+1] >> block & 1)
					case 2:
						layout[block][k+1] = uint8(values[k+1] >> jxrCBP422Shift[block] & 5)
					case 3:
						layout[block][k+1] = uint8(values[k+1] >> (block * 4) & 15)
					}
				}
			}
			if layout[block] != [3]uint8{} {
				groups |= 1 << block
			}
		}
		count := uint8(bits.OnesCount8(groups))
		writeJXRVLC(b, &jxrCBPGroupWriteCode[c.group.table], count)
		if b.err == nil {
			c.group.discriminant += jxrCBPGroupDelta[count]
		}
		writeJXRCBPRefinement(b, groups)
		for block := range 4 {
			if groups>>block&1 != 0 {
				c.writeGroup(b, p.color, layout[block])
			}
		}
		if b.err != nil {
			return
		}
	}
}

// writeGroup 写入单个四块组的亮度掩码及存在的色度细化字段
// 入参: b 位写入器, color 内部颜色格式, pattern 亮度或独立分量、U及V的组掩码
func (c *jxrCBP) writeGroup(b *jxrBitWriter, color uint8, pattern [3]uint8) {
	if b.err != nil {
		return
	}
	class := jxrCBPNibbleClass[pattern[0]]
	chroma := uint8(0)
	if pattern[1] != 0 {
		chroma |= 1
	}
	if pattern[2] != 0 {
		chroma |= 2
	}
	symbol := class - 1
	if chroma != 0 {
		symbol = min(class, 3) + 5
	}
	combined := color >= 1 && color <= 3
	if combined {
		writeJXRVLC(b, &jxrCBPChromaWriteCode[c.block.table], symbol)
		if b.err == nil {
			c.block.discriminant += jxrCBPChromaDelta[symbol]
		}
	} else {
		writeJXRVLC(b, &jxrCBPGroupWriteCode[c.block.table], symbol)
		if b.err == nil {
			c.block.discriminant += jxrCBPGroupDelta[symbol]
		}
	}
	if chroma != 0 {
		writeJXRVLC(b, &jxrThirdWriteCode, chroma-1)
		if class >= 3 {
			writeJXRVLC(b, &jxrThirdWriteCode, class-3)
		}
	}
	b.write(uint32(jxrCBPNibbleRef[pattern[0]]), uint(jxrCBPRefineBits[class]))
	for k := range 2 {
		if pattern[k+1] == 0 {
			continue
		}
		if color == 3 {
			count := uint8(bits.OnesCount8(pattern[k+1]))
			writeJXRVLC(b, &jxrChromaCountWriteCode, count-1)
			writeJXRCBPRefinement(b, pattern[k+1])
		} else if color == 2 {
			symbol := uint8(0)
			if pattern[k+1] == 4 {
				symbol = 1
			} else if pattern[k+1] == 5 {
				symbol = 2
			}
			writeJXRVLC(b, &jxrThirdWriteCode, symbol)
		}
	}
}

// residualChecked 在平面、相邻缓冲与预测状态已校验前提下计算高通块标志残差并更新模型
// 入参: p 已校验平面格式, values 原始标志, left, top 相邻标志, firstColumn, firstRow 分块边缘, residual 输出切片
func (c *jxrCBP) residualChecked(p *jxrPlane, values, left, top []uint16, firstColumn, firstRow bool, residual []uint16) {
	for n := range p.channels {
		group, count, leftBit, topBit := 0, 16, uint(5), uint(10)
		if n != 0 {
			group = 1
			if p.color == 2 {
				count, leftBit, topBit = 8, 1, 6
			} else if p.color == 1 {
				count, leftBit, topBit = 4, 1, 2
			}
		}
		value := values[n]
		if c.state[group] == 0 {
			switch count {
			case 16:
				value ^= (value & 0x3300) << 2
				value ^= (value & 0xcc) << 6
				value ^= (value & 0x33) << 2
				value ^= 32 & (value << 1)
				value ^= 16 & (value << 3)
				value ^= 2 & (value << 1)
			case 8:
				value ^= (value & 48) << 2
				value ^= (value & 12) << 2
				value ^= (value & 3) << 2
				value ^= (value & 1) << 1
			case 4:
				value ^= (value & 3) << 2
				value ^= 2 & (value << 1)
			}
			if firstColumn {
				if firstRow {
					value ^= 1
				} else {
					value ^= top[n] >> topBit & 1
				}
			} else {
				value ^= left[n] >> leftBit & 1
			}
		} else if c.state[group] == 2 {
			value ^= uint16(1<<count - 1)
		}
		c.update(group, values[n], count)
		residual[n] = value
	}
}

// read 读取不超过十五个非零系数的游程编码，非法位置不用于访问系数数组
// 入参: b 码流读取器, chroma 是否使用色度编码状态, start 起始扫描位置
// 返回: [15]jxrRunValue 游程与系数, int 非零数量，错误保存在读取器中
func (c *jxrBlock) read(b *jxrBits, chroma bool, start int) ([15]jxrRunValue, int) {
	var values [15]jxrRunValue
	if start < 1 || start > 15 {
		b.fail(fmt.Errorf("%w: JPEG XR block scan start", ErrInvalid))
		return values, 0
	}
	group := 0
	if chroma {
		group = 1
	}
	first := c.first[group].first(b)
	sign := b.flag()
	runZero, next := first&1, first>>2
	context := runZero & next
	value := int64(1)
	if first&2 != 0 {
		value = c.level[context].absolute(b)
	}
	if sign {
		value = -value
	}
	run := uint8(0)
	if runZero == 0 {
		run = readJXRRun(b, 15-start)
	}
	values[0] = jxrRunValue{run, value}
	indexTables := &c.index[group]
	location, count := start+int(run)+1, 1
	for b.err == nil && next != 0 {
		if location >= 16 || count >= len(values) {
			b.fail(fmt.Errorf("%w: JPEG XR block coefficient count", ErrInvalid))
			break
		}
		run = 0
		if next&1 == 0 {
			run = readJXRRun(b, 15-location)
		}
		location += int(run) + 1
		index := uint8(0)
		if location < 15 {
			index = indexTables[context].index(b)
		} else if location == 15 {
			if b.ensure(3) {
				ones := uint(bits.LeadingZeros64(^b.cache))
				switch ones {
				case 0:
					b.cache <<= 1
					b.avail--
					b.bit++
				case 1:
					index = 2
					b.cache <<= 2
					b.avail -= 2
					b.bit += 2
				case 2:
					index = 1
					b.cache <<= 3
					b.avail -= 3
					b.bit += 3
				default:
					index = 3
					b.cache <<= 3
					b.avail -= 3
					b.bit += 3
				}
			} else if b.flag() {
				index = 2
				if b.flag() {
					index = 1
					if b.flag() {
						index = 3
					}
				}
			}
		} else if location == 16 {
			if b.flag() {
				index = 1
			}
		} else {
			b.fail(fmt.Errorf("%w: JPEG XR block coefficient position", ErrInvalid))
		}
		next = index >> 1
		context &= next
		sign = b.flag()
		value = 1
		if index&1 != 0 {
			value = c.level[context].absolute(b)
		}
		if sign {
			value = -value
		}
		values[count] = jxrRunValue{run, value}
		count++
	}
	return values, count
}

// readIntoReg 在寄存器位流状态上融合块级变长解码与自适应扫描放置，全部参数走寄存器传递避免参数溢出至栈
// 入参: src 共享只读码流上下文, bytePos 下次填充字节偏移, cache 高位对齐位缓冲, avail 有效位数, scan 自适应扫描表, dst 长度为十六的目标块指针, chroma 是否使用色度编码状态, shift 空间模式右移对齐位数
// 返回: int 非零系数数量, uint64 更新后字节偏移, uint64 更新后位缓冲, uint 更新后有效位数, bool 是否仍在寄存器快路径
func (c *jxrBlock) readIntoReg(src *jxrFastBitSrc, bytePos, cache uint64, avail uint, scan *jxrScan, dst *[16]int32, chroma bool, shift uint8) (int, uint64, uint64, uint, bool) {
	b, data, limit4 := src.b, src.data, src.limit4
	if avail < 24 {
		if bytePos <= limit4 {
			cache |= uint64(binary.BigEndian.Uint32(data[bytePos:bytePos+4])) << (32 - avail)
			bytePos += 4
			avail += 32
		}
		if avail < 24 {
			b.syncFast(bytePos, cache, avail)
			return c.readIntoSlow(b, chroma, scan, shift, dst[:]), 0, 0, 0, false
		}
	}
	group := 0
	if chroma {
		group = 1
	}
	fVLC := &c.first[group]
	fc := jxrFirstCode[fVLC.table][cache>>56]
	if fc.bits == 0 {
		b.syncFast(bytePos, cache, avail)
		b.fail(fmt.Errorf("%w: JPEG XR variable-length code", ErrInvalid))
		return 0, 0, 0, 0, false
	}
	first := fc.value
	cache <<= fc.bits
	avail -= uint(fc.bits)
	fVLC.discriminant[0] += jxrFirstDelta[fVLC.delta[0]][first]
	fVLC.discriminant[1] += jxrFirstDelta[fVLC.delta[1]][first]
	sign := int64(cache) >> 63
	cache <<= 1
	avail--
	runZero, next := first&1, first>>2
	context := runZero & next
	value := int64(1)
	escaped := false
	if first&2 != 0 {
		lvl := &c.level[context]
		ac := jxrAbsCodeTable[lvl.table&1][cache>>58]
		lvl.discriminant += int(ac.delta)
		used := uint(ac.used)
		if ac.base != 0 {
			value = int64(ac.base)
			if extra := uint(ac.extra); extra != 0 {
				value += int64((cache << used) >> (64 - extra))
				used += extra
			}
			cache <<= used
			avail -= used
		} else {
			cache <<= used
			avail -= used
			b.syncFast(bytePos, cache, avail)
			value = readJXRAbsoluteEscape(b)
			if b.err != nil {
				return 0, 0, 0, 0, false
			}
			_, np, nc, na, ok := b.fastState()
			if ok && na < 24 && np <= limit4 {
				nc |= uint64(binary.BigEndian.Uint32(data[np:np+4])) << (32 - na)
				np += 4
				na += 32
			}
			if ok && na >= 24 {
				bytePos, cache, avail = np, nc, na
			} else {
				escaped = true
			}
		}
	}
	value = (value ^ sign) - sign
	if escaped {
		run := uint8(0)
		if runZero == 0 {
			run = readJXRRun(b, 14)
			if b.err != nil {
				return 0, 0, 0, 0, false
			}
		}
		shifted := value << shift
		if (uint64(shifted)+jxrInt32Bias)>>32 != 0 {
			b.fail(fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid))
			return 0, 0, 0, 0, false
		}
		dst[scan.place(1+int(run))] = int32(shifted)
		if next != 0 {
			return c.readIntoTail(b, group, scan, shift, dst[:], 2+int(run), 1, context, next), 0, 0, 0, false
		}
		return 1, 0, 0, 0, false
	}
	run := uint8(0)
	if runZero == 0 {
		lz := uint(bits.LeadingZeros64(cache))
		var rIdx int
		var rUsed uint
		if lz < 3 {
			rIdx = int(lz)
			rUsed = lz + 1
		} else {
			rIdx = 3 + int((cache>>60)&1)
			rUsed = 4
		}
		run = jxrRunBase[rIdx]
		if extra := uint(jxrRunBits[rIdx]); extra != 0 {
			run += uint8((cache << rUsed) >> (64 - extra))
			rUsed += extra
		}
		cache <<= rUsed
		avail -= rUsed
	}
	shifted := value << shift
	if (uint64(shifted)+jxrInt32Bias)>>32 != 0 {
		b.syncFast(bytePos, cache, avail)
		b.fail(fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid))
		return 0, 0, 0, 0, false
	}
	dst[scan.place(1+int(run))] = int32(shifted)
	indexTables := &c.index[group]
	location, count := 2+int(run), 1
	for next != 0 {
		if location >= 16 || count >= 15 {
			b.syncFast(bytePos, cache, avail)
			b.fail(fmt.Errorf("%w: JPEG XR block coefficient count", ErrInvalid))
			return count, 0, 0, 0, false
		}
		if avail < 24 {
			if bytePos <= limit4 {
				cache |= uint64(binary.BigEndian.Uint32(data[bytePos:bytePos+4])) << (32 - avail)
				bytePos += 4
				avail += 32
			}
			if avail < 24 {
				b.syncFast(bytePos, cache, avail)
				return c.readIntoTail(b, group, scan, shift, dst[:], location, count, context, next), 0, 0, 0, false
			}
		}
		run = 0
		if next&1 == 0 {
			maximum := 15 - location
			if maximum < 1 {
				b.syncFast(bytePos, cache, avail)
				b.fail(fmt.Errorf("%w: JPEG XR run range", ErrInvalid))
				return count, 0, 0, 0, false
			}
			if maximum == 1 {
				run = 1
			} else if maximum < 5 {
				lz := uint(bits.LeadingZeros64(cache))
				limit := uint(maximum - 1)
				if lz < limit {
					used := lz + 1
					cache <<= used
					avail -= used
					run = uint8(used)
				} else {
					cache <<= limit
					avail -= limit
					run = uint8(maximum)
				}
			} else {
				lz := uint(bits.LeadingZeros64(cache))
				var rIdx int
				var rUsed uint
				if lz < 3 {
					rIdx = int(lz)
					rUsed = lz + 1
				} else {
					rIdx = 3 + int((cache>>60)&1)
					rUsed = 4
				}
				rIdx += 5 * int(jxrRunBin[maximum])
				run = jxrRunBase[rIdx]
				if extra := uint(jxrRunBits[rIdx]); extra != 0 {
					run += uint8((cache << rUsed) >> (64 - extra))
					rUsed += extra
				}
				cache <<= rUsed
				avail -= rUsed
				if int(run) > maximum {
					b.syncFast(bytePos, cache, avail)
					b.fail(fmt.Errorf("%w: JPEG XR run exceeds block", ErrInvalid))
					return count, 0, 0, 0, false
				}
			}
		}
		location += int(run) + 1
		index := uint8(0)
		if location < 15 {
			iVLC := &indexTables[context]
			ic := jxrIndexCode[iVLC.table][cache>>56]
			if ic.bits == 0 {
				b.syncFast(bytePos, cache, avail)
				b.fail(fmt.Errorf("%w: JPEG XR variable-length code", ErrInvalid))
				return count, 0, 0, 0, false
			}
			index = ic.value
			cache <<= ic.bits
			avail -= uint(ic.bits)
			iVLC.discriminant[0] += jxrIndexDelta[iVLC.delta[0]][index]
			iVLC.discriminant[1] += jxrIndexDelta[iVLC.delta[1]][index]
		} else if location == 15 {
			ones := uint(bits.LeadingZeros64(^cache))
			switch ones {
			case 0:
				cache <<= 1
				avail--
			case 1:
				index = 2
				cache <<= 2
				avail -= 2
			case 2:
				index = 1
				cache <<= 3
				avail -= 3
			default:
				index = 3
				cache <<= 3
				avail -= 3
			}
		} else if location == 16 {
			if int64(cache) < 0 {
				index = 1
			}
			cache <<= 1
			avail--
		} else {
			b.syncFast(bytePos, cache, avail)
			b.fail(fmt.Errorf("%w: JPEG XR block coefficient position", ErrInvalid))
			return count, 0, 0, 0, false
		}
		next = index >> 1
		context &= next
		sign = int64(cache) >> 63
		cache <<= 1
		avail--
		value = 1
		escaped = false
		if index&1 != 0 {
			lvl := &c.level[context]
			ac := jxrAbsCodeTable[lvl.table&1][cache>>58]
			lvl.discriminant += int(ac.delta)
			used := uint(ac.used)
			if ac.base != 0 {
				value = int64(ac.base)
				if extra := uint(ac.extra); extra != 0 {
					value += int64((cache << used) >> (64 - extra))
					used += extra
				}
				cache <<= used
				avail -= used
			} else {
				cache <<= used
				avail -= used
				b.syncFast(bytePos, cache, avail)
				value = readJXRAbsoluteEscape(b)
				if b.err != nil {
					return count, 0, 0, 0, false
				}
				_, np, nc, na, ok := b.fastState()
				if ok && na < 24 && np <= limit4 {
					nc |= uint64(binary.BigEndian.Uint32(data[np:np+4])) << (32 - na)
					np += 4
					na += 32
				}
				if ok && na >= 24 {
					bytePos, cache, avail = np, nc, na
				} else {
					escaped = true
				}
			}
		}
		value = (value ^ sign) - sign
		shifted = value << shift
		if (uint64(shifted)+jxrInt32Bias)>>32 != 0 {
			if !escaped {
				b.syncFast(bytePos, cache, avail)
			}
			b.fail(fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid))
			return count, 0, 0, 0, false
		}
		dst[scan.place(location-1)] = int32(shifted)
		count++
		if escaped {
			if next != 0 {
				return c.readIntoTail(b, group, scan, shift, dst[:], location, count, context, next), 0, 0, 0, false
			}
			return count, 0, 0, 0, false
		}
	}
	return count, bytePos, cache, avail, true
}

// readInto 融合块级变长解码与自适应扫描放置，直接将结果原地写入高通块系数切片
// 入参: b 码流读取器, chroma 是否使用色度编码状态, scan 自适应扫描表, shift 空间模式右移对齐位数, dst 长度为十六的目标块切片
// 返回: int 非零系数数量，错误保存在读取器中
func (c *jxrBlock) readInto(b *jxrBits, chroma bool, scan *jxrScan, shift uint8, dst []int32) int {
	_ = dst[15]
	if b.avail < 24 && !b.refill() {
		return c.readIntoSlow(b, chroma, scan, shift, dst)
	}
	cache, avail, cacheEnd := b.cache, b.avail, b.cacheEnd
	group := 0
	if chroma {
		group = 1
	}
	fVLC := &c.first[group]
	fc := jxrFirstCode[fVLC.table][cache>>56]
	if fc.bits == 0 {
		b.cache, b.avail, b.bit = cache, avail, cacheEnd-avail
		b.fail(fmt.Errorf("%w: JPEG XR variable-length code", ErrInvalid))
		return 0
	}
	first := fc.value
	cache <<= fc.bits
	avail -= uint64(fc.bits)
	fVLC.discriminant[0] += jxrFirstDelta[fVLC.delta[0]][first]
	fVLC.discriminant[1] += jxrFirstDelta[fVLC.delta[1]][first]
	sign := int64(cache) >> 63
	cache <<= 1
	avail--
	runZero, next := first&1, first>>2
	context := runZero & next
	value := int64(1)
	escaped := false
	if first&2 != 0 {
		lvl := &c.level[context]
		ac := jxrAbsCodeTable[lvl.table&1][cache>>58]
		lvl.discriminant += int(ac.delta)
		used := uint(ac.used)
		if ac.base != 0 {
			value = int64(ac.base)
			if extra := uint(ac.extra); extra != 0 {
				value += int64((cache << used) >> (64 - extra))
				used += extra
			}
			cache <<= used
			avail -= uint64(used)
		} else {
			cache <<= used
			avail -= uint64(used)
			b.cache, b.avail, b.bit = cache, avail, cacheEnd-avail
			value = readJXRAbsoluteEscape(b)
			if b.err != nil {
				return 0
			}
			if b.avail >= 24 || b.refill() {
				cache, avail, cacheEnd = b.cache, b.avail, b.cacheEnd
			} else {
				escaped = true
			}
		}
	}
	value = (value ^ sign) - sign
	if escaped {
		run := uint8(0)
		if runZero == 0 {
			run = readJXRRun(b, 14)
			if b.err != nil {
				return 0
			}
		}
		shifted := value << shift
		if (uint64(shifted)+jxrInt32Bias)>>32 != 0 {
			b.fail(fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid))
			return 0
		}
		dst[scan.place(1+int(run))] = int32(shifted)
		if next != 0 {
			return c.readIntoTail(b, group, scan, shift, dst, 2+int(run), 1, context, next)
		}
		return 1
	}
	run := uint8(0)
	if runZero == 0 {
		lz := uint(bits.LeadingZeros64(cache))
		var rIdx int
		var rUsed uint
		if lz < 3 {
			rIdx = int(lz)
			rUsed = lz + 1
		} else {
			rIdx = 3 + int((cache>>60)&1)
			rUsed = 4
		}
		run = jxrRunBase[rIdx]
		if extra := uint(jxrRunBits[rIdx]); extra != 0 {
			run += uint8((cache << rUsed) >> (64 - extra))
			rUsed += extra
		}
		cache <<= rUsed
		avail -= uint64(rUsed)
	}
	shifted := value << shift
	if (uint64(shifted)+jxrInt32Bias)>>32 != 0 {
		b.cache, b.avail, b.bit = cache, avail, cacheEnd-avail
		b.fail(fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid))
		return 0
	}
	dst[scan.place(1+int(run))] = int32(shifted)
	indexTables := &c.index[group]
	location, count := 2+int(run), 1
	for next != 0 {
		if location >= 16 || count >= 15 {
			b.cache, b.avail, b.bit = cache, avail, cacheEnd-avail
			b.fail(fmt.Errorf("%w: JPEG XR block coefficient count", ErrInvalid))
			return count
		}
		if avail < 24 {
			b.cache, b.avail, b.bit = cache, avail, cacheEnd-avail
			if !b.refill() {
				return c.readIntoTail(b, group, scan, shift, dst, location, count, context, next)
			}
			cache, avail, cacheEnd = b.cache, b.avail, b.cacheEnd
		}
		run = 0
		if next&1 == 0 {
			maximum := 15 - location
			if maximum < 1 {
				b.cache, b.avail, b.bit = cache, avail, cacheEnd-avail
				b.fail(fmt.Errorf("%w: JPEG XR run range", ErrInvalid))
				return count
			}
			if maximum == 1 {
				run = 1
			} else if maximum < 5 {
				lz := uint(bits.LeadingZeros64(cache))
				limit := uint(maximum - 1)
				if lz < limit {
					used := lz + 1
					cache <<= used
					avail -= uint64(used)
					run = uint8(used)
				} else {
					cache <<= limit
					avail -= uint64(limit)
					run = uint8(maximum)
				}
			} else {
				lz := uint(bits.LeadingZeros64(cache))
				var rIdx int
				var rUsed uint
				if lz < 3 {
					rIdx = int(lz)
					rUsed = lz + 1
				} else {
					rIdx = 3 + int((cache>>60)&1)
					rUsed = 4
				}
				rIdx += 5 * int(jxrRunBin[maximum])
				run = jxrRunBase[rIdx]
				if extra := uint(jxrRunBits[rIdx]); extra != 0 {
					run += uint8((cache << rUsed) >> (64 - extra))
					rUsed += extra
				}
				cache <<= rUsed
				avail -= uint64(rUsed)
				if int(run) > maximum {
					b.cache, b.avail, b.bit = cache, avail, cacheEnd-avail
					b.fail(fmt.Errorf("%w: JPEG XR run exceeds block", ErrInvalid))
					return count
				}
			}
		}
		location += int(run) + 1
		index := uint8(0)
		if location < 15 {
			iVLC := &indexTables[context]
			ic := jxrIndexCode[iVLC.table][cache>>56]
			if ic.bits == 0 {
				b.cache, b.avail, b.bit = cache, avail, cacheEnd-avail
				b.fail(fmt.Errorf("%w: JPEG XR variable-length code", ErrInvalid))
				return count
			}
			index = ic.value
			cache <<= ic.bits
			avail -= uint64(ic.bits)
			iVLC.discriminant[0] += jxrIndexDelta[iVLC.delta[0]][index]
			iVLC.discriminant[1] += jxrIndexDelta[iVLC.delta[1]][index]
		} else if location == 15 {
			ones := uint(bits.LeadingZeros64(^cache))
			switch ones {
			case 0:
				cache <<= 1
				avail--
			case 1:
				index = 2
				cache <<= 2
				avail -= 2
			case 2:
				index = 1
				cache <<= 3
				avail -= 3
			default:
				index = 3
				cache <<= 3
				avail -= 3
			}
		} else if location == 16 {
			if int64(cache) < 0 {
				index = 1
			}
			cache <<= 1
			avail--
		} else {
			b.cache, b.avail, b.bit = cache, avail, cacheEnd-avail
			b.fail(fmt.Errorf("%w: JPEG XR block coefficient position", ErrInvalid))
			return count
		}
		next = index >> 1
		context &= next
		sign = int64(cache) >> 63
		cache <<= 1
		avail--
		value = 1
		escaped = false
		if index&1 != 0 {
			lvl := &c.level[context]
			ac := jxrAbsCodeTable[lvl.table&1][cache>>58]
			lvl.discriminant += int(ac.delta)
			used := uint(ac.used)
			if ac.base != 0 {
				value = int64(ac.base)
				if extra := uint(ac.extra); extra != 0 {
					value += int64((cache << used) >> (64 - extra))
					used += extra
				}
				cache <<= used
				avail -= uint64(used)
			} else {
				cache <<= used
				avail -= uint64(used)
				b.cache, b.avail, b.bit = cache, avail, cacheEnd-avail
				value = readJXRAbsoluteEscape(b)
				if b.err != nil {
					return count
				}
				if b.avail >= 24 || b.refill() {
					cache, avail, cacheEnd = b.cache, b.avail, b.cacheEnd
				} else {
					escaped = true
				}
			}
		}
		value = (value ^ sign) - sign
		shifted = value << shift
		if (uint64(shifted)+jxrInt32Bias)>>32 != 0 {
			if !escaped {
				b.cache, b.avail, b.bit = cache, avail, cacheEnd-avail
			}
			b.fail(fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid))
			return count
		}
		dst[scan.place(location-1)] = int32(shifted)
		count++
		if escaped {
			if next != 0 {
				return c.readIntoTail(b, group, scan, shift, dst, location, count, context, next)
			}
			return count
		}
	}
	b.cache, b.avail, b.bit = cache, avail, cacheEnd-avail
	return count
}

// readIntoSlow 在流末尾无法填充完整缓存时通过逐位读取解码并原地放置块系数
// 入参: b 码流读取器, chroma 是否使用色度编码状态, scan 自适应扫描表, shift 空间模式右移对齐位数, dst 目标块切片
// 返回: int 非零系数数量，错误保存在读取器中
func (c *jxrBlock) readIntoSlow(b *jxrBits, chroma bool, scan *jxrScan, shift uint8, dst []int32) int {
	runs, count := c.read(b, chroma, 1)
	if b.err != nil {
		return count
	}
	position := 1
	for _, run := range runs[:count] {
		position += int(run.run)
		at := scan.place(position)
		shifted := run.value << shift
		if (uint64(shifted)+jxrInt32Bias)>>32 != 0 {
			b.fail(fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid))
			return count
		}
		dst[at] = int32(shifted)
		position++
	}
	return count
}

// readIntoTail 在寄存器快路耗尽且无法继续批量填充时以逐位读取完成块内剩余非零系数
// 入参: b 码流读取器, group 亮色组下标, scan 自适应扫描表, shift 对齐移位, dst 目标块切片, location 当前扫描游标, count 已解数量, context 上下文标志, next 后续系数标志
// 返回: int 总非零系数数量，错误保存在读取器中
func (c *jxrBlock) readIntoTail(b *jxrBits, group int, scan *jxrScan, shift uint8, dst []int32, location, count int, context, next uint8) int {
	indexTables := &c.index[group]
	for b.err == nil && next != 0 {
		if location >= 16 || count >= 15 {
			b.fail(fmt.Errorf("%w: JPEG XR block coefficient count", ErrInvalid))
			break
		}
		run := uint8(0)
		if next&1 == 0 {
			run = readJXRRun(b, 15-location)
		}
		location += int(run) + 1
		index := uint8(0)
		if location < 15 {
			index = indexTables[context].index(b)
		} else if location == 15 {
			if b.flag() {
				index = 2
				if b.flag() {
					index = 1
					if b.flag() {
						index = 3
					}
				}
			}
		} else if location == 16 {
			if b.flag() {
				index = 1
			}
		} else {
			b.fail(fmt.Errorf("%w: JPEG XR block coefficient position", ErrInvalid))
		}
		next = index >> 1
		context &= next
		sign := b.flag()
		value := int64(1)
		if index&1 != 0 {
			value = c.level[context].absolute(b)
		}
		if sign {
			value = -value
		}
		if b.err != nil {
			return count
		}
		shifted := value << shift
		if (uint64(shifted)+jxrInt32Bias)>>32 != 0 {
			b.fail(fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid))
			return count
		}
		dst[scan.place(location-1)] = int32(shifted)
		count++
	}
	return count
}

// adapt 更新一个频带的全部编码表，亮度和色度状态保持独立
func (c *jxrBlock) adapt() {
	c.first[0].adapt(4)
	c.first[1].adapt(4)
	c.index[0][0].adapt(3)
	c.index[0][1].adapt(3)
	c.index[1][0].adapt(3)
	c.index[1][1].adapt(3)
	c.level[0].adapt()
	c.level[1].adapt()
}

// valid 检查块级自适应编码器全部内部表索引是否处于合法状态
// 返回: bool 全部内部编码表状态合法时为真
func (c *jxrBlock) valid() bool {
	return c.first[0].table < 5 && c.first[0].delta[0] < 4 && c.first[0].delta[1] < 4 &&
		c.first[1].table < 5 && c.first[1].delta[0] < 4 && c.first[1].delta[1] < 4 &&
		c.index[0][0].table < 4 && c.index[0][0].delta[0] < 3 && c.index[0][0].delta[1] < 3 &&
		c.index[0][1].table < 4 && c.index[0][1].delta[0] < 3 && c.index[0][1].delta[1] < 3 &&
		c.index[1][0].table < 4 && c.index[1][0].delta[0] < 3 && c.index[1][0].delta[1] < 3 &&
		c.index[1][1].table < 4 && c.index[1][1].delta[0] < 3 && c.index[1][1].delta[1] < 3 &&
		c.level[0].table <= 1 && c.level[1].table <= 1
}

// writeFast 在六十四位局部写位寄存器上快速写入已校验块的游程、符号与幅值并累计编码表判别值
// 入参: f 局部写位寄存器, chroma 是否使用色度状态, start 起始扫描位置, values 非空已校验游程系数序列
func (c *jxrBlock) writeFast(f *jxrFastBits, chroma bool, start int, values []jxrRunValue) {
	group := 0
	if chroma {
		group = 1
	}
	indexTables := &c.index[group]
	acc, used, bytePos, buf := f.acc, f.used, f.bytePos, f.buf
	location, context := start, uint8(0)
	last := len(values) - 1
	for index, value := range values {
		next := uint8(0)
		if index < last {
			next = 1
			if values[index+1].run != 0 {
				next = 2
			}
		}
		sign64 := value.value >> 63
		magnitude := (value.value ^ sign64) - sign64
		sign := uint64(sign64 & 1)
		if index == 0 {
			symbol := next << 2
			if value.run == 0 {
				symbol |= 1
				context = next & 1
			}
			if magnitude > 1 {
				symbol |= 2
			}
			fv := &c.first[group]
			fc := jxrFirstWriteCode[fv.table][symbol]
			n := uint(fc.bits) + 1
			acc = acc<<n | uint64(fc.value)<<1 | sign
			used += n
			fv.discriminant[0] += jxrFirstDelta[fv.delta[0]][symbol]
			fv.discriminant[1] += jxrFirstDelta[fv.delta[1]][symbol]
			if magnitude > 1 {
				lv := &c.level[context]
				if magnitude < 18 {
					e := jxrAbsWriteTable[lv.table][magnitude]
					eb := uint(e.bits)
					acc = acc<<eb | uint64(e.value)
					used += eb
					lv.discriminant += int(e.delta)
				} else {
					f.acc, f.used, f.bytePos = acc, used, bytePos
					if f.used >= 32 {
						f.used -= 32
						binary.BigEndian.PutUint32(buf[f.bytePos:], uint32(f.acc>>f.used))
						f.bytePos += 4
						f.acc &= uint64(1)<<f.used - 1
					}
					lv.writeAbsoluteFast(f, magnitude)
					acc, used, bytePos = f.acc, f.used, f.bytePos
				}
			}
			if value.run != 0 {
				if rc := jxrRunCombinedCode[15-location][value.run]; rc.bits != 0 {
					rb := uint(rc.bits)
					acc = acc<<rb | uint64(rc.value)
					used += rb
				}
			}
			if used >= 32 {
				used -= 32
				binary.BigEndian.PutUint32(buf[bytePos:], uint32(acc>>used))
				bytePos += 4
				acc &= uint64(1)<<used - 1
			}
			location += int(value.run) + 1
		} else {
			if value.run != 0 {
				if rc := jxrRunCombinedCode[15-location][value.run]; rc.bits != 0 {
					rb := uint(rc.bits)
					acc = acc<<rb | uint64(rc.value)
					used += rb
				}
			}
			location += int(value.run) + 1
			symbol := next << 1
			if magnitude > 1 {
				symbol |= 1
			}
			if location < 15 {
				iv := &indexTables[context]
				ic := jxrIndexWriteCode[iv.table][symbol]
				n := uint(ic.bits) + 1
				acc = acc<<n | uint64(ic.value)<<1 | sign
				used += n
				iv.discriminant[0] += jxrIndexDelta[iv.delta[0]][symbol]
				iv.discriminant[1] += jxrIndexDelta[iv.delta[1]][symbol]
			} else if location == 15 {
				lc := jxrLastIndexWriteCode[symbol]
				n := uint(lc.bits) + 1
				acc = acc<<n | uint64(lc.value)<<1 | sign
				used += n
			} else {
				acc = acc<<2 | uint64(symbol&1)<<1 | sign
				used += 2
			}
			context &= next
			if magnitude > 1 {
				lv := &c.level[context]
				if magnitude < 18 {
					e := jxrAbsWriteTable[lv.table][magnitude]
					eb := uint(e.bits)
					acc = acc<<eb | uint64(e.value)
					used += eb
					lv.discriminant += int(e.delta)
				} else {
					f.acc, f.used, f.bytePos = acc, used, bytePos
					if f.used >= 32 {
						f.used -= 32
						binary.BigEndian.PutUint32(buf[f.bytePos:], uint32(f.acc>>f.used))
						f.bytePos += 4
						f.acc &= uint64(1)<<f.used - 1
					}
					lv.writeAbsoluteFast(f, magnitude)
					acc, used, bytePos = f.acc, f.used, f.bytePos
				}
			}
			if used >= 32 {
				used -= 32
				binary.BigEndian.PutUint32(buf[bytePos:], uint32(acc>>used))
				bytePos += 4
				acc &= uint64(1)<<used - 1
			}
		}
	}
	f.acc, f.used, f.bytePos = acc, used, bytePos
}

// write 写入非零系数的游程、符号及幅值，并累计自适应编码表状态
// 入参: b 位写入器, chroma 是否使用色度状态, start 起始扫描位置, values 非空游程系数序列
func (c *jxrBlock) write(b *jxrBitWriter, chroma bool, start int, values []jxrRunValue) {
	if b.err != nil {
		return
	}
	if !b.noCancel {
		if err := b.ctx.Err(); err != nil {
			b.err = err
			return
		}
	}
	if start < 1 || start > 15 || len(values) < 1 || len(values) > 16-start {
		b.err = fmt.Errorf("%w: JPEG XR output block size", ErrInvalid)
		return
	}
	location := start
	for _, value := range values {
		location += int(value.run) + 1
		if location > 16 || value.value == 0 {
			b.err = fmt.Errorf("%w: JPEG XR output block coefficient position", ErrInvalid)
			return
		}
		if value.value < jxrLongWordMin || value.value > jxrLongWordMax {
			b.err = fmt.Errorf("%w: JPEG XR 32-bit coefficient range", ErrInvalid)
			return
		}
		magnitude := value.value
		if magnitude < 0 {
			magnitude = -magnitude
		}
		if magnitude > 1<<30+1 {
			b.err = fmt.Errorf("%w: JPEG XR block absolute level escape range", ErrUnsupported)
			return
		}
	}
	group := 0
	if chroma {
		group = 1
	}
	indexTables := &c.index[group]
	location, context := start, uint8(0)
	for index, value := range values {
		next := uint8(0)
		if index+1 < len(values) {
			next = 1
			if values[index+1].run != 0 {
				next = 2
			}
		}
		magnitude := value.value
		if magnitude < 0 {
			magnitude = -magnitude
		}
		if index == 0 {
			symbol := next << 2
			if value.run == 0 {
				symbol |= 1
				context = next & 1
			}
			if magnitude > 1 {
				symbol |= 2
			}
			c.first[group].writeFirst(b, symbol)
			b.flag(value.value < 0)
			if magnitude > 1 {
				c.level[context].writeAbsolute(b, magnitude)
			}
			if value.run != 0 {
				writeJXRRun(b, 15-location, value.run)
			}
			location += int(value.run) + 1
		} else {
			if value.run != 0 {
				writeJXRRun(b, 15-location, value.run)
			}
			location += int(value.run) + 1
			symbol := next << 1
			if magnitude > 1 {
				symbol |= 1
			}
			if location < 15 {
				indexTables[context].writeIndex(b, symbol)
			} else if location == 15 {
				writeJXRVLC(b, &jxrLastIndexWriteCode, symbol)
			} else {
				b.flag(magnitude > 1)
			}
			context &= next
			b.flag(value.value < 0)
			if magnitude > 1 {
				c.level[context].writeAbsolute(b, magnitude)
			}
		}
		if b.err != nil {
			return
		}
	}
}
