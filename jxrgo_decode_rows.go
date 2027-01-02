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
	"fmt"
	"image"
	"io"
	"sync"
)

// jxrFullParallelMaxCoeffWork 限制整图系数并行路径的最大系数工作容量，超出后改走流式行带并行解码以控制峰值内存
const jxrFullParallelMaxCoeffWork = uint64(16 << 20)

// jxrSingleRow与jxrTripleRow保存只读单行和三行宏块端点切片，避免逐行切片堆逃逸
var (
	jxrSingleRow = [2]uint32{0, 1}
	jxrTripleRow = [2]uint32{0, 3}
)

// jxrSpatialRowsPool等变量复用高频行解码状态与工作区结构体
var (
	jxrSpatialRowsPool       sync.Pool
	jxrFrequencyRowsPool     sync.Pool
	jxrInverseRowsPool       sync.Pool
	jxrReconstructedRowsPool sync.Pool
	jxrUpsampleRowsPool      sync.Pool
	jxrTileRowsPool          sync.Pool
	jxrRegionRowOutputPool   sync.Pool
)

// RasterStripWriter 同步消费按编码宏块行产生的原生行带，region为完整显示位置，source为零起点只读临时图像
// 方向变换后行带可能为竖带或逆序，仅回调期间可读取source，不得修改、保留引用或重入当前Decoder（如需保留请显式Clone）
// 接收Context、显示位置及临时行带并返回消费者错误，返回非nil错误时立即中止且不回滚已消费行带
type RasterStripWriter func(ctx context.Context, region image.Rectangle, source *Raster) error

// jxrStripRowOutput 复用一条显示行带及其独立描述，将最终样本窗口投影给同步消费者
type jxrStripRowOutput struct {
	output     jxrRegionRowOutput
	write      RasterStripWriter
	cache      *Raster
	view       Raster
	compBuf    [8]ComponentInfo
	planeBuf   [8]imageComponents
	components []ComponentInfo
	planes     []imageComponents
	alpha      *jxrStripAlphaRows
}

// jxrStripAlphaRows 保留独立透明度的最终行游标，按主图可见坐标同步配对，不要求两流分块或裁剪边缘相同
type jxrStripAlphaRows struct {
	source *jxrStream
	rows   *jxrReconstructedRows
	state  *jxrCoefficientImage
	row    int
	number uint8
}

// jxrStripPlan 保存已完成网格校验的行带输出布局，不读取熵包
type jxrStripPlan struct {
	info Info
}

// jxrSpatialRows 持有单个空间包的连续熵状态和预测行，系数目标可在每行后复用
type jxrSpatialRows struct {
	bits       jxrBits
	quant      [2]jxrTileQuant
	quantBuf   [2][12]uint8
	quantList  [2][2][]uint8
	rows       [2]*jxrTileRow
	scratch    [2]*jxrDecodedMacro
	dc         [2]jxrDC
	lp         [2]jxrLP
	hp         [2]jxrHP
	channels   [2]int
	width      int
	height     int
	next       int
	trim       uint8
	decodeBand Band
	pooled     bool
}

// jxrFrequencyRows 持有各频带连续位位置、独立预测行及共享的当前行系数工作，不保留整块系数
type jxrFrequencyRows struct {
	bits      [4]jxrBits
	quant     [2]jxrTileQuant
	quantBuf  [2][12]uint8
	quantList [2][2][]uint8
	rows      [3][2]*jxrTileRow
	scratch   [2]*jxrDecodedMacro
	dc        [2]jxrDC
	lp        [2]jxrLP
	hp        [2]jxrHP
	channels  [2]int
	bands     [2]uint8
	width     int
	height    int
	next      int
	count     int
	trim      uint8
	flexValid bool
	pooled    bool
}

// jxrReconstructedRow 定义只读消费已完成两级逆变换及重叠滤波宏块行的回调函数类型
type jxrReconstructedRow func(ctx context.Context, h *jxrHeader, views []jxrComponentView, alpha *jxrComponentView, row int) error

// jxrReconstructedRows 以固定邻行状态按需交出最终样本行，允许不同裁剪及分块的主流与透明度流同步推进
type jxrReconstructedRows struct {
	reader   jxrCoefficientRows
	raw      jxrCoefficientImage
	pipeline *jxrInverseRows
	views    [17]jxrComponentView
	height   int
	read     int
	nextRow  int
	workers  int
	flushed  bool
	pooled   bool
}

// jxrInverseRows 保留首级系数、二级样本及独立工作窗口各三行，避免后滤波覆盖下一行所需的原始邻域
type jxrInverseRows struct {
	header  jxrHeader
	raw     jxrCoefficientImage
	samples jxrCoefficientImage
	work    jxrCoefficientImage
	width   int
	height  int
	workers int
	rowEnds [2]uint32
	pooled  bool
}

// jxrTileRows 按原分块行组合各列独立熵状态，少列复用固定描述容量，完整网格仅按当前列数分配
type jxrTileRows struct {
	source    jxrStream
	data      []byte
	readers   []jxrCoefficientRows
	storage   [5]jxrCoefficientRows
	width     int
	height    int
	next      int
	tileRow   int
	activeRow int
	workers   int
	pooled    bool
}

// jxrUpsampleRows 保存最多三行已完成后滤波的原生样本，垂直插值不会读取仍待后滤波的邻行
type jxrUpsampleRows struct {
	image  jxrCoefficientImage
	rows   [2]uint32
	width  int
	height int
	count  int
	pooled bool
}

// jxrSampleRowOutput 以具体目标描述分派最终样本，避免接口调用使每行临时分量视图逃逸到堆
type jxrSampleRowOutput struct {
	region  *jxrRegionRowOutput
	strip   *jxrStripRowOutput
	display *jxrDisplayStreamOutput
}

// jxrBandRowEmitFunc 消费多宏块行并行窗口产出的单宏块行样本视图及可选透明度视图
type jxrBandRowEmitFunc func(runCtx context.Context, h *jxrHeader, views []jxrComponentView, alpha *jxrComponentView, macroY, rowWorkers int) error

// jxrSoftBandState 持有单股码流软瓦片与重叠流式行带并发解码的接缝与读行状态
type jxrSoftBandState struct {
	stream            jxrStream
	data              []byte
	frame             jxrStream
	rowHeader         jxrHeader
	rawBand           jxrCoefficientImage
	rawAlt            jxrCoefficientImage
	sampleBand        jxrCoefficientImage
	seamSampleTop     [2][]int32
	seamSampleTopPool [2]*jxrInt32Buf
	seamSampleNext    [2][]int32
	seamSampleNextP   [2]*jxrInt32Buf
	seamLowTop        [2][]int32
	seamLowTopPool    [2]*jxrInt32Buf
	seamLowNext       [2][]int32
	seamLowNextPool   [2]*jxrInt32Buf
	readers           []jxrCoefficientRows
	baseCtx           context.Context
	prefetchDone      chan struct{}
	prefetchErr       error
	prefetchCancel    context.CancelFunc
	prefetchWG        sync.WaitGroup
	prefetchOn        bool
	prefetchActive    bool
	width             int
	height            int
	bandRows          int
	rawCap            int
	tileCols          int
	tileRows          int
	activeTileRow     int
	tileRow           int
	nextRead          int
	emittedLow        int
	emittedSample     int
	maxWorkers        int
	rowEnds           [2]uint32
}

// jxrSaveSampleBottom2 紧凑保存单宏块行底部的两行重建样本，用于跨行带重叠滤波的接缝衔接
// 入参: seam 接缝存储切片, srcRow 单宏块行样本切片, width 宏块列数, channels 分量数, color 内部颜色格式
func jxrSaveSampleBottom2(seam, srcRow []int32, width, channels int, color uint8) {
	mbStride := channels * 256
	seamStride := channels * 32
	for mb := range width {
		srcBase := mb * mbStride
		dstBase := mb * seamStride
		for ch := range channels {
			sb := srcBase + ch*256
			db := dstBase + ch*32
			if ch != 0 && color == 1 {
				copy(seam[db:db+8], srcRow[sb+40:sb+48])
				copy(seam[db+8:db+16], srcRow[sb+56:sb+64])
			} else if ch != 0 && color == 2 {
				copy(seam[db:db+8], srcRow[sb+104:sb+112])
				copy(seam[db+8:db+16], srcRow[sb+120:sb+128])
			} else {
				copy(seam[db:db+8], srcRow[sb+200:sb+208])
				copy(seam[db+8:db+16], srcRow[sb+216:sb+224])
				copy(seam[db+16:db+24], srcRow[sb+232:sb+240])
				copy(seam[db+24:db+32], srcRow[sb+248:sb+256])
			}
		}
	}
}

// jxrRestoreSampleBottom2 将紧凑保存的两行样本接缝还原至下一行带槽零对应底部位置
// 入参: dstRow 目标单宏块行样本切片, seam 接缝存储切片, width 宏块列数, channels 分量数, color 内部颜色格式
func jxrRestoreSampleBottom2(dstRow, seam []int32, width, channels int, color uint8) {
	mbStride := channels * 256
	seamStride := channels * 32
	for mb := range width {
		dstBase := mb * mbStride
		srcBase := mb * seamStride
		for ch := range channels {
			db := dstBase + ch*256
			sb := srcBase + ch*32
			if ch != 0 && color == 1 {
				copy(dstRow[db+40:db+48], seam[sb:sb+8])
				copy(dstRow[db+56:db+64], seam[sb+8:sb+16])
			} else if ch != 0 && color == 2 {
				copy(dstRow[db+104:db+112], seam[sb:sb+8])
				copy(dstRow[db+120:db+128], seam[sb+8:sb+16])
			} else {
				copy(dstRow[db+200:db+208], seam[sb:sb+8])
				copy(dstRow[db+216:db+224], seam[sb+8:sb+16])
				copy(dstRow[db+232:db+240], seam[sb+16:sb+24])
				copy(dstRow[db+248:db+256], seam[sb+24:sb+32])
			}
		}
	}
}

// jxrSaveLowBottom2 紧凑保存单宏块行底部的两行低通系数（子采样色度一行），用于一级重叠接缝衔接
// 入参: seam 接缝存储切片, srcRow 单宏块行低通切片, width 宏块列数, channels 分量数, color 内部颜色格式
func jxrSaveLowBottom2(seam, srcRow []int32, width, channels int, color uint8) {
	mbStride := channels * 16
	seamStride := channels * 8
	for mb := range width {
		srcBase := mb * mbStride
		dstBase := mb * seamStride
		for ch := range channels {
			sb := srcBase + ch*16
			db := dstBase + ch*8
			if ch != 0 && color == 1 {
				seam[db], seam[db+1] = srcRow[sb+2], srcRow[sb+3]
			} else if ch != 0 && color == 2 {
				seam[db], seam[db+1] = srcRow[sb+6], srcRow[sb+7]
			} else {
				copy(seam[db:db+8], srcRow[sb+8:sb+16])
			}
		}
	}
}

// jxrRestoreLowBottom2 将紧凑保存的低通接缝还原至下一行带槽零对应底部位置
// 入参: dstRow 目标单宏块行低通切片, seam 接缝存储切片, width 宏块列数, channels 分量数, color 内部颜色格式
func jxrRestoreLowBottom2(dstRow, seam []int32, width, channels int, color uint8) {
	mbStride := channels * 16
	seamStride := channels * 8
	for mb := range width {
		dstBase := mb * mbStride
		srcBase := mb * seamStride
		for ch := range channels {
			db := dstBase + ch*16
			sb := srcBase + ch*8
			if ch != 0 && color == 1 {
				dstRow[db+2], dstRow[db+3] = seam[sb], seam[sb+1]
			} else if ch != 0 && color == 2 {
				dstRow[db+6], dstRow[db+7] = seam[sb], seam[sb+1]
			} else {
				copy(dstRow[db+8:db+16], seam[sb:sb+8])
			}
		}
	}
}

// jxrSaveSampleTop2 紧凑保存单宏块行顶部的两行未滤波样本，供跨批原地搬移后还原被跨缝滤波改写的顶部边缘
// 入参: seam 接缝存储切片, srcRow 单宏块行样本切片, width 宏块列数, channels 分量数, color 内部颜色格式
func jxrSaveSampleTop2(seam, srcRow []int32, width, channels int, color uint8) {
	mbStride := channels * 256
	seamStride := channels * 32
	for mb := range width {
		srcBase := mb * mbStride
		dstBase := mb * seamStride
		for ch := range channels {
			sb := srcBase + ch*256
			db := dstBase + ch*32
			if ch != 0 && (color == 1 || color == 2) {
				copy(seam[db:db+8], srcRow[sb:sb+8])
				copy(seam[db+8:db+16], srcRow[sb+16:sb+24])
			} else {
				copy(seam[db:db+8], srcRow[sb:sb+8])
				copy(seam[db+8:db+16], srcRow[sb+16:sb+24])
				copy(seam[db+16:db+24], srcRow[sb+32:sb+40])
				copy(seam[db+24:db+32], srcRow[sb+48:sb+56])
			}
		}
	}
}

// jxrRestoreSampleTop2 将紧凑保存的顶部两行未滤波样本还原至目标宏块行顶部对应位置
// 入参: dstRow 目标单宏块行样本切片, seam 接缝存储切片, width 宏块列数, channels 分量数, color 内部颜色格式
func jxrRestoreSampleTop2(dstRow, seam []int32, width, channels int, color uint8) {
	mbStride := channels * 256
	seamStride := channels * 32
	for mb := range width {
		dstBase := mb * mbStride
		srcBase := mb * seamStride
		for ch := range channels {
			db := dstBase + ch*256
			sb := srcBase + ch*32
			if ch != 0 && (color == 1 || color == 2) {
				copy(dstRow[db:db+8], seam[sb:sb+8])
				copy(dstRow[db+16:db+24], seam[sb+8:sb+16])
			} else {
				copy(dstRow[db:db+8], seam[sb:sb+8])
				copy(dstRow[db+16:db+24], seam[sb+8:sb+16])
				copy(dstRow[db+32:db+40], seam[sb+16:sb+24])
				copy(dstRow[db+48:db+56], seam[sb+24:sb+32])
			}
		}
	}
}

// jxrSaveLowTop2 紧凑保存单宏块行顶部的两行未滤波低通系数（子采样色度一行），供跨批原地搬移后还原顶部边缘
// 入参: seam 接缝存储切片, srcRow 单宏块行低通切片, width 宏块列数, channels 分量数, color 内部颜色格式
func jxrSaveLowTop2(seam, srcRow []int32, width, channels int, color uint8) {
	mbStride := channels * 16
	seamStride := channels * 8
	for mb := range width {
		srcBase := mb * mbStride
		dstBase := mb * seamStride
		for ch := range channels {
			sb := srcBase + ch*16
			db := dstBase + ch*8
			if ch != 0 && (color == 1 || color == 2) {
				seam[db], seam[db+1] = srcRow[sb], srcRow[sb+1]
			} else {
				copy(seam[db:db+8], srcRow[sb:sb+8])
			}
		}
	}
}

// jxrRestoreLowTop2 将紧凑保存的顶部未滤波低通接缝还原至目标宏块行顶部对应位置
// 入参: dstRow 目标单宏块行低通切片, seam 接缝存储切片, width 宏块列数, channels 分量数, color 内部颜色格式
func jxrRestoreLowTop2(dstRow, seam []int32, width, channels int, color uint8) {
	mbStride := channels * 16
	seamStride := channels * 8
	for mb := range width {
		dstBase := mb * mbStride
		srcBase := mb * seamStride
		for ch := range channels {
			db := dstBase + ch*16
			sb := srcBase + ch*8
			if ch != 0 && (color == 1 || color == 2) {
				dstRow[db], dstRow[db+1] = seam[sb], seam[sb+1]
			} else {
				copy(dstRow[db:db+8], seam[sb:sb+8])
			}
		}
	}
}

// jxrBindReaderContext 为池化列读取器绑定或解除并发子Context，防止跨Goroutine共享同一随机窗Context
// 入参: reader 单列熵读取器, ctx 并发Context，结束时传nil
func jxrBindReaderContext(reader jxrCoefficientRows, ctx context.Context) {
	switch r := reader.(type) {
	case *jxrSpatialRows:
		if r.bits.input != nil {
			r.bits.input.ctx = ctx
		}
	case *jxrFrequencyRows:
		for band := range r.count {
			if r.bits[band].input != nil {
				r.bits[band].input.ctx = ctx
			}
		}
	}
}

// copyJXRDecodedStrip 按显示方向及各分量网格复制借用行带，不保留临时样本引用
// 入参: ctx Context, target 独占完整图像, region 行带显示区域, strip 临时平面样本
// 返回: error 取消错误
func copyJXRDecodedStrip(ctx context.Context, target *Raster, region image.Rectangle, strip *Raster) error {
	for index, info := range target.info.Components {
		source, destination := &strip.planes[index], &target.planes[index]
		x, y := region.Min.X/int(info.XStep), region.Min.Y/int(info.YStep)
		width, height := source.bounds.Dx(), source.bounds.Dy()
		stride := destination.bounds.Dx()
		for row := range height {
			for column := 0; column < width; {
				if err := ctx.Err(); err != nil {
					return err
				}
				count := min(16384, width-column)
				from, to := row*width+column, (row+y)*stride+x+column
				if source.words != nil {
					copy(destination.words[to:to+count], source.words[from:from+count])
				} else {
					copy(destination.values[to:to+count], source.values[from:from+count])
				}
				column += count
			}
		}
	}
	return ctx.Err()
}

// releaseJXRRowReader 归还已知具体行读取器持有的全部池化工作区与预测行缓冲
// 入参: reader 连续宏块行读取器
func releaseJXRRowReader(reader jxrCoefficientRows) {
	switch r := reader.(type) {
	case *jxrSpatialRows:
		r.release()
	case *jxrFrequencyRows:
		r.release()
	case *jxrTileRows:
		r.release()
	}
}

// newJXRStreamRows 根据完整流几何选择单块或跨块熵状态，单块构造会读取有效初始包头
// 入参: ctx Context, data 可选完整流切片, s 已校验码流
// 返回: jxrCoefficientRows 连续状态, error 结构或取消错误
func newJXRStreamRows(ctx context.Context, data []byte, s *jxrStream) (jxrCoefficientRows, error) {
	if len(s.header.columns) != 2 || len(s.header.rows) != 2 {
		return newJXRTileRows(ctx, data, s)
	}
	if s.header.frequency {
		return newJXRFrequencyRows(ctx, data, s, 0)
	}
	return newJXRSpatialRows(ctx, data, s, 0)
}

// jxrSpatialRowWork 计算单块一行系数、连续熵状态及独立预测行的容量，不随块高增长
// 入参: s 已校验空间流, tile 分块序号
// 返回: uint64 需要的工作字节数，无效几何返回最大值
func jxrSpatialRowWork(s *jxrStream, tile int) uint64 {
	columns, rows := len(s.header.columns)-1, len(s.header.rows)-1
	if s.header.frequency || columns < 1 || rows < 1 || tile < 0 || tile >= columns*rows {
		return ^uint64(0)
	}
	x := tile % columns
	width := s.header.columns[x+1] - s.header.columns[x]
	local := *s
	local.header.columns, local.header.rows = []uint32{0, width}, []uint32{0, 1}
	return local.coefficientWork()
}

// newJXRSpatialRows 建立空间包的连续读取状态，不分配整块系数
// 入参: ctx Context, data 码流字节视图, s 已校验空间流, tile 分块序号
// 返回: *jxrSpatialRows 有状态行读取器, error 参数、数据或取消错误
func newJXRSpatialRows(ctx context.Context, data []byte, s *jxrStream, tile int) (*jxrSpatialRows, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if tile >= len(s.packets) {
		return nil, fmt.Errorf("%w: JPEG XR spatial row packet", ErrInvalid)
	}
	columns := len(s.header.columns) - 1
	x, y := tile%columns, tile/columns
	var r *jxrSpatialRows
	if cached := jxrSpatialRowsPool.Get(); cached != nil {
		r = cached.(*jxrSpatialRows)
	} else {
		r = &jxrSpatialRows{}
	}
	r.bits = jxrPacketReader(data, s, tile)
	r.rows = [2]*jxrTileRow{}
	r.scratch = [2]*jxrDecodedMacro{}
	r.channels = [2]int{}
	r.width = int(s.header.columns[x+1] - s.header.columns[x])
	r.height = int(s.header.rows[y+1] - s.header.rows[y])
	r.next = 0
	r.trim = 0
	r.decodeBand = s.decodeBand
	r.pooled = true
	r.quant[0].initWithStorage(&s.primary, r.quantBuf[0][:], r.quantList[0][:])
	if s.alpha != nil {
		r.quant[1].initWithStorage(s.alpha, r.quantBuf[1][:], r.quantList[1][:])
	} else {
		r.quant[1] = jxrTileQuant{}
	}
	packet, err := readJXRPacket(&r.bits, s, -1, &r.quant)
	if err != nil {
		r.release()
		return nil, err
	}
	r.trim = packet.trim
	for i, p := range [2]*jxrPlane{&s.primary, s.alpha} {
		if p == nil {
			continue
		}
		r.channels[i] = p.channels
		r.rows[i], err = getJXRTileRow(ctx, r.width, p.channels)
		if err != nil {
			r.release()
			return nil, err
		}
		r.scratch[i], err = getJXRDecodedMacro(ctx, p.channels)
		if err != nil {
			r.release()
			return nil, err
		}
		r.dc[i], r.lp[i], r.hp[i] = newJXRDC(), newJXRLP(), newJXRHP()
	}
	return r, nil
}

// jxrFrequencyRowWork 计算单行系数及有效解码预测频带的总工作，不随分块高度增长
// 入参: s 已校验频率流, tile 分块序号
// 返回: uint64 总工作字节数，无效布局或溢出返回最大值
func jxrFrequencyRowWork(s *jxrStream, tile int) uint64 {
	if !s.header.frequency || s.primary.bands > 3 || s.decodeBand > BandDC {
		return ^uint64(0)
	}
	local := *s
	local.header.frequency = false
	work := jxrSpatialRowWork(&local, tile)
	if work == ^uint64(0) {
		return work
	}
	count := min(4-int(s.primary.bands), 4-int(s.decodeBand))
	column := tile % (len(s.header.columns) - 1)
	width := uint64(s.header.columns[column+1] - s.header.columns[column])
	for _, p := range [2]*jxrPlane{&s.primary, s.alpha} {
		if p == nil {
			continue
		}
		if p.bands > 3 {
			return ^uint64(0)
		}
		row := jxrPredictionRowWork(width, p.channels)
		for extra := 1; extra < min(3, min(count, 4-int(p.bands))); extra++ {
			if row > ^uint64(0)-work {
				return ^uint64(0)
			}
			work += row
		}
	}
	return work
}

// newJXRFrequencyRows 建立独立频带状态，按DC到精细位的顺序解析量化复用关系
// 入参: ctx Context, data 码流字节视图, s 已校验频率流, tile 分块序号
// 返回: *jxrFrequencyRows 连续行状态, error 数据或取消错误
func newJXRFrequencyRows(ctx context.Context, data []byte, s *jxrStream, tile int) (*jxrFrequencyRows, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	streamCount := 4 - int(s.primary.bands)
	if tile >= len(s.packets)/streamCount {
		return nil, fmt.Errorf("%w: JPEG XR frequency row packet", ErrInvalid)
	}
	count := min(streamCount, 4-int(s.decodeBand))
	columns := len(s.header.columns) - 1
	x, y := tile%columns, tile/columns
	var r *jxrFrequencyRows
	if cached := jxrFrequencyRowsPool.Get(); cached != nil {
		r = cached.(*jxrFrequencyRows)
	} else {
		r = &jxrFrequencyRows{}
	}
	r.bits = [4]jxrBits{}
	r.rows = [3][2]*jxrTileRow{}
	r.scratch = [2]*jxrDecodedMacro{}
	r.channels = [2]int{}
	r.bands = [2]uint8{}
	r.width = int(s.header.columns[x+1] - s.header.columns[x])
	r.height = int(s.header.rows[y+1] - s.header.rows[y])
	r.next = 0
	r.count = count
	r.trim = 0
	r.flexValid = false
	r.pooled = true
	r.quant[0].initWithStorage(&s.primary, r.quantBuf[0][:], r.quantList[0][:])
	if s.alpha != nil {
		r.quant[1].initWithStorage(s.alpha, r.quantBuf[1][:], r.quantList[1][:])
	} else {
		r.quant[1] = jxrTileQuant{}
	}
	for band := range count {
		if err := ctx.Err(); err != nil {
			r.release()
			return nil, err
		}
		packetIndex := tile*streamCount + band
		if band == 3 && jxrEmptyFlexPacket(s, data, packetIndex) {
			r.trim = 15
			continue
		}
		r.bits[band] = jxrPacketReader(data, s, packetIndex)
		if s.input != nil {
			r.bits[band].input = &jxrReaderAt{source: s.input.source, ctx: ctx, base: s.input.base, size: s.input.size}
		}
		packet, err := readJXRPacket(&r.bits[band], s, band, &r.quant)
		if err != nil {
			r.release()
			return nil, err
		}
		if band == 3 {
			r.trim, r.flexValid = packet.trim, packet.valid
			if !packet.valid {
				r.trim = 15
			}
		}
	}
	for i, p := range [2]*jxrPlane{&s.primary, s.alpha} {
		if p == nil {
			continue
		}
		r.channels[i] = p.channels
		r.bands[i] = p.bands
		for band := range min(3, min(count, 4-int(p.bands))) {
			var err error
			r.rows[band][i], err = getJXRTileRow(ctx, r.width, p.channels)
			if err != nil {
				r.release()
				return nil, err
			}
		}
		var err error
		r.scratch[i], err = getJXRDecodedMacro(ctx, p.channels)
		if err != nil {
			r.release()
			return nil, err
		}
		r.dc[i], r.lp[i], r.hp[i] = newJXRDC(), newJXRLP(), newJXRHP()
	}
	if err := ctx.Err(); err != nil {
		r.release()
		return nil, err
	}
	return r, nil
}

// walkJXRReconstructedRows 从连续熵状态单遍恢复最终原生行，不构造整幅样本图或进行色度上采样
// 入参: ctx Context, s 原始分块几何, reader 连续熵读取器, emit 同步行消费者
// 返回: error 数据、数值、取消或消费者错误，已消费行不回滚
func walkJXRReconstructedRows(ctx context.Context, s *jxrStream, reader jxrCoefficientRows, emit jxrReconstructedRow) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if reader == nil || emit == nil {
		return fmt.Errorf("%w: JPEG XR reconstructed row consumer", ErrInvalid)
	}
	rows, err := newJXRReconstructedRows(ctx, s, reader)
	if err != nil {
		return err
	}
	defer rows.release()
	for rows.nextRow < rows.height {
		row, macroY, err := rows.next(ctx)
		if err != nil {
			return err
		}
		views := row.primary.componentViewsStorage(&row.header, true, rows.views[:16:16])
		var alpha *jxrComponentView
		if row.alpha != nil {
			alphaViews := row.alpha.componentViewsStorage(&row.header, true, rows.views[16:17:17])
			alpha = &alphaViews[0]
		}
		if err := emit(ctx, &row.header, views, alpha, macroY); err != nil {
			return err
		}
	}
	return ctx.Err()
}

// newJXRReconstructedRows 创建固定重建窗口，不提前读取任何包
// 入参: ctx Context, s 原始几何及平面, reader 连续熵状态
// 返回: *jxrReconstructedRows 按需行状态, error 参数或取消错误
func newJXRReconstructedRows(ctx context.Context, s *jxrStream, reader jxrCoefficientRows) (*jxrReconstructedRows, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if reader == nil {
		return nil, fmt.Errorf("%w: JPEG XR reconstructed row reader", ErrInvalid)
	}
	frame := jxrRowReconstructionStream(s)
	var r *jxrReconstructedRows
	if cached := jxrReconstructedRowsPool.Get(); cached != nil {
		r = cached.(*jxrReconstructedRows)
	} else {
		r = &jxrReconstructedRows{}
	}
	*r = jxrReconstructedRows{reader: reader, height: int(frame.header.rows[1]), pooled: true}
	if s.header.overlap != 0 {
		pipeline, err := newJXRInverseRows(ctx, &frame)
		if err != nil {
			r.release()
			return nil, err
		}
		pipeline.header = s.header
		r.pipeline = pipeline
	} else {
		h := frame.header
		h.height, h.top, h.bottom, h.rows = 16, 0, 0, jxrSingleRow[:]
		r.raw = jxrCoefficientImage{header: h, primary: newPooledJXRCoefficients(&s.primary, int(h.columns[1]), h.longWord)}
		if s.alpha != nil {
			alpha := newPooledJXRCoefficients(s.alpha, int(h.columns[1]), h.longWord)
			r.raw.alpha = &alpha
		}
	}
	if err := ctx.Err(); err != nil {
		r.release()
		return nil, err
	}
	return r, nil
}

// jxrInverseRowWork 计入连续熵状态和九行系数容量，工作量不随分块高度增长
// 入参: s 单分块码流
// 返回: uint64 工作字节数，无效布局或溢出返回最大值
func jxrInverseRowWork(s *jxrStream) uint64 {
	base := jxrSpatialRowWork(s, 0)
	if s.header.frequency {
		base = jxrFrequencyRowWork(s, 0)
	}
	if len(s.header.columns) != 2 || len(s.header.rows) != 2 || s.primary.channels < 1 {
		return ^uint64(0)
	}
	channels, planes := uint64(s.primary.channels), uint64(1)
	if s.alpha != nil {
		if s.alpha.channels < 1 {
			return ^uint64(0)
		}
		channels += uint64(s.alpha.channels)
		planes++
	}
	stride := channels*272*4 + planes*6
	extra := uint64(s.header.columns[1]) * stride * 8
	if extra > ^uint64(0)-base {
		return ^uint64(0)
	}
	return base + extra
}

// newJXRInverseRows 建立独立系数及样本环，色度低通及样本按各自网格处理
// 入参: ctx Context, s 单分块码流
// 返回: *jxrInverseRows 行重建状态, error 布局或取消错误
func newJXRInverseRows(ctx context.Context, s *jxrStream) (*jxrInverseRows, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if s.header.overlap < 1 || s.header.overlap > 2 {
		return nil, fmt.Errorf("%w: JPEG XR inverse row overlap format", ErrUnsupported)
	}
	var r *jxrInverseRows
	if cached := jxrInverseRowsPool.Get(); cached != nil {
		r = cached.(*jxrInverseRows)
	} else {
		r = &jxrInverseRows{}
	}
	*r = jxrInverseRows{header: s.header, width: int(s.header.columns[1]), height: int(s.header.rows[1]), pooled: true}
	h := s.header
	h.height, h.top, h.bottom, h.rows = 48, 0, 0, jxrTripleRow[:]
	for _, buffer := range []*jxrCoefficientImage{&r.raw, &r.samples, &r.work} {
		if err := ctx.Err(); err != nil {
			r.release()
			return nil, err
		}
		buffer.header = h
		buffer.primary = newPooledJXRCoefficients(&s.primary, r.width*3, h.longWord)
		if buffer == &r.raw {
			buffer.primary.enableHighDirty()
		}
		if s.alpha != nil {
			alpha := newPooledJXRCoefficients(s.alpha, r.width*3, h.longWord)
			if buffer == &r.raw {
				alpha.enableHighDirty()
			}
			buffer.alpha = &alpha
		}
	}
	if err := ctx.Err(); err != nil {
		r.release()
		return nil, err
	}
	return r, nil
}

// jxrCoefficientRow 建立已分配系数的连续行视图，变换只触及该行而不改相邻预测缓存
// 入参: source 系数缓冲, first 首宏块, count 连续宏块数
// 返回: jxrCoefficients 共享存储的行视图
func jxrCoefficientRow(source *jxrCoefficients, first, count int) jxrCoefficients {
	row := *source
	row.lowPool, row.highPool, row.infoPool, row.highDirtyPool = nil, nil, nil, nil
	low, high := source.plane.channels*16, source.plane.channels*256
	if len(source.low) != 0 {
		row.low = source.low[first*low : (first+count)*low]
	}
	if len(source.high) != 0 {
		row.high = source.high[first*high : (first+count)*high]
	}
	if len(source.info) != 0 {
		row.info = source.info[first : first+count]
	}
	if len(source.highDirty) != 0 {
		row.highDirty = source.highDirty[first*source.plane.channels : (first+count)*source.plane.channels]
	}
	return row
}

// jxrInverseBothParallel 在无重叠大行宽路径上并发执行两级逆变换，独立成函数避免单核路径逃逸
// 入参: ctx Context, plane 系数平面, h 局部头, total 宏块总数, maxWorkers 并发上限
// 返回: error 数值范围或取消错误
func jxrInverseBothParallel(ctx context.Context, plane *jxrCoefficients, h *jxrHeader, total, maxWorkers int) error {
	workers, chunk, tasks := jxrMacroChunkPlan(total, 16, maxWorkers)
	if workers <= 1 {
		if err := plane.inverseFirstRange(ctx, h, 0, total); err != nil {
			return err
		}
		return plane.inverseSecondRange(ctx, h, 0, total)
	}
	return runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
		start := task * chunk
		end := min(start+chunk, total)
		if err := plane.inverseFirstRange(runCtx, h, start, end); err != nil {
			return err
		}
		return plane.inverseSecondRange(runCtx, h, start, end)
	})
}

// jxrInverseFirstParallel 在大行宽路径上并发执行首级逆变换，独立成函数避免单核路径结构逃逸
// 入参: ctx Context, view 系数行视图, h 局部头, total 宏块总数, maxWorkers 并发上限
// 返回: error 数值范围或取消错误
func jxrInverseFirstParallel(ctx context.Context, view jxrCoefficients, h jxrHeader, total, maxWorkers int) error {
	workers, chunk, tasks := jxrMacroChunkPlan(total, 16, maxWorkers)
	if workers <= 1 {
		return view.inverseFirstRange(ctx, &h, 0, total)
	}
	return runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
		start := task * chunk
		return view.inverseFirstRange(runCtx, &h, start, min(start+chunk, total))
	})
}

// jxrInverseSecondIntoParallel 在大行宽路径上并发执行二级逆变换并写入目标样本行，独立成函数避免单核路径结构逃逸
// 入参: ctx Context, view 系数行视图, h 局部头, total 宏块总数, dstHigh 目标样本行切片, maxWorkers 并发上限
// 返回: error 数值范围或取消错误
func jxrInverseSecondIntoParallel(ctx context.Context, view jxrCoefficients, h jxrHeader, total int, dstHigh []int32, maxWorkers int) error {
	workers, chunk, tasks := jxrMacroChunkPlan(total, 16, maxWorkers)
	if workers <= 1 {
		return view.inverseSecondRangeInto(ctx, &h, 0, total, dstHigh)
	}
	return runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
		start := task * chunk
		return view.inverseSecondRangeInto(runCtx, &h, start, min(start+chunk, total), dstHigh)
	})
}

// jxrCopySampleNeighborRow 仅拷贝相邻宏块行跨越边界所需的两行重建样本（上邻行末两行或下邻行首两行）
// 入参: dst, src 单宏块行样本缓冲, width 宏块列数, channels 分量数, color 内部颜色格式, above 是否为上方邻行
func jxrCopySampleNeighborRow(dst, src []int32, width, channels int, color uint8, above bool) {
	mbStride := channels * 256
	for mb := range width {
		base := mb * mbStride
		for ch := range channels {
			chBase := base + ch*256
			if ch != 0 && color == 1 {
				if above {
					copy(dst[chBase+40:chBase+48], src[chBase+40:chBase+48])
					copy(dst[chBase+56:chBase+64], src[chBase+56:chBase+64])
				} else {
					copy(dst[chBase:chBase+8], src[chBase:chBase+8])
					copy(dst[chBase+16:chBase+24], src[chBase+16:chBase+24])
				}
			} else if ch != 0 && color == 2 {
				if above {
					copy(dst[chBase+104:chBase+112], src[chBase+104:chBase+112])
					copy(dst[chBase+120:chBase+128], src[chBase+120:chBase+128])
				} else {
					copy(dst[chBase:chBase+8], src[chBase:chBase+8])
					copy(dst[chBase+16:chBase+24], src[chBase+16:chBase+24])
				}
			} else if above {
				copy(dst[chBase+200:chBase+208], src[chBase+200:chBase+208])
				copy(dst[chBase+216:chBase+224], src[chBase+216:chBase+224])
				copy(dst[chBase+232:chBase+240], src[chBase+232:chBase+240])
				copy(dst[chBase+248:chBase+256], src[chBase+248:chBase+256])
			} else {
				copy(dst[chBase:chBase+8], src[chBase:chBase+8])
				copy(dst[chBase+16:chBase+24], src[chBase+16:chBase+24])
				copy(dst[chBase+32:chBase+40], src[chBase+32:chBase+40])
				copy(dst[chBase+48:chBase+56], src[chBase+48:chBase+56])
			}
		}
	}
}

// jxrCopyLowNeighborRow 仅拷贝相邻宏块行跨越低通重叠边界所需的两行（子采样色度一行）低通系数
// 入参: dst, src 单宏块行低通缓冲, width 宏块列数, channels 分量数, color 内部颜色格式, above 是否为上方邻行
func jxrCopyLowNeighborRow(dst, src []int32, width, channels int, color uint8, above bool) {
	mbStride := channels * 16
	for mb := range width {
		base := mb * mbStride
		for ch := range channels {
			chBase := base + ch*16
			if ch != 0 && color == 1 {
				if above {
					dst[chBase+2], dst[chBase+3] = src[chBase+2], src[chBase+3]
				} else {
					dst[chBase], dst[chBase+1] = src[chBase], src[chBase+1]
				}
			} else if ch != 0 && color == 2 {
				if above {
					dst[chBase+6], dst[chBase+7] = src[chBase+6], src[chBase+7]
				} else {
					dst[chBase], dst[chBase+1] = src[chBase], src[chBase+1]
				}
			} else if above {
				copy(dst[chBase+8:chBase+16], src[chBase+8:chBase+16])
			} else {
				copy(dst[chBase:chBase+8], src[chBase:chBase+8])
			}
		}
	}
}

// jxrNeighborhoodRowWork 计算当前分块行各列熵状态、合计一行系数和目录描述，不按分块行累积熵缓存
// 入参: s 至多五乘五分块的局部码流
// 返回: uint64 行工作字节数，无效几何或溢出返回最大值
func jxrNeighborhoodRowWork(s *jxrStream) uint64 {
	columns, rows := len(s.header.columns)-1, len(s.header.rows)-1
	if columns < 1 || columns > 5 || rows < 1 || rows > 5 {
		return ^uint64(0)
	}
	return jxrTileRowsWork(s)
}

// jxrTileRowsWork 计算当前分块整行的独立熵容量，不按分块行累计已结束状态
// 入参: s 已校验的完整或局部码流
// 返回: uint64 描述及熵状态容量，无效几何或溢出返回最大值
func jxrTileRowsWork(s *jxrStream) uint64 {
	columns, rows := len(s.header.columns)-1, len(s.header.rows)-1
	if columns < 1 || columns > 4096 || rows < 1 || rows > 4096 {
		return ^uint64(0)
	}
	if columns == 1 {
		amount := jxrSpatialRowWork(s, 0)
		if s.header.frequency {
			amount = jxrFrequencyRowWork(s, 0)
		}
		if amount > ^uint64(0)-1024 {
			return ^uint64(0)
		}
		return amount + 1024
	}
	if s.primary.channels < 1 || s.primary.bands > 3 || s.decodeBand > BandDC {
		return ^uint64(0)
	}
	channels, planes := uint64(s.primary.channels), uint64(1)
	quant := s.primary.quantWork()
	if s.alpha != nil {
		if s.alpha.channels < 1 || s.alpha.bands > 3 {
			return ^uint64(0)
		}
		channels += uint64(s.alpha.channels)
		planes++
		quant += s.alpha.quantWork()
	}
	quant += channels*(33+137) + planes*128
	totalWidth := uint64(s.header.columns[columns])
	stride := channels*272*4 + planes*6
	if totalWidth == 0 || stride == 0 || totalWidth > ^uint64(0)/stride {
		return ^uint64(0)
	}
	work := totalWidth * stride
	headerExtra := uint64(1024)
	if columns > 5 {
		headerExtra += uint64(columns) * 16
	}
	for _, amount := range []uint64{headerExtra, uint64(len(s.packets)) * 8, uint64(len(s.header.columns)+len(s.header.rows)+len(s.profiles)) * 4, 32768} {
		if amount > ^uint64(0)-work {
			return ^uint64(0)
		}
		work += amount
	}
	freqBands := 1
	if s.header.frequency {
		freqBands = min(4-int(s.primary.bands), 4-int(s.decodeBand))
	}
	maxCol := uint64(0)
	for column := range columns {
		colSingle := jxrSpatialRowWork(s, column)
		if s.header.frequency {
			colSingle = jxrFrequencyRowWork(s, column)
		}
		if colSingle == ^uint64(0) {
			return ^uint64(0)
		}
		if colSingle > maxCol {
			maxCol = colSingle
		}
		width := uint64(s.header.columns[column+1] - s.header.columns[column])
		colWork := quant + 4096
		for _, p := range [2]*jxrPlane{&s.primary, s.alpha} {
			if p == nil {
				continue
			}
			pred := jxrPredictionRowWork(width, p.channels)
			copies := 1
			if s.header.frequency {
				copies = min(3, min(freqBands, 4-int(p.bands)))
			}
			for range copies {
				if pred > ^uint64(0)-colWork {
					return ^uint64(0)
				}
				colWork += pred
			}
		}
		if colWork > ^uint64(0)-work {
			return ^uint64(0)
		}
		work += colWork
	}
	return max(work, maxCol)
}

// jxrRowReconstructionStream 建立用于行容量与连续存储布局的全宽行几何视图，不改写包字节或原始分块边界
// 入参: s 已校验的局部码流，至少各有两个列行端点
// 返回: jxrStream 共享原码流描述及全宽连续行几何
func jxrRowReconstructionStream(s *jxrStream) jxrStream {
	local := *s
	if len(s.header.columns) != 2 || len(s.header.rows) != 2 {
		local.header.columns = []uint32{0, s.header.columns[len(s.header.columns)-1]}
		local.header.rows = []uint32{0, s.header.rows[len(s.header.rows)-1]}
	}
	return local
}

// newJXRNeighborhoodRows 建立局部连续行读取器，实际各列状态延迟至对应原分块行才创建
// 入参: ctx Context, data 可选完整字节, s 已校验局部码流
// 返回: *jxrTileRows 连续局部行读取器, error 取消错误
func newJXRNeighborhoodRows(ctx context.Context, data []byte, s *jxrStream) (*jxrTileRows, error) {
	return newJXRTileRows(ctx, data, s)
}

// newJXRTileRows 创建惰性熵调度器，构造期间不读取包或分配所有分块行状态
// 入参: ctx Context, data 可选完整字节, s 已校验完整或局部流
// 返回: *jxrTileRows 连续行读取器, error 取消错误
func newJXRTileRows(ctx context.Context, data []byte, s *jxrStream) (*jxrTileRows, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	var r *jxrTileRows
	if cached := jxrTileRowsPool.Get(); cached != nil {
		r = cached.(*jxrTileRows)
	} else {
		r = &jxrTileRows{}
	}
	*r = jxrTileRows{source: *s, data: data, width: int(s.header.columns[len(s.header.columns)-1]), height: int(s.header.rows[len(s.header.rows)-1]), activeRow: -1, pooled: true}
	columns := len(s.header.columns) - 1
	r.readers = r.storage[:min(columns, len(r.storage))]
	if columns > len(r.storage) {
		r.readers = make([]jxrCoefficientRows, columns)
	}
	return r, nil
}

// jxrUpsampleRowWork 计算420全速输出的三行最终样本缓存，其他输出不需要该容量
// 入参: s 单个局部块的已校验码流
// 返回: uint64 附加容量字节数，几何或分量无效时返回最大值
func jxrUpsampleRowWork(s *jxrStream) uint64 {
	if s.primary.color != 1 || s.header.color != 3 && s.header.color != 7 {
		return 0
	}
	if len(s.header.columns) != 2 || len(s.header.rows) != 2 || s.header.columns[0] != 0 || s.header.rows[0] != 0 || s.header.rows[1] == 0 || s.primary.channels < 1 {
		return ^uint64(0)
	}
	channels := uint64(s.primary.channels)
	if s.alpha != nil {
		if s.alpha.channels != 1 {
			return ^uint64(0)
		}
		channels++
	}
	stride := channels * 256 * 4 * 3
	width := uint64(s.header.columns[1])
	if width == 0 || width > (^uint64(0)-1024)/stride {
		return ^uint64(0)
	}
	return width*stride + 1024
}

// jxrCoefficientRowWork 合并熵、必要重叠窗口及最终色度插值邻行的全部容量
// 入参: s 单个局部块码流
// 返回: uint64 行工作字节数，溢出或无效布局返回最大值
func jxrCoefficientRowWork(s *jxrStream) uint64 {
	if len(s.header.columns) > 6 || len(s.header.rows) > 6 {
		return ^uint64(0)
	}
	return jxrStreamingRowWork(s)
}

// jxrStreamingRowWork 计算完整分块网格的熵状态、固定逆变换及最终色度行缓存，不分配整幅系数
// 入参: s 已校验完整或局部码流
// 返回: uint64 总行容量，无效几何或溢出返回最大值
func jxrStreamingRowWork(s *jxrStream) uint64 {
	if len(s.header.columns) < 2 || len(s.header.rows) < 2 {
		return ^uint64(0)
	}
	multiple := len(s.header.columns) != 2 || len(s.header.rows) != 2
	local := jxrRowReconstructionStream(s)
	base := jxrSpatialRowWork(&local, 0)
	if local.header.frequency {
		base = jxrFrequencyRowWork(&local, 0)
	}
	work := base
	if local.header.overlap != 0 {
		work = jxrInverseRowWork(&local)
	}
	if multiple {
		entropy := jxrTileRowsWork(s)
		if work < base || entropy > ^uint64(0)-(work-base) {
			return ^uint64(0)
		}
		work = entropy + (work - base)
	}
	extra := jxrUpsampleRowWork(&local)
	if extra > ^uint64(0)-work {
		return ^uint64(0)
	}
	return work + extra
}

// newJXRUpsampleRows 创建独立最终样本缓存，不分配低通系数或宏块预测元数据
// 入参: ctx Context, s 单块420全速输出码流
// 返回: *jxrUpsampleRows 最终样本状态, error 格式或取消错误
func newJXRUpsampleRows(ctx context.Context, s *jxrStream) (*jxrUpsampleRows, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if jxrUpsampleRowWork(s) == 0 {
		return nil, fmt.Errorf("%w: JPEG XR vertical sample rows", ErrInvalid)
	}
	var r *jxrUpsampleRows
	if cached := jxrUpsampleRowsPool.Get(); cached != nil {
		r = cached.(*jxrUpsampleRows)
	} else {
		r = &jxrUpsampleRows{}
	}
	*r = jxrUpsampleRows{width: int(s.header.columns[1]), height: int(s.header.rows[1]), pooled: true}
	r.rows[1] = 3
	r.image.header = s.header
	r.image.header.height, r.image.header.top, r.image.header.bottom = 48, 0, 0
	r.image.header.rows = r.rows[:]
	high, highPool := getJXRInt32Buf(r.width * s.primary.channels * 256 * 3)
	r.image.primary = jxrCoefficients{plane: s.primary, high: high, highPool: highPool, longWord: s.header.longWord}
	if s.alpha != nil {
		alphaHigh, alphaPool := getJXRInt32Buf(r.width * 256 * 3)
		r.image.alpha = &jxrCoefficients{plane: *s.alpha, high: alphaHigh, highPool: alphaPool, longWord: s.header.longWord}
	}
	if err := ctx.Err(); err != nil {
		r.release()
		return nil, err
	}
	return r, nil
}

// stripJXRFlexbits 从空间模式反量化前的高通系数中精确剥离精细位，结果等价于全零精细位包
// 入参: p 平面信息, bits 当前宏块亮度及色度精细位数, values 宏块高通系数切片
func stripJXRFlexbits(p *jxrPlane, bits [2]uint8, values []int32) {
	for ch := range p.channels {
		group := 0
		if ch != 0 {
			group = 1
		}
		width := bits[group]
		if width == 0 {
			continue
		}
		blocks := 16
		if ch != 0 && p.color == 1 {
			blocks = 4
		} else if ch != 0 && p.color == 2 {
			blocks = 8
		}
		base := ch * 256
		for i := range blocks * 16 {
			v := int64(values[base+i])
			if v > 0 {
				values[base+i] = int32((v >> width) << width)
			} else if v < 0 {
				values[base+i] = int32(-((-v >> width) << width))
			}
		}
	}
}

// planDecodeRows 当行流工作量小于整幅系数工作量时规划行流输出布局
// 入参: ctx Context
// 返回: jxrStripPlan 可采用的行布局, bool 是否采用行流路径, error 取消错误
func (d *Decoder) planDecodeRows(ctx context.Context) (jxrStripPlan, bool, error) {
	var empty jxrStripPlan
	rows, coefficients := uint64(0), uint64(0)
	for _, stream := range [2]*jxrStream{&d.source.primary, d.source.alpha} {
		if stream == nil {
			continue
		}
		var ok bool
		rows, ok = jxrWorkTotal(^uint64(0), rows, jxrStreamingRowWork(stream))
		if !ok {
			return empty, false, nil
		}
		coefficients, ok = jxrWorkTotal(^uint64(0), coefficients, stream.coefficientWork())
		if !ok {
			coefficients = ^uint64(0)
		}
	}
	if rows >= coefficients {
		return empty, false, nil
	}
	plan, err := d.planStrips(ctx)
	if err != nil {
		if canceled := ctx.Err(); canceled != nil {
			return empty, false, canceled
		}
		return empty, false, nil
	}
	return plan, true, nil
}

// decodeRows 用行布局填充完整原生图像，全部包成功后才返回独立结果
// 入参: ctx Context, plan 有效行带布局
// 返回: *Raster 完整原生图像, error 存储、数据、读取或取消错误
func (d *Decoder) decodeRows(ctx context.Context, plan jxrStripPlan) (*Raster, error) {
	target, err := newRasterContext(ctx, d.info)
	if err != nil {
		return nil, err
	}
	if done, err := d.decodeRowsHardTiles(ctx, target); err != nil {
		return nil, err
	} else if done {
		return target, ctx.Err()
	}
	if done, err := d.decodeRowsFullParallel(ctx, target); err != nil {
		return nil, err
	} else if done {
		return target, ctx.Err()
	}
	if done, err := d.decodeRowsStreamingParallel(ctx, target); err != nil {
		return nil, err
	} else if done {
		return target, ctx.Err()
	}
	if err := d.walkStrips(ctx, func(ctx context.Context, region image.Rectangle, strip *Raster) error {
		return copyJXRDecodedStrip(ctx, target, region, strip)
	}, plan); err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return target, nil
}

// decodeRowsHardTiles 在多独立分块时按分块并行重建并写入互不相交的目标区域，支持内存切片与随机读取源
// 入参: ctx Context, target 独占完整原生输出图像
// 返回: bool 是否已由多核分块路径完成, error 解码、数值或取消错误
func (d *Decoder) decodeRowsHardTiles(ctx context.Context, target *Raster) (bool, error) {
	if d.workers <= 1 {
		return false, nil
	}
	sources := [2]jxrRasterSource{d.source}
	sources[0].alpha = nil
	sources[0].container.alpha = nil
	sources[0].container.alphaInput = nil
	sources[0].container.format.alpha = d.source.primary.alpha != nil
	if !sources[0].container.format.alpha {
		sources[0].container.format.premultiply = false
	}
	passes := 1
	if d.source.alpha != nil {
		passes++
		sources[1] = jxrCodedSource(*d.source.alpha, d.source.container.alpha)
		sources[1].container.imageInput = d.source.container.alphaInput
		sources[1].container.transform = 0
	}
	var tileCounts, passWorkers [2]int
	for pass := range passes {
		source := &sources[pass]
		s := &source.primary
		h := &s.header
		tiles := (len(h.columns) - 1) * (len(h.rows) - 1)
		if tiles < 1 || pass == 0 && tiles <= 1 || tiles > 1 && (!h.index || !h.hardTiles && h.overlap != 0) {
			return false, nil
		}
		upsample := (s.primary.color == 1 || s.primary.color == 2) && (h.color == 3 || h.color == 7)
		if upsample && (h.left%2 != 0 || s.primary.color == 1 && h.top%2 != 0) {
			return false, nil
		}
		for tile := range tiles {
			if err := ctx.Err(); err != nil {
				return true, err
			}
			_, coded, err := source.regionTile(tile)
			if err != nil || coded.Empty() {
				return false, nil
			}
			if color := source.container.format.color; color == 1 || color == 2 {
				if coded.Min.X%2 != 0 || coded.Max.X%2 != 0 || color == 1 && (coded.Min.Y%2 != 0 || coded.Max.Y%2 != 0) {
					return false, nil
				}
			} else if upsample {
				if coded.Min.X%2 != 0 || s.primary.color == 1 && coded.Min.Y%2 != 0 {
					return false, nil
				}
			}
		}
		workers := resolveJXRWorkers(d.workers, tiles)
		if pass == 0 && workers <= 1 {
			return false, nil
		}
		tileCounts[pass], passWorkers[pass] = tiles, workers
	}
	transform := uint8(d.source.container.transform)
	bounds := target.Bounds()
	for pass := range passes {
		source := &sources[pass]
		h := &source.primary.header
		width, height := int(h.width), int(h.height)
		alphaOnly := pass != 0
		var slotInputs []*jxrReaderAt
		if passWorkers[pass] > 1 && source.primary.input != nil {
			slotInputs = make([]*jxrReaderAt, passWorkers[pass])
			for slot := range passWorkers[pass] {
				slotInputs[slot] = cloneJXRReaderAt(source.primary.input)
			}
		}
		if err := runJXRWorkerSlots(ctx, passWorkers[pass], tileCounts[pass], func(runCtx context.Context, slot, tile int) error {
			selected, coded, err := source.regionTile(tile)
			if err != nil {
				return err
			}
			if slotInputs != nil {
				in := slotInputs[slot]
				in.ctx = runCtx
				defer func() { in.ctx = nil }()
				selected.primary.input = in
				selected.container.imageInput = in
			}
			selected.setWorkers(1)
			return selected.copyRegionTile(runCtx, target, coded.Min, bounds, width, height, transform, alphaOnly)
		}); err != nil {
			return true, err
		}
	}
	return true, nil
}

// decodeRowsFullParallel 在整图系数尺寸适中时执行并行熵解码、两级重建与行分片像素写入，支持内存切片与随机读取源
// 入参: ctx Context, target 独占完整原生输出图像
// 返回: bool 是否已由多核整图系数路径完成, error 解码、数值或取消错误
func (d *Decoder) decodeRowsFullParallel(ctx context.Context, target *Raster) (bool, error) {
	if d.workers <= 1 {
		return false, nil
	}
	c := &d.source.container
	h := &d.source.primary.header
	if len(h.columns) < 2 || len(h.rows) < 2 {
		return false, nil
	}
	mbCount := uint64(h.columns[len(h.columns)-1]) * uint64(h.rows[len(h.rows)-1])
	if mbCount < 256 {
		return false, nil
	}
	coeffWork := d.source.primary.coefficientWork()
	if coeffWork == ^uint64(0) {
		return false, nil
	}
	if d.source.alpha != nil {
		alphaWork := d.source.alpha.coefficientWork()
		if alphaWork == ^uint64(0) || alphaWork > ^uint64(0)-coeffWork {
			return false, nil
		}
		coeffWork += alphaWork
	}
	if coeffWork > jxrFullParallelMaxCoeffWork {
		return false, nil
	}
	state, views, alphaView, alphaState, alphaHeader, alphaPlane, err := decodeJXRSeparateStreamsParallel(ctx, &d.source.primary, d.source.alpha, c.image, c.alpha, d.workers)
	if err != nil {
		return true, err
	}
	defer state.release()
	if alphaState != nil {
		defer alphaState.release()
	}
	if c.format.color == 1 || c.format.color == 2 {
		if state.header.depth == 4 || state.header.depth == 7 || state.header.color == 8 {
			return true, fmt.Errorf("%w: JPEG XR non-integer output", ErrUnsupported)
		}
		mainCount, err := jxrOutputCount(&state.header, &state.primary.plane, false)
		if err != nil {
			return true, err
		}
		if max(state.primary.plane.channels, mainCount) > 3 {
			return true, fmt.Errorf("%w: JPEG XR color output storage", ErrInvalid)
		}
		info := d.info
		if len(target.planes) != len(info.Components) {
			return true, fmt.Errorf("%w: JPEG XR subsampled output planes", ErrInvalid)
		}
		opacityNumber := c.format.number
		transform := uint8(c.transform)
		for index, component := range info.Components {
			if err := ctx.Err(); err != nil {
				return true, err
			}
			sx, sy := 1, 1
			if index > 0 && index < info.Channels {
				sx = 2
				if c.format.color == 1 {
					sy = 2
				}
			}
			isAlpha := index == info.Channels
			if isAlpha && (alphaView == nil || alphaPlane == nil) {
				return true, fmt.Errorf("%w: subsampled alpha plane", ErrInvalid)
			}
			if !isAlpha && index >= len(views) {
				return true, fmt.Errorf("%w: JPEG XR sample component storage", ErrInvalid)
			}
			srcW, srcH := int(c.width)/sx, int(c.height)/sy
			dstW := component.Bounds.Dx()
			left, top := int(state.header.left)/sx, int(state.header.top)/sy
			var view *jxrComponentView
			if isAlpha {
				left, top = int(alphaHeader.left), int(alphaHeader.top)
			} else {
				view = &views[index]
			}
			workers, chunkRows, tasks := jxrMacroChunkPlan(srcH, 16, d.workers)
			if err := runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
				startY := task * chunkRows
				return jxrDecodeSubsampledPlaneRange(runCtx, &state.header, &state.primary.plane, view, alphaView, alphaHeader, alphaPlane, opacityNumber, index, mainCount, srcW, srcH, dstW, left, top, startY, min(startY+chunkRows, srcH), transform, isAlpha, &target.planes[index])
			}); err != nil {
				return true, err
			}
		}
		return true, nil
	}
	p := &state.primary.plane
	if err := checkJXRPlaneComponents(p); err != nil {
		return true, err
	}
	if len(views) != p.channels {
		return true, fmt.Errorf("%w: JPEG XR sample component storage", ErrInvalid)
	}
	channels := max(3, p.channels, c.format.channels)
	upsample := (p.color == 1 || p.color == 2) && (state.header.color == 3 || state.header.color == 7)
	left, top := int(state.header.left), int(state.header.top)
	srcWidth, srcHeight := int(c.width), int(c.height)
	dstWidth, dstHeight := target.Bounds().Dx(), target.Bounds().Dy()
	transform := uint8(c.transform)
	opacityNumber := c.format.number
	outChannels := c.format.channels
	hasAlpha := c.format.alpha
	workers, chunkRows, tasks := jxrMacroChunkPlan(srcHeight, 16, d.workers)
	if spec, ok := makeJXRUnsignedFastSpec(&state.header, p, c.format.number, outChannels, false); ok && hasAlpha == (alphaView != nil) {
		if layout, ok := checkJXRUnsignedViews(views, spec.inChannels, left, top, srcWidth, srcHeight); ok && len(target.planes) >= outChannels {
			dstPixels := dstWidth * dstHeight
			planesOK := true
			for i := range outChannels {
				if target.planes[i].words != nil || len(target.planes[i].values) < dstPixels {
					planesOK = false
					break
				}
			}
			var aSpec jxrUnsignedFastSpec
			var aLayout jxrUnsignedViewLayout
			var pAlpha []uint16
			aLeft, aTop := 0, 0
			if planesOK && hasAlpha {
				if alphaPlane == nil || len(target.planes) <= outChannels || target.planes[outChannels].words != nil || len(target.planes[outChannels].values) < dstPixels {
					planesOK = false
				} else {
					aLeft, aTop = int(alphaHeader.left), int(alphaHeader.top)
					var aSpecOK, aViewOK bool
					aSpec, aSpecOK = makeJXRUnsignedFastSpec(alphaHeader, &alphaPlane.plane, opacityNumber, 1, true)
					aLayout, aViewOK = checkJXRUnsignedViews([]jxrComponentView{*alphaView}, 1, aLeft, aTop, srcWidth, srcHeight)
					planesOK = aSpecOK && aViewOK
					if planesOK {
						pAlpha = target.planes[outChannels].values
					}
				}
			}
			if planesOK && (transform != 0 || dstWidth == srcWidth && dstHeight == srcHeight) {
				var p0, p1, p2, p3 []uint16
				p0 = target.planes[0].values
				if outChannels > 1 {
					p1 = target.planes[1].values
				}
				if outChannels > 2 {
					p2 = target.planes[2].values
				}
				if outChannels > 3 {
					p3 = target.planes[3].values
				}
				err = runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
					startY := task * chunkRows
					endY := min(startY+chunkRows, srcHeight)
					for y := startY; y < endY; y++ {
						if err := runCtx.Err(); err != nil {
							return err
						}
						if transform == 0 {
							rowOff := y * dstWidth
							for start := 0; start < srcWidth; start += 1024 {
								if start > 0 {
									if err := runCtx.Err(); err != nil {
										return err
									}
								}
								seg := min(1024, srcWidth-start)
								dOff := rowOff + start
								var d1, d2, d3 []uint16
								if p1 != nil {
									d1 = p1[dOff:]
								}
								if p2 != nil {
									d2 = p2[dOff:]
								}
								if p3 != nil {
									d3 = p3[dOff:]
								}
								if err := jxrWriteUnsignedPlanarRow(&spec, layout, y+top, left+start, seg, p0[dOff:], d1, d2, d3); err != nil {
									return err
								}
								if hasAlpha {
									if err := jxrWriteUnsignedPlanarRow(&aSpec, aLayout, y+aTop, aLeft+start, seg, pAlpha[dOff:], nil, nil, nil); err != nil {
										return err
									}
								}
							}
							continue
						}
						at0, step := jxrUnsignedSteppedTransform(y, srcWidth, srcHeight, dstWidth, transform)
						for start := 0; start < srcWidth; start += 1024 {
							if start > 0 {
								if err := runCtx.Err(); err != nil {
									return err
								}
							}
							seg := min(1024, srcWidth-start)
							at := at0 + start*step
							if err := jxrWriteUnsignedSteppedRow(&spec, layout, y+top, left+start, seg, at, step, p0, p1, p2, p3); err != nil {
								return err
							}
							if hasAlpha {
								if err := jxrWriteUnsignedSteppedRow(&aSpec, aLayout, y+aTop, aLeft+start, seg, at, step, pAlpha, nil, nil, nil); err != nil {
									return err
								}
							}
						}
					}
					return runCtx.Err()
				})
				if err != nil {
					return true, err
				}
				return true, nil
			}
		}
	}
	if upsample {
		if uLayout, ok := checkJXRUpsampledFast(&state.header, p, c.format.number, outChannels, views, left, top, srcWidth, srcHeight); ok && hasAlpha == (alphaView != nil) && len(target.planes) >= outChannels {
			dstPixels := dstWidth * dstHeight
			planesOK := true
			for i := range outChannels {
				if target.planes[i].words != nil || len(target.planes[i].values) < dstPixels {
					planesOK = false
					break
				}
			}
			var aSpec jxrUnsignedFastSpec
			var aLayout jxrUnsignedViewLayout
			var pAlpha []uint16
			aLeft, aTop := 0, 0
			if planesOK && hasAlpha {
				if alphaPlane == nil || len(target.planes) <= outChannels || target.planes[outChannels].words != nil || len(target.planes[outChannels].values) < dstPixels {
					planesOK = false
				} else {
					aLeft, aTop = int(alphaHeader.left), int(alphaHeader.top)
					var aSpecOK, aViewOK bool
					aSpec, aSpecOK = makeJXRUnsignedFastSpec(alphaHeader, &alphaPlane.plane, opacityNumber, 1, true)
					aLayout, aViewOK = checkJXRUnsignedViews([]jxrComponentView{*alphaView}, 1, aLeft, aTop, srcWidth, srcHeight)
					planesOK = aSpecOK && aViewOK
					if planesOK {
						pAlpha = target.planes[outChannels].values
					}
				}
			}
			if planesOK && (transform != 0 || dstWidth == srcWidth && dstHeight == srcHeight) {
				p0, p1, p2 := target.planes[0].values, target.planes[1].values, target.planes[2].values
				err = runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
					startY := task * chunkRows
					endY := min(startY+chunkRows, srcHeight)
					for y := startY; y < endY; y++ {
						if err := runCtx.Err(); err != nil {
							return err
						}
						at0, step := y*dstWidth, 1
						if transform != 0 {
							at0, step = jxrUnsignedSteppedTransform(y, srcWidth, srcHeight, dstWidth, transform)
						}
						for start := 0; start < srcWidth; start += 1024 {
							if start > 0 {
								if err := runCtx.Err(); err != nil {
									return err
								}
							}
							seg := min(1024, srcWidth-start)
							at := at0 + start*step
							if err := jxrWriteUpsampledPlanarRow(&uLayout, y+top, left+start, seg, at, step, p0, p1, p2); err != nil {
								return err
							}
							if hasAlpha {
								if transform == 0 {
									if err := jxrWriteUnsignedPlanarRow(&aSpec, aLayout, y+aTop, aLeft+start, seg, pAlpha[at:], nil, nil, nil); err != nil {
										return err
									}
								} else if err := jxrWriteUnsignedSteppedRow(&aSpec, aLayout, y+aTop, aLeft+start, seg, at, step, pAlpha, nil, nil, nil); err != nil {
									return err
								}
							}
						}
					}
					return runCtx.Err()
				})
				if err != nil {
					return true, err
				}
				return true, nil
			}
		}
	}
	err = runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
		startY := task * chunkRows
		endY := min(startY+chunkRows, srcHeight)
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
			for x := range srcWidth {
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
				n, err := jxrRasterBitsComponents(&state.header, p, c.format.number, values, false, components)
				if err != nil {
					return err
				}
				if n != outChannels {
					return fmt.Errorf("%w: JPEG XR output component count", ErrInvalid)
				}
				alpha := uint32(0)
				if alphaView != nil {
					sample := [1]int64{alphaView.at(x+int(alphaHeader.left), y+int(alphaHeader.top))}
					var codes [1]uint32
					_, err := jxrRasterBitsComponents(alphaHeader, &alphaPlane.plane, opacityNumber, sample[:], true, codes[:])
					if err != nil {
						return err
					}
					alpha = codes[0]
				}
				px, py := jxrRasterPosition(x, y, srcWidth, srcHeight, transform)
				at := py*dstWidth + px
				for i := range n {
					target.planes[i].storeBits(at, components[i])
				}
				if hasAlpha {
					target.planes[n].storeBits(at, alpha)
				}
			}
		}
		return runCtx.Err()
	})
	if err != nil {
		return true, err
	}
	return true, nil
}

// decodeRowsStreamingParallel 以流式行带直写完整目标图像，小图单核零拷贝直写，大图以多宏块行带多核并行
// 入参: ctx Context, target 独占完整原生输出图像
// 返回: bool 是否已由流式直写路径完成, error 解码、数值或取消错误
func (d *Decoder) decodeRowsStreamingParallel(ctx context.Context, target *Raster) (bool, error) {
	if d.source.container.uncompressed {
		return false, nil
	}
	source := &d.source
	s := &source.primary
	h := &s.header
	if len(h.columns) < 2 || len(h.rows) < 2 {
		return false, nil
	}
	mbCount := uint64(h.columns[len(h.columns)-1]) * uint64(h.rows[len(h.rows)-1])
	workers := 1
	if d.workers > 1 && mbCount >= 256 {
		workers = d.workers
	}
	d.bindInputContext(ctx)
	defer d.bindInputContext(nil)
	frame := jxrRowReconstructionStream(s)
	dualAlpha := source.alpha == nil || jxrCanDualBandStream(s, source.alpha)
	if workers > 1 && !h.hardTiles && h.overlap != 0 && (h.index || len(h.columns) == 2 && len(h.rows) == 2) && jxrUpsampleRowWork(&frame) == 0 && dualAlpha {
		if done, err := d.decodeRowsSoftTilesParallel(ctx, target, &frame, workers); err != nil || done {
			return true, err
		}
	}
	if workers > 1 && s.header.overlap == 0 && jxrUpsampleRowWork(&frame) == 0 && dualAlpha {
		if done, err := d.decodeRowsStreamingBandParallel(ctx, target, &frame, workers); err != nil || done {
			return true, err
		}
	}
	reader, err := newJXRStreamRows(ctx, source.container.image, s)
	if err != nil {
		return true, err
	}
	defer releaseJXRRowReader(reader)
	if tileRows, ok := reader.(*jxrTileRows); ok {
		tileRows.workers = workers
	}
	rows, err := newJXRReconstructedRows(ctx, s, reader)
	if err != nil {
		return true, err
	}
	defer rows.release()
	rows.workers = workers
	if rows.pipeline != nil {
		rows.pipeline.workers = workers
	}
	channels := max(3, s.primary.channels, source.container.format.channels)
	output := jxrRegionRowOutput{source: source, target: target, region: target.Bounds(), width: int(h.width), height: int(h.height), workers: workers, transform: uint8(source.container.transform)}
	if channels <= len(output.valueBuf) {
		output.values = output.valueBuf[:channels]
		output.codes = output.codeBuf[:channels]
	} else {
		var pixelPool *jxrPixelScratch
		output.values, output.codes, pixelPool = getJXRPixelScratch(channels)
		defer putJXRPixelScratch(pixelPool)
	}
	if source.alpha != nil {
		primary := *source
		primary.alpha = nil
		primary.container.format.alpha = false
		output.source = &primary
		alphaReader, err := newJXRStreamRows(ctx, source.container.alpha, source.alpha)
		if err != nil {
			return true, err
		}
		defer releaseJXRRowReader(alphaReader)
		if tileRows, ok := alphaReader.(*jxrTileRows); ok {
			tileRows.workers = workers
		}
		alphaRows, err := newJXRReconstructedRows(ctx, source.alpha, alphaReader)
		if err != nil {
			return true, err
		}
		defer alphaRows.release()
		alphaRows.workers = workers
		if alphaRows.pipeline != nil {
			alphaRows.pipeline.workers = workers
		}
		output.alphaRows = &jxrStripAlphaRows{source: source.alpha, rows: alphaRows, row: -1, number: source.container.format.number}
	}
	if jxrUpsampleRowWork(&frame) != 0 {
		samples, err := newJXRUpsampleRows(ctx, &frame)
		if err != nil {
			return true, err
		}
		defer samples.release()
		output.samples = samples
	}
	for rows.nextRow < rows.height {
		row, macroY, err := rows.next(ctx)
		if err != nil {
			return true, err
		}
		views := row.primary.componentViewsStorage(&row.header, true, rows.views[:16:16])
		var alpha *jxrComponentView
		if row.alpha != nil {
			alphaViews := row.alpha.componentViewsStorage(&row.header, true, rows.views[16:17:17])
			alpha = &alphaViews[0]
		}
		if err := output.accept(ctx, &row.header, views, alpha, macroY); err != nil {
			return true, err
		}
	}
	if err := output.finish(ctx); err != nil {
		return true, err
	}
	if output.alphaRows != nil {
		for output.alphaRows.rows.nextRow < output.alphaRows.rows.height {
			if _, _, err := output.alphaRows.rows.next(ctx); err != nil {
				return true, err
			}
		}
	}
	return true, ctx.Err()
}

// decodeJXRSeparateStreamsParallel 在整图系数路径下并发解码与重建主码流及可选独立透明度码流
// 入参: ctx Context, primary 主码流描述, alpha 可选独立透明度码流描述, primaryData 主码流内存切片, alphaData 独立透明度内存切片, workers 总工作协程上限
// 返回: *jxrCoefficientImage 主系数状态, []jxrComponentView 主分量视图, *jxrComponentView 最终透明度视图, *jxrCoefficientImage 可选独立透明度系数状态, *jxrHeader 透明度头, *jxrCoefficients 透明度平面状态, error 解码或取消错误
func decodeJXRSeparateStreamsParallel(ctx context.Context, primary, alpha *jxrStream, primaryData, alphaData []byte, workers int) (*jxrCoefficientImage, []jxrComponentView, *jxrComponentView, *jxrCoefficientImage, *jxrHeader, *jxrCoefficients, error) {
	if alpha == nil || workers <= 1 {
		state, err := primary.coefficientsContext(ctx, primaryData)
		if err != nil {
			return nil, nil, nil, nil, nil, nil, err
		}
		views, alphaView, err := state.reconstructContext(ctx)
		if err != nil {
			state.release()
			return nil, nil, nil, nil, nil, nil, err
		}
		alphaHeader, alphaPlane := &state.header, state.alpha
		var alphaState *jxrCoefficientImage
		if alpha != nil {
			alphaState, err = alpha.coefficientsContext(ctx, alphaData)
			if err != nil {
				state.release()
				return nil, nil, nil, nil, nil, nil, err
			}
			alphaPrimary, interleaved, err := alphaState.reconstructContext(ctx)
			if err != nil {
				alphaState.release()
				state.release()
				return nil, nil, nil, nil, nil, nil, err
			}
			alphaHeader = &alphaState.header
			if alphaState.alpha != nil {
				alphaPlane, alphaView = alphaState.alpha, interleaved
			} else {
				alphaPlane, alphaView = &alphaState.primary, &alphaPrimary[0]
			}
		}
		return state, views, alphaView, alphaState, alphaHeader, alphaPlane, nil
	}
	runCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	pStream, aStream := *primary, *alpha
	if pStream.input != nil {
		pStream.input = cloneJXRReaderAt(pStream.input)
		pStream.input.ctx = runCtx
	}
	if aStream.input != nil {
		aStream.input = cloneJXRReaderAt(aStream.input)
		aStream.input.ctx = runCtx
	}
	aWorkers := max(1, workers/3)
	pStream.workers = max(1, workers-aWorkers)
	aStream.workers = aWorkers
	var (
		pState *jxrCoefficientImage
		pViews []jxrComponentView
		pErr   error
		aState *jxrCoefficientImage
		aViews []jxrComponentView
		aInter *jxrComponentView
		aErr   error
		wg     sync.WaitGroup
	)
	wg.Add(2)
	go func() {
		defer wg.Done()
		st, err := pStream.coefficientsContext(runCtx, primaryData)
		if err != nil {
			pErr = err
			cancel()
			return
		}
		vs, _, err := st.reconstructContext(runCtx)
		if err != nil {
			st.release()
			pErr = err
			cancel()
			return
		}
		pState, pViews = st, vs
	}()
	go func() {
		defer wg.Done()
		st, err := aStream.coefficientsContext(runCtx, alphaData)
		if err != nil {
			aErr = err
			cancel()
			return
		}
		vs, iv, err := st.reconstructContext(runCtx)
		if err != nil {
			st.release()
			aErr = err
			cancel()
			return
		}
		aState, aViews, aInter = st, vs, iv
	}()
	wg.Wait()
	if pErr != nil || aErr != nil {
		if pState != nil {
			pState.release()
		}
		if aState != nil {
			aState.release()
		}
		if pErr != nil {
			return nil, nil, nil, nil, nil, nil, pErr
		}
		return nil, nil, nil, nil, nil, nil, aErr
	}
	alphaHeader := &aState.header
	var alphaPlane *jxrCoefficients
	var alphaView *jxrComponentView
	if aState.alpha != nil {
		alphaPlane, alphaView = aState.alpha, aInter
	} else {
		alphaPlane, alphaView = &aState.primary, &aViews[0]
	}
	return pState, pViews, alphaView, aState, alphaHeader, alphaPlane, nil
}

// jxrCanDualBandStream 判断主码流与独立透明度码流是否满足双流同步多宏块行并发窗口条件
// 入参: primary 主码流描述, alpha 独立透明度码流描述
// 返回: bool 满足双流同步多宏块行并行条件时为真
func jxrCanDualBandStream(primary, alpha *jxrStream) bool {
	if primary == nil || alpha == nil || primary.alpha != nil {
		return false
	}
	ph, ah := &primary.header, &alpha.header
	if ah.overlap != ph.overlap || ah.hardTiles != ph.hardTiles || ah.top != ph.top || ah.height != ph.height {
		return false
	}
	if len(ah.columns) < 2 || len(ah.rows) < 2 {
		return false
	}
	aPlane := alpha.separateAlphaPlane()
	if aPlane == nil || aPlane.color == 1 || aPlane.color == 2 || aPlane.channels < 1 {
		return false
	}
	if ph.overlap == 0 {
		return ah.rows[len(ah.rows)-1] == ph.rows[len(ph.rows)-1]
	}
	if !ah.index && (len(ah.columns) != 2 || len(ah.rows) != 2) {
		return false
	}
	if len(ah.rows) != len(ph.rows) {
		return false
	}
	for i := range ph.rows {
		if ah.rows[i] != ph.rows[i] {
			return false
		}
	}
	return true
}

// jxrCopySeparateAlphaBandRow 将独立透明度流单宏块行样本写入目标原生图像的透明度分量平面
// 入参: ctx Context, target 目标原生图像, source 完整源描述, alphaHeader 透明度窗口头, alphaPlane 透明度平面描述, alphaView 透明度分量视图, macroY 宏块行号
// 返回: error 数值范围或取消错误
func jxrCopySeparateAlphaBandRow(ctx context.Context, target *Raster, source *jxrRasterSource, alphaHeader *jxrHeader, alphaPlane *jxrPlane, alphaView *jxrComponentView, macroY int) error {
	aStream := source.alpha
	first := max(0, macroY*16-int(aStream.header.top))
	last := min(int(aStream.header.height), (macroY+1)*16-int(aStream.header.top))
	if first >= last {
		return ctx.Err()
	}
	w, ht := int(source.primary.header.width), int(source.primary.header.height)
	transform := uint8(source.container.transform)
	bounds := target.Bounds()
	dstPlane := &target.planes[len(target.planes)-1]
	aLeft := int(aStream.header.left)
	number := source.container.format.number
	if transform == 0 && dstPlane.words == nil && bounds.Min.X == 0 && bounds.Dx() == w {
		if aSpec, ok := makeJXRUnsignedFastSpec(alphaHeader, alphaPlane, number, 1, true); ok {
			sy0 := (first+int(aStream.header.top))%16 + int(alphaHeader.top)
			if aLayout, ok := checkJXRUnsignedViews([]jxrComponentView{*alphaView}, 1, aLeft, sy0, w, last-first); ok {
				for y := first; y < last; y++ {
					if err := ctx.Err(); err != nil {
						return err
					}
					sy := (y+int(aStream.header.top))%16 + int(alphaHeader.top)
					rowOff := (y - bounds.Min.Y) * bounds.Dx()
					for start := 0; start < w; start += 1024 {
						if start > 0 {
							if err := ctx.Err(); err != nil {
								return err
							}
						}
						seg := min(1024, w-start)
						if err := jxrWriteUnsignedPlanarRow(&aSpec, aLayout, sy, aLeft+start, seg, dstPlane.values[rowOff+start:], nil, nil, nil); err != nil {
							return err
						}
					}
				}
				return ctx.Err()
			}
		}
	}
	for y := first; y < last; y++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		sy := (y+int(aStream.header.top))%16 + int(alphaHeader.top)
		for x := range w {
			if x&1023 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			sample := [1]int64{alphaView.at(x+aLeft, sy)}
			var result [1]uint32
			if _, err := jxrRasterBitsComponents(alphaHeader, alphaPlane, number, sample[:], true, result[:]); err != nil {
				return err
			}
			px, py := jxrRasterPosition(x, y, w, ht, transform)
			if image.Pt(px, py).In(bounds) {
				dstPlane.storeBits((py-bounds.Min.Y)*bounds.Dx()+px-bounds.Min.X, result[0])
			}
		}
	}
	return ctx.Err()
}

// decodeRowsStreamingBandParallel 对无重叠单流或双流图像按核数自适应宏块行窗口批读，并以单次屏障融合逆变换与目标直写
// 入参: ctx Context, target 独占完整原生输出图像, frame 全宽重建几何视图, maxWorkers 并发上限
// 返回: bool 是否已由多行批处理并行路径完成, error 解码、数值或取消错误
func (d *Decoder) decodeRowsStreamingBandParallel(ctx context.Context, target *Raster, frame *jxrStream, maxWorkers int) (bool, error) {
	source := &d.source
	s := &source.primary
	h := &s.header
	channels := max(3, s.primary.channels, source.container.format.channels)
	bounds := target.Bounds()
	transform := uint8(source.container.transform)
	var primaryOnly jxrRasterSource
	if source.alpha != nil {
		primaryOnly = *source
		primaryOnly.alpha = nil
		primaryOnly.container.format.alpha = false
	}
	var alphaPlane *jxrPlane
	var alphaRowHeader jxrHeader
	if source.alpha != nil {
		alphaPlane = source.alpha.separateAlphaPlane()
		alphaFrame := jxrRowReconstructionStream(source.alpha)
		alphaRowHeader = alphaFrame.header
		alphaRowHeader.height, alphaRowHeader.top, alphaRowHeader.bottom, alphaRowHeader.rows = 16, 0, 0, jxrSingleRow[:]
	}
	return decodeStreamBandParallelCore(ctx, s, source.alpha, source.container.image, source.container.alpha, frame, maxWorkers, func(runCtx context.Context, rowHeader *jxrHeader, views []jxrComponentView, alpha *jxrComponentView, macroY, rowWorkers int) error {
		outSrc := source
		rowAlpha := alpha
		if source.alpha != nil {
			outSrc = &primaryOnly
			rowAlpha = nil
		}
		localOut := jxrRegionRowOutput{source: outSrc, target: target, region: bounds, width: int(h.width), height: int(h.height), workers: rowWorkers, transform: transform}
		if channels <= len(localOut.valueBuf) {
			localOut.values = localOut.valueBuf[:channels]
			localOut.codes = localOut.codeBuf[:channels]
		} else {
			var pixelPool *jxrPixelScratch
			localOut.values, localOut.codes, pixelPool = getJXRPixelScratch(channels)
			defer putJXRPixelScratch(pixelPool)
		}
		if err := localOut.copy(runCtx, rowHeader, views, rowAlpha, macroY); err != nil {
			return err
		}
		if source.alpha != nil && alpha != nil {
			return jxrCopySeparateAlphaBandRow(runCtx, target, source, &alphaRowHeader, alphaPlane, alpha, macroY)
		}
		return nil
	})
}

// decodeStreamBandParallelCore 执行无重叠单流或独立透明度双流多宏块行窗口批读与单屏障逆变换回调发射
// 入参: ctx Context, primary 主码流描述, alpha 可选独立透明度码流描述, primaryData 主码流内存切片, alphaData 独立透明度内存切片, frame 主全宽重建几何视图, maxWorkers 并发上限, emit 单行样本发射回调
// 返回: bool 是否已由多行批处理并行路径完成, error 解码、数值或取消错误
func decodeStreamBandParallelCore(ctx context.Context, primary, alpha *jxrStream, primaryData, alphaData []byte, frame *jxrStream, maxWorkers int, emit jxrBandRowEmitFunc) (bool, error) {
	h := &primary.header
	width, height := int(frame.header.columns[1]), int(frame.header.rows[1])
	if width < 1 || height < 2 {
		return false, nil
	}
	bandRows := min(height, max(8, min(16, maxWorkers)))
	if bandRows < 2 {
		return false, nil
	}
	pStream := *primary
	if alpha != nil && pStream.input != nil {
		pStream.input = cloneJXRReaderAt(pStream.input)
		pStream.input.ctx = ctx
	}
	reader, err := newJXRStreamRows(ctx, primaryData, &pStream)
	if err != nil {
		return true, err
	}
	defer releaseJXRRowReader(reader)
	pWorkers := maxWorkers
	var aReader jxrCoefficientRows
	var aBand jxrCoefficientImage
	var aRowHeader jxrHeader
	var aWidth int
	var aTileRows *jxrTileRows
	var aMultiTileCols bool
	if alpha != nil {
		aWorkers := max(1, maxWorkers/3)
		pWorkers = max(1, maxWorkers-aWorkers)
		aStream := *alpha
		if aStream.input != nil {
			aStream.input = cloneJXRReaderAt(aStream.input)
			aStream.input.ctx = ctx
		}
		aReader, err = newJXRStreamRows(ctx, alphaData, &aStream)
		if err != nil {
			return true, err
		}
		defer releaseJXRRowReader(aReader)
		if tr, ok := aReader.(*jxrTileRows); ok {
			tr.workers = aWorkers
			aTileRows = tr
			aMultiTileCols = len(alpha.header.columns) > 2
		}
		aFrame := jxrRowReconstructionStream(alpha)
		aWidth = int(aFrame.header.columns[1])
		aRowHeader = aFrame.header
		aRowHeader.height, aRowHeader.top, aRowHeader.bottom, aRowHeader.rows = 16, 0, 0, jxrSingleRow[:]
		aBand = jxrCoefficientImage{header: aRowHeader, primary: newPooledJXRCoefficients(&alpha.primary, aWidth*bandRows, alpha.header.longWord)}
		if alpha.alpha != nil {
			aInter := newPooledJXRCoefficients(alpha.alpha, aWidth*bandRows, alpha.header.longWord)
			aBand.alpha = &aInter
		}
		defer aBand.release()
	}
	if tr, ok := reader.(*jxrTileRows); ok {
		tr.workers = pWorkers
	}
	rowHeader := frame.header
	rowHeader.height, rowHeader.top, rowHeader.bottom, rowHeader.rows = 16, 0, 0, jxrSingleRow[:]
	band := jxrCoefficientImage{header: rowHeader, primary: newPooledJXRCoefficients(&primary.primary, width*bandRows, h.longWord)}
	if primary.alpha != nil {
		inter := newPooledJXRCoefficients(primary.alpha, width*bandRows, h.longWord)
		band.alpha = &inter
	}
	defer band.release()
	tileRows, multiTileCols := reader.(*jxrTileRows)
	if multiTileCols && len(h.columns) <= 2 {
		multiTileCols = false
	}
	for row := 0; row < height; {
		if err := ctx.Err(); err != nil {
			return true, err
		}
		count := min(bandRows, height-row)
		if multiTileCols {
			if rem := tileRows.tileRowRemaining(); rem > 0 && rem < count {
				count = rem
			}
		}
		if aMultiTileCols {
			if rem := aTileRows.tileRowRemaining(); rem > 0 && rem < count {
				count = rem
			}
		}
		if alpha == nil {
			if multiTileCols {
				if err := tileRows.readRows(ctx, &band, count); err != nil {
					return true, err
				}
			} else {
				for r := range count {
					if err := reader.readRow(ctx, &band, r*width); err != nil {
						return true, err
					}
				}
			}
		} else {
			runCtx, cancel := context.WithCancel(ctx)
			var pErr, aErr error
			var wg sync.WaitGroup
			wg.Add(2)
			go func() {
				defer wg.Done()
				if multiTileCols {
					pErr = tileRows.readRows(runCtx, &band, count)
				} else {
					for r := range count {
						if err := reader.readRow(runCtx, &band, r*width); err != nil {
							pErr = err
							break
						}
					}
				}
				if pErr != nil {
					cancel()
				}
			}()
			go func() {
				defer wg.Done()
				if aMultiTileCols {
					aErr = aTileRows.readRows(runCtx, &aBand, count)
				} else {
					for r := range count {
						if err := aReader.readRow(runCtx, &aBand, r*aWidth); err != nil {
							aErr = err
							break
						}
					}
				}
				if aErr != nil {
					cancel()
				}
			}()
			wg.Wait()
			cancel()
			if pErr != nil {
				return true, pErr
			}
			if aErr != nil {
				return true, aErr
			}
		}
		emitRow := func(runCtx context.Context, r, rowWorkers int) error {
			var viewBuf [17]jxrComponentView
			rowPrimary := jxrCoefficientRow(&band.primary, r*width, width)
			rowViews := rowPrimary.componentViewsStorage(&rowHeader, true, viewBuf[:16:16])
			var rowAlpha *jxrComponentView
			if alpha != nil {
				aPlane := aBand.alpha
				if aPlane == nil {
					aPlane = &aBand.primary
				}
				aCoeff := jxrCoefficientRow(aPlane, r*aWidth, aWidth)
				aViews := aCoeff.componentViewsStorage(&aRowHeader, true, viewBuf[16:17:17])
				rowAlpha = &aViews[0]
			} else if band.alpha != nil {
				aCoeff := jxrCoefficientRow(band.alpha, r*width, width)
				aViews := aCoeff.componentViewsStorage(&rowHeader, true, viewBuf[16:17:17])
				rowAlpha = &aViews[0]
			}
			return emit(runCtx, &rowHeader, rowViews, rowAlpha, row+r, rowWorkers)
		}
		if w := resolveJXRWorkers(maxWorkers, count); w > 1 {
			if err := runJXRWorkers(ctx, w, count, func(runCtx context.Context, r int) error {
				start, end := r*width, (r+1)*width
				if err := band.primary.inverseFirstRange(runCtx, &rowHeader, start, end); err != nil {
					return err
				}
				if err := band.primary.inverseSecondRange(runCtx, &rowHeader, start, end); err != nil {
					return err
				}
				if band.alpha != nil {
					if err := band.alpha.inverseFirstRange(runCtx, &rowHeader, start, end); err != nil {
						return err
					}
					if err := band.alpha.inverseSecondRange(runCtx, &rowHeader, start, end); err != nil {
						return err
					}
				}
				if alpha != nil {
					aStart, aEnd := r*aWidth, (r+1)*aWidth
					aTarget := aBand.alpha
					if aTarget == nil {
						aTarget = &aBand.primary
					}
					if err := aTarget.inverseFirstRange(runCtx, &aRowHeader, aStart, aEnd); err != nil {
						return err
					}
					if err := aTarget.inverseSecondRange(runCtx, &aRowHeader, aStart, aEnd); err != nil {
						return err
					}
				}
				return emitRow(runCtx, r, 1)
			}); err != nil {
				return true, err
			}
		} else {
			total := count * width
			for _, plane := range [2]*jxrCoefficients{&band.primary, band.alpha} {
				if plane == nil {
					continue
				}
				workers, chunk, tasks := jxrMacroChunkPlan(total, 16, maxWorkers)
				if workers > 1 {
					if err := runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
						start := task * chunk
						end := min(start+chunk, total)
						if err := plane.inverseFirstRange(runCtx, &rowHeader, start, end); err != nil {
							return err
						}
						return plane.inverseSecondRange(runCtx, &rowHeader, start, end)
					}); err != nil {
						return true, err
					}
				} else {
					if err := plane.inverseFirstRange(ctx, &rowHeader, 0, total); err != nil {
						return true, err
					}
					if err := plane.inverseSecondRange(ctx, &rowHeader, 0, total); err != nil {
						return true, err
					}
				}
			}
			if alpha != nil {
				aTotal := count * aWidth
				aTarget := aBand.alpha
				if aTarget == nil {
					aTarget = &aBand.primary
				}
				if err := aTarget.inverseFirstRange(ctx, &aRowHeader, 0, aTotal); err != nil {
					return true, err
				}
				if err := aTarget.inverseSecondRange(ctx, &aRowHeader, 0, aTotal); err != nil {
					return true, err
				}
			}
			for r := range count {
				if err := emitRow(ctx, r, maxWorkers); err != nil {
					return true, err
				}
			}
		}
		row += count
	}
	return true, ctx.Err()
}

// newJXRSoftBandState 初始化单股软瓦片重叠流式行带解码状态与池化接缝缓冲
// 入参: baseCtx 外层解码生命周期Context, s 码流描述, data 内存码流切片, frame 全宽重建几何视图, bandRows 行带宏块行数, maxWorkers 并发上限
// 返回: *jxrSoftBandState 初始化完成的行带状态
func newJXRSoftBandState(baseCtx context.Context, s *jxrStream, data []byte, frame *jxrStream, bandRows, maxWorkers int) *jxrSoftBandState {
	h := &s.header
	width, height := int(frame.header.columns[1]), int(frame.header.rows[1])
	rawCap := bandRows
	if h.overlap == 2 {
		rawCap = bandRows + 2
	}
	sampleCap := bandRows + 3
	rowHeader := frame.header
	rowHeader.height, rowHeader.top, rowHeader.bottom, rowHeader.rows = 16, 0, 0, jxrSingleRow[:]
	st := &jxrSoftBandState{
		stream:        *s,
		data:          data,
		frame:         *frame,
		rowHeader:     rowHeader,
		baseCtx:       baseCtx,
		width:         width,
		height:        height,
		bandRows:      bandRows,
		rawCap:        rawCap,
		tileCols:      len(h.columns) - 1,
		tileRows:      len(h.rows) - 1,
		activeTileRow: -1,
		maxWorkers:    maxWorkers,
	}
	st.rawBand = jxrCoefficientImage{header: rowHeader, primary: newPooledJXRCoefficients(&s.primary, width*rawCap, h.longWord)}
	st.rawBand.primary.enableHighDirty()
	if s.alpha != nil {
		inter := newPooledJXRCoefficients(s.alpha, width*rawCap, h.longWord)
		inter.enableHighDirty()
		st.rawBand.alpha = &inter
	}
	st.sampleBand.header = rowHeader
	sHigh0, sHighPool0 := getJXRInt32BufRaw(width * sampleCap * s.primary.channels * 256)
	st.sampleBand.primary = jxrCoefficients{plane: s.primary, longWord: h.longWord, high: sHigh0, highPool: sHighPool0}
	if s.alpha != nil {
		sHigh1, sHighPool1 := getJXRInt32BufRaw(width * sampleCap * s.alpha.channels * 256)
		inter := jxrCoefficients{plane: *s.alpha, longWord: h.longWord, high: sHigh1, highPool: sHighPool1}
		st.sampleBand.alpha = &inter
	}
	for i, pl := range [2]*jxrPlane{&s.primary, s.alpha} {
		if pl == nil {
			continue
		}
		st.seamSampleTop[i], st.seamSampleTopPool[i] = getJXRInt32Buf(width * pl.channels * 32)
		st.seamSampleNext[i], st.seamSampleNextP[i] = getJXRInt32Buf(width * pl.channels * 32)
		if h.overlap == 2 {
			st.seamLowTop[i], st.seamLowTopPool[i] = getJXRInt32Buf(width * pl.channels * 8)
			st.seamLowNext[i], st.seamLowNextPool[i] = getJXRInt32Buf(width * pl.channels * 8)
		}
	}
	st.readers = make([]jxrCoefficientRows, st.tileCols)
	return st
}

// release 归还软瓦片行带状态持有的全部池化系数、接缝与熵读取器资源
func (st *jxrSoftBandState) release() {
	if st == nil {
		return
	}
	if st.prefetchCancel != nil {
		st.prefetchCancel()
	}
	st.prefetchWG.Wait()
	for col := range st.readers {
		releaseJXRRowReader(st.readers[col])
	}
	st.rawBand.release()
	st.rawAlt.release()
	st.sampleBand.release()
	for i := range 2 {
		putJXRInt32Buf(st.seamSampleTopPool[i])
		putJXRInt32Buf(st.seamSampleNextP[i])
		putJXRInt32Buf(st.seamLowTopPool[i])
		putJXRInt32Buf(st.seamLowNextPool[i])
	}
}

// startPrefetch 启动单Tile后台异步预读协程，将下一批宏块行熵解码进备用槽位与当前批重建并行重叠
// 入参: ctx Context, writeStart 备用槽起始宏块行, count 待预读行数
func (st *jxrSoftBandState) startPrefetch(ctx context.Context, writeStart, count int) {
	pCtx, cancel := context.WithCancel(ctx)
	st.prefetchCancel = cancel
	done := make(chan struct{})
	st.prefetchDone = done
	st.prefetchActive = true
	st.prefetchErr = nil
	reader := st.readers[0]
	width := st.width
	st.prefetchWG.Add(1)
	go func() {
		defer st.prefetchWG.Done()
		defer close(done)
		jxrBindReaderContext(reader, pCtx)
		defer jxrBindReaderContext(reader, nil)
		for r := range count {
			if err := reader.readRow(pCtx, &st.rawAlt, (writeStart+r)*width); err != nil {
				st.prefetchErr = err
				return
			}
		}
	}()
}

// advanceBand 推进单股软瓦片重叠流式状态一个宏块行带，完成熵解码、两级逆变换与重叠滤波
// 入参: ctx Context
// 返回: int 样本发射槽起点, int 本次就绪行数, int 本次发射起始宏块行号, int 样本缓冲总行数, error 解码或取消错误
func (st *jxrSoftBandState) advanceBand(ctx context.Context) (int, int, int, int, error) {
	if err := ctx.Err(); err != nil {
		return 0, 0, 0, 0, err
	}
	s := &st.stream
	h := &s.header
	for st.nextRead >= int(h.rows[st.tileRow+1]) {
		st.tileRow++
	}
	lowEmitStart := 0
	pendingLow := 0
	if h.overlap == 2 {
		if st.emittedLow > 0 {
			lowEmitStart = 1
		}
		pendingLow = st.nextRead - st.emittedLow
	}
	rawWriteStart := lowEmitStart + pendingLow
	cnt := 0
	endTileRow := st.tileRow
	if (st.tileCols > 1 || st.tileRows > 1) && st.nextRead == int(h.rows[st.tileRow]) {
		for endTileRow < st.tileRows && int(h.rows[endTileRow+1])-st.nextRead <= st.bandRows {
			endTileRow++
		}
	}
	batchTileRows := endTileRow - st.tileRow
	if batchTileRows > 0 && (st.tileCols > 1 || batchTileRows > 1) {
		if st.activeTileRow >= 0 {
			for col := range st.readers {
				releaseJXRRowReader(st.readers[col])
			}
			clear(st.readers)
			st.activeTileRow = -1
		}
		cnt = int(h.rows[endTileRow]) - st.nextRead
		batchTiles := batchTileRows * st.tileCols
		w := resolveJXRWorkers(st.maxWorkers, batchTiles)
		startRow := st.nextRead
		if err := runJXRWorkers(ctx, w, batchTiles, func(runCtx context.Context, task int) error {
			tr := st.tileRow + task/st.tileCols
			tc := task % st.tileCols
			local := *s
			var reader jxrCoefficientRows
			var err error
			if local.header.frequency {
				reader, err = newJXRFrequencyRows(runCtx, st.data, &local, tr*st.tileCols+tc)
			} else {
				if local.input != nil {
					local.input = cloneJXRReaderAt(local.input)
					local.input.ctx = runCtx
				}
				reader, err = newJXRSpatialRows(runCtx, st.data, &local, tr*st.tileCols+tc)
			}
			if err != nil {
				return err
			}
			defer releaseJXRRowReader(reader)
			jxrBindReaderContext(reader, runCtx)
			defer jxrBindReaderContext(reader, nil)
			tileRowOff := int(h.rows[tr]) - startRow
			tileH := int(h.rows[tr+1] - h.rows[tr])
			colStart := int(h.columns[tc])
			colEnd := int(h.columns[tc+1])
			for r := range tileH {
				rowBase := (rawWriteStart + tileRowOff + r) * st.width
				if err := reader.readRow(runCtx, &st.rawBand, rowBase+colStart); err != nil {
					return err
				}
				if err := st.rawBand.primary.inverseFirstRange(runCtx, &st.rowHeader, rowBase+colStart, rowBase+colEnd); err != nil {
					return err
				}
				if st.rawBand.alpha != nil {
					if err := st.rawBand.alpha.inverseFirstRange(runCtx, &st.rowHeader, rowBase+colStart, rowBase+colEnd); err != nil {
						return err
					}
				}
			}
			return nil
		}); err != nil {
			return 0, 0, 0, 0, err
		}
	} else {
		if st.activeTileRow != st.tileRow {
			for col := range st.readers {
				releaseJXRRowReader(st.readers[col])
			}
			clear(st.readers)
			for col := range st.tileCols {
				local := *s
				var reader jxrCoefficientRows
				var err error
				if local.header.frequency {
					reader, err = newJXRFrequencyRows(ctx, st.data, &local, st.tileRow*st.tileCols+col)
				} else {
					if local.input != nil {
						local.input = cloneJXRReaderAt(local.input)
						local.input.ctx = ctx
					}
					reader, err = newJXRSpatialRows(ctx, st.data, &local, st.tileRow*st.tileCols+col)
				}
				if err != nil {
					return 0, 0, 0, 0, err
				}
				st.readers[col] = reader
			}
			st.activeTileRow = st.tileRow
		}
		cnt = min(st.bandRows, int(h.rows[st.tileRow+1])-st.nextRead)
		if st.tileCols > 1 {
			w := resolveJXRWorkers(st.maxWorkers, st.tileCols)
			if err := runJXRWorkers(ctx, w, st.tileCols, func(runCtx context.Context, col int) error {
				reader := st.readers[col]
				jxrBindReaderContext(reader, runCtx)
				defer jxrBindReaderContext(reader, nil)
				colStart := int(h.columns[col])
				colEnd := int(h.columns[col+1])
				for r := range cnt {
					rowBase := (rawWriteStart + r) * st.width
					if err := reader.readRow(runCtx, &st.rawBand, rowBase+colStart); err != nil {
						return err
					}
					if err := st.rawBand.primary.inverseFirstRange(runCtx, &st.rowHeader, rowBase+colStart, rowBase+colEnd); err != nil {
						return err
					}
					if st.rawBand.alpha != nil {
						if err := st.rawBand.alpha.inverseFirstRange(runCtx, &st.rowHeader, rowBase+colStart, rowBase+colEnd); err != nil {
							return err
						}
					}
				}
				return nil
			}); err != nil {
				return 0, 0, 0, 0, err
			}
		} else {
			if st.tileCols == 1 && st.tileRows == 1 && st.maxWorkers > 1 && st.height > st.bandRows && !st.prefetchOn && st.nextRead == 0 {
				st.rawAlt = jxrCoefficientImage{header: st.rowHeader, primary: newPooledJXRCoefficients(&s.primary, st.width*st.rawCap, h.longWord)}
				st.rawAlt.primary.enableHighDirty()
				if s.alpha != nil {
					inter := newPooledJXRCoefficients(s.alpha, st.width*st.rawCap, h.longWord)
					inter.enableHighDirty()
					st.rawAlt.alpha = &inter
				}
				st.prefetchOn = true
			}
			if st.prefetchActive {
				<-st.prefetchDone
				st.prefetchActive = false
				if st.prefetchCancel != nil {
					st.prefetchCancel()
					st.prefetchCancel = nil
				}
				if st.prefetchErr != nil {
					return 0, 0, 0, 0, st.prefetchErr
				}
				st.rawBand, st.rawAlt = st.rawAlt, st.rawBand
				if h.overlap == 2 {
					for _, pair := range [2][2]*jxrCoefficients{{&st.rawBand.primary, &st.rawAlt.primary}, {st.rawBand.alpha, st.rawAlt.alpha}} {
						dstP, srcP := pair[0], pair[1]
						if dstP == nil {
							continue
						}
						lowStride := st.width * dstP.plane.channels * 16
						highStride := st.width * dstP.plane.channels * 256
						dirtyStride := st.width * dstP.plane.channels
						copy(dstP.low[:2*lowStride], srcP.low[:2*lowStride])
						copy(dstP.high[highStride:2*highStride], srcP.high[highStride:2*highStride])
						copy(dstP.info[st.width:2*st.width], srcP.info[st.width:2*st.width])
						copy(dstP.highDirty[dirtyStride:2*dirtyStride], srcP.highDirty[dirtyStride:2*dirtyStride])
					}
				}
			} else {
				reader := st.readers[0]
				jxrBindReaderContext(reader, ctx)
				for r := range cnt {
					if err := reader.readRow(ctx, &st.rawBand, (rawWriteStart+r)*st.width); err != nil {
						jxrBindReaderContext(reader, nil)
						return 0, 0, 0, 0, err
					}
				}
				jxrBindReaderContext(reader, nil)
			}
			if st.prefetchOn && st.nextRead+cnt < st.height {
				nextCnt := min(st.bandRows, st.height-(st.nextRead+cnt))
				nextWrite := 0
				if h.overlap == 2 {
					nextWrite = 2
				}
				st.startPrefetch(st.baseCtx, nextWrite, nextCnt)
			}
			totalFirst := cnt * st.width
			firstStart := rawWriteStart * st.width
			for _, plane := range [2]*jxrCoefficients{&st.rawBand.primary, st.rawBand.alpha} {
				if plane == nil {
					continue
				}
				workers, chunk, tasks := jxrMacroChunkPlan(totalFirst, 16, st.maxWorkers)
				if workers > 1 {
					if err := runJXRWorkers(ctx, workers, tasks, func(runCtx context.Context, task int) error {
						start := firstStart + task*chunk
						return plane.inverseFirstRange(runCtx, &st.rowHeader, start, min(start+chunk, firstStart+totalFirst))
					}); err != nil {
						return 0, 0, 0, 0, err
					}
				} else if err := plane.inverseFirstRange(ctx, &st.rowHeader, firstStart, firstStart+totalFirst); err != nil {
					return 0, 0, 0, 0, err
				}
			}
		}
	}
	st.nextRead += cnt
	allRead := st.nextRead == st.height
	lowEmitEnd := rawWriteStart + cnt
	rawTotal := rawWriteStart + cnt
	if h.overlap == 2 {
		if !allRead {
			lowEmitEnd = rawTotal - 1
		}
		if lowEmitEnd <= lowEmitStart {
			return 0, 0, 0, 0, nil
		}
		if !allRead {
			for i, plane := range [2]*jxrCoefficients{&st.rawBand.primary, st.rawBand.alpha} {
				if plane == nil {
					continue
				}
				lowStride := st.width * plane.plane.channels * 16
				jxrSaveLowBottom2(st.seamLowTop[i], plane.low[(rawTotal-2)*lowStride:(rawTotal-1)*lowStride], st.width, plane.plane.channels, plane.plane.color)
				jxrSaveLowTop2(st.seamLowNext[i], plane.low[(rawTotal-1)*lowStride:rawTotal*lowStride], st.width, plane.plane.channels, plane.plane.color)
			}
		}
		lowHeader := st.frame.header
		lowHeader.height, lowHeader.top, lowHeader.bottom = uint64(rawTotal)*16, 0, 0
		st.rowEnds[1] = uint32(rawTotal)
		lowHeader.rows = st.rowEnds[:]
		lowCore := image.Rect(0, lowEmitStart, st.width, lowEmitEnd)
		lowEdges := [4]bool{true, st.emittedLow == 0, true, allRead}
		for _, plane := range [2]*jxrCoefficients{&st.rawBand.primary, st.rawBand.alpha} {
			if plane == nil {
				continue
			}
			plane.workers = st.maxWorkers
			if err := plane.filterWindowParallel(ctx, lowHeader, false, lowCore, lowEdges, false); err != nil {
				return 0, 0, 0, 0, err
			}
		}
	}
	newSamples := lowEmitEnd - lowEmitStart
	sampleEmitStart := 0
	if st.emittedSample > 0 {
		sampleEmitStart = 1
	}
	pendingSample := st.emittedLow - st.emittedSample
	sampleWriteStart := sampleEmitStart + pendingSample
	totalSecond := newSamples * st.width
	for i, srcPlane := range [2]*jxrCoefficients{&st.rawBand.primary, st.rawBand.alpha} {
		if srcPlane == nil {
			continue
		}
		dstPlane := [2]*jxrCoefficients{&st.sampleBand.primary, st.sampleBand.alpha}[i]
		srcView := jxrCoefficientRow(srcPlane, lowEmitStart*st.width, totalSecond)
		highStride := st.width * srcPlane.plane.channels * 256
		dstHigh := dstPlane.high[sampleWriteStart*highStride : (sampleWriteStart+newSamples)*highStride]
		if err := jxrInverseSecondIntoParallel(ctx, srcView, st.rowHeader, totalSecond, dstHigh, st.maxWorkers); err != nil {
			return 0, 0, 0, 0, err
		}
	}
	if h.overlap == 2 && !allRead {
		for i, plane := range [2]*jxrCoefficients{&st.rawBand.primary, st.rawBand.alpha} {
			if plane == nil {
				continue
			}
			lowStride := st.width * plane.plane.channels * 16
			highStride := st.width * plane.plane.channels * 256
			dirtyStride := st.width * plane.plane.channels
			if rawTotal-1 != 1 {
				copy(plane.low[lowStride:2*lowStride], plane.low[(rawTotal-1)*lowStride:rawTotal*lowStride])
				copy(plane.high[highStride:2*highStride], plane.high[(rawTotal-1)*highStride:rawTotal*highStride])
				copy(plane.info[st.width:2*st.width], plane.info[(rawTotal-1)*st.width:rawTotal*st.width])
				copy(plane.highDirty[dirtyStride:2*dirtyStride], plane.highDirty[(rawTotal-1)*dirtyStride:rawTotal*dirtyStride])
			}
			jxrRestoreLowTop2(plane.low[lowStride:2*lowStride], st.seamLowNext[i], st.width, plane.plane.channels, plane.plane.color)
			jxrRestoreLowBottom2(plane.low[:lowStride], st.seamLowTop[i], st.width, plane.plane.channels, plane.plane.color)
		}
	}
	st.emittedLow += newSamples
	sampleTotal := sampleWriteStart + newSamples
	sampleEmitEnd := sampleTotal
	if !allRead {
		sampleEmitEnd = sampleTotal - 1
	}
	if sampleEmitEnd <= sampleEmitStart {
		return 0, 0, 0, 0, nil
	}
	if !allRead {
		for i, plane := range [2]*jxrCoefficients{&st.sampleBand.primary, st.sampleBand.alpha} {
			if plane == nil {
				continue
			}
			highStride := st.width * plane.plane.channels * 256
			jxrSaveSampleBottom2(st.seamSampleTop[i], plane.high[(sampleTotal-2)*highStride:(sampleTotal-1)*highStride], st.width, plane.plane.channels, plane.plane.color)
			jxrSaveSampleTop2(st.seamSampleNext[i], plane.high[(sampleTotal-1)*highStride:sampleTotal*highStride], st.width, plane.plane.channels, plane.plane.color)
		}
	}
	sampleHeader := st.frame.header
	sampleHeader.height, sampleHeader.top, sampleHeader.bottom = uint64(sampleTotal)*16, 0, 0
	st.rowEnds[1] = uint32(sampleTotal)
	sampleHeader.rows = st.rowEnds[:]
	sampleCore := image.Rect(0, sampleEmitStart, st.width, sampleEmitEnd)
	sampleEdges := [4]bool{true, st.emittedSample == 0, true, allRead}
	for _, plane := range [2]*jxrCoefficients{&st.sampleBand.primary, st.sampleBand.alpha} {
		if plane == nil {
			continue
		}
		plane.workers = st.maxWorkers
		if err := plane.filterWindowParallel(ctx, sampleHeader, true, sampleCore, sampleEdges, false); err != nil {
			return 0, 0, 0, 0, err
		}
	}
	return sampleEmitStart, sampleEmitEnd - sampleEmitStart, st.emittedSample, sampleTotal, nil
}

// rotateSeam 在当前批发射完成后滚存接缝样本行并推进已发射宏块行计数
// 入参: sampleTotal 本批样本缓冲总行数, emitCount 本批已发射行数
func (st *jxrSoftBandState) rotateSeam(sampleTotal, emitCount int) {
	if st.nextRead != st.height {
		for i, plane := range [2]*jxrCoefficients{&st.sampleBand.primary, st.sampleBand.alpha} {
			if plane == nil {
				continue
			}
			highStride := st.width * plane.plane.channels * 256
			if sampleTotal-1 != 1 {
				copy(plane.high[highStride:2*highStride], plane.high[(sampleTotal-1)*highStride:sampleTotal*highStride])
			}
			jxrRestoreSampleTop2(plane.high[highStride:2*highStride], st.seamSampleNext[i], st.width, plane.plane.channels, plane.plane.color)
			jxrRestoreSampleBottom2(plane.high[:highStride], st.seamSampleTop[i], st.width, plane.plane.channels, plane.plane.color)
		}
	}
	st.emittedSample += emitCount
}

// decodeRowsSoftTilesParallel 对大分辨率软瓦片及重叠流式单流或双流图像执行行带级并发解码与接缝流水线直写
// 入参: ctx Context, target 独占完整原生输出图像, frame 全宽重建几何视图, maxWorkers 并发上限
// 返回: bool 是否已由流水线并行路径完成, error 解码、数值或取消错误
func (d *Decoder) decodeRowsSoftTilesParallel(ctx context.Context, target *Raster, frame *jxrStream, maxWorkers int) (bool, error) {
	source := &d.source
	s := &source.primary
	h := &s.header
	channels := max(3, s.primary.channels, source.container.format.channels)
	bounds := target.Bounds()
	transform := uint8(source.container.transform)
	var primaryOnly jxrRasterSource
	if source.alpha != nil {
		primaryOnly = *source
		primaryOnly.alpha = nil
		primaryOnly.container.format.alpha = false
	}
	var alphaPlane *jxrPlane
	var alphaRowHeader jxrHeader
	if source.alpha != nil {
		alphaPlane = source.alpha.separateAlphaPlane()
		alphaFrame := jxrRowReconstructionStream(source.alpha)
		alphaRowHeader = alphaFrame.header
		alphaRowHeader.height, alphaRowHeader.top, alphaRowHeader.bottom, alphaRowHeader.rows = 16, 0, 0, jxrSingleRow[:]
	}
	return decodeSoftTilesParallelCore(ctx, s, source.alpha, source.container.image, source.container.alpha, frame, maxWorkers, func(runCtx context.Context, rowHeader *jxrHeader, views []jxrComponentView, alpha *jxrComponentView, macroY, rowWorkers int) error {
		outSrc := source
		rowAlpha := alpha
		if source.alpha != nil {
			outSrc = &primaryOnly
			rowAlpha = nil
		}
		localOut := jxrRegionRowOutput{source: outSrc, target: target, region: bounds, width: int(h.width), height: int(h.height), workers: rowWorkers, transform: transform}
		if channels <= len(localOut.valueBuf) {
			localOut.values = localOut.valueBuf[:channels]
			localOut.codes = localOut.codeBuf[:channels]
		} else {
			var pixelPool *jxrPixelScratch
			localOut.values, localOut.codes, pixelPool = getJXRPixelScratch(channels)
			defer putJXRPixelScratch(pixelPool)
		}
		if err := localOut.copy(runCtx, rowHeader, views, rowAlpha, macroY); err != nil {
			return err
		}
		if source.alpha != nil && alpha != nil {
			return jxrCopySeparateAlphaBandRow(runCtx, target, source, &alphaRowHeader, alphaPlane, alpha, macroY)
		}
		return nil
	})
}

// decodeSoftTilesParallelCore 执行软瓦片及重叠流式单流或独立透明度双流多宏块行并行引擎并通过回调发射就绪行
// 入参: ctx Context, primary 主码流描述, alpha 可选独立透明度码流描述, primaryData 主码流内存切片, alphaData 独立透明度内存切片, frame 主全宽重建几何视图, maxWorkers 并发上限, emit 单行样本发射回调
// 返回: bool 是否已由流水线并行路径完成, error 解码、数值或取消错误
func decodeSoftTilesParallelCore(ctx context.Context, primary, alpha *jxrStream, primaryData, alphaData []byte, frame *jxrStream, maxWorkers int, emit jxrBandRowEmitFunc) (bool, error) {
	h := &primary.header
	tileCols, tileRows := len(h.columns)-1, len(h.rows)-1
	if tileCols < 1 || tileRows < 1 {
		return false, nil
	}
	width, height := int(frame.header.columns[1]), int(frame.header.rows[1])
	if width < 1 || height < 2 {
		return false, nil
	}
	if tileCols == 1 && tileRows == 1 && uint64(width)*uint64(height) < 256 {
		return false, nil
	}
	bandRows := min(16, height)
	if tileRows > 1 && maxWorkers > tileCols {
		firstTileH := int(h.rows[1] - h.rows[0])
		maxTileRows, maxBand := 4, 48
		if tileCols == 1 {
			maxTileRows, maxBand = 8, 128
		}
		wantTileRows := min(tileRows, min(maxTileRows, (maxWorkers+tileCols-1)/tileCols))
		if firstTileH > 0 {
			bandRows = min(height, min(maxBand, max(16, firstTileH*wantTileRows)))
		}
	}
	if bandRows < 2 {
		return false, nil
	}
	pWorkers := maxWorkers
	pStream := *primary
	var aState *jxrSoftBandState
	if alpha != nil {
		aWorkers := max(1, maxWorkers/3)
		pWorkers = max(1, maxWorkers-aWorkers)
		if pStream.input != nil {
			pStream.input = cloneJXRReaderAt(pStream.input)
		}
		aStream := *alpha
		if aStream.input != nil {
			aStream.input = cloneJXRReaderAt(aStream.input)
		}
		aFrame := jxrRowReconstructionStream(&aStream)
		aState = newJXRSoftBandState(ctx, &aStream, alphaData, &aFrame, bandRows, aWorkers)
		defer aState.release()
	}
	pState := newJXRSoftBandState(ctx, &pStream, primaryData, frame, bandRows, pWorkers)
	defer pState.release()
	for pState.nextRead < height {
		if err := ctx.Err(); err != nil {
			return true, err
		}
		var (
			pStart, pCount, pBase, pTotal int
			aStart, aCount, aBase, aTotal int
			pErr, aErr                    error
		)
		if aState == nil {
			pStart, pCount, pBase, pTotal, pErr = pState.advanceBand(ctx)
			if pErr != nil {
				return true, pErr
			}
		} else {
			runCtx, cancel := context.WithCancel(ctx)
			var wg sync.WaitGroup
			wg.Add(2)
			go func() {
				defer wg.Done()
				pStart, pCount, pBase, pTotal, pErr = pState.advanceBand(runCtx)
				if pErr != nil {
					cancel()
				}
			}()
			go func() {
				defer wg.Done()
				aStart, aCount, aBase, aTotal, aErr = aState.advanceBand(runCtx)
				if aErr != nil {
					cancel()
				}
			}()
			wg.Wait()
			cancel()
			if pErr != nil {
				return true, pErr
			}
			if aErr != nil {
				return true, aErr
			}
			if aCount != pCount || aBase != pBase {
				return true, fmt.Errorf("%w: JPEG XR separate alpha band alignment", ErrInvalid)
			}
		}
		if pCount <= 0 {
			continue
		}
		emitBandRow := func(runCtx context.Context, r, rowWorkers int) error {
			var viewBuf [17]jxrComponentView
			pSlot := pStart + r
			rowPrimary := jxrCoefficientRow(&pState.sampleBand.primary, pSlot*pState.width, pState.width)
			rowViews := rowPrimary.componentViewsStorage(&pState.rowHeader, true, viewBuf[:16:16])
			var rowAlpha *jxrComponentView
			if aState != nil {
				aSlot := aStart + r
				aPlane := aState.sampleBand.alpha
				if aPlane == nil {
					aPlane = &aState.sampleBand.primary
				}
				aCoeff := jxrCoefficientRow(aPlane, aSlot*aState.width, aState.width)
				aViews := aCoeff.componentViewsStorage(&aState.rowHeader, true, viewBuf[16:17:17])
				rowAlpha = &aViews[0]
			} else if pState.sampleBand.alpha != nil {
				aCoeff := jxrCoefficientRow(pState.sampleBand.alpha, pSlot*pState.width, pState.width)
				aViews := aCoeff.componentViewsStorage(&pState.rowHeader, true, viewBuf[16:17:17])
				rowAlpha = &aViews[0]
			}
			return emit(runCtx, &pState.rowHeader, rowViews, rowAlpha, pBase+r, rowWorkers)
		}
		if w := resolveJXRWorkers(maxWorkers, pCount); w > 1 {
			if err := runJXRWorkers(ctx, w, pCount, func(runCtx context.Context, r int) error {
				return emitBandRow(runCtx, r, 1)
			}); err != nil {
				return true, err
			}
		} else {
			for r := range pCount {
				if err := emitBandRow(ctx, r, maxWorkers); err != nil {
					return true, err
				}
			}
		}
		pState.rotateSeam(pTotal, pCount)
		if aState != nil {
			aState.rotateSeam(aTotal, aCount)
		}
	}
	return true, ctx.Err()
}

// DecodeStrips 单遍推进首图有效包并以固定邻行与单条可复用原生行带输出，不分配整幅系数或样本图
// 成功返回前校验全部有效包且不触发ICC转换，已回调行带在后续出错或取消时不回滚，NewDecoderAt按需读取
// 入参: ctx Context，nil采用Background, write 同步行带消费者，不得重入当前Decoder
// 返回: error 数据、能力、资源、关闭、读取、取消或消费者错误
func (d *Decoder) DecodeStrips(ctx context.Context, write RasterStripWriter) error {
	if d == nil {
		return ErrClosed
	}
	if ctx == nil {
		ctx = context.Background()
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if write != nil {
		userWrite := write
		write = func(cbCtx context.Context, region image.Rectangle, source *Raster) error {
			if err := userWrite(cbCtx, region, source); err != nil {
				return jxrCallbackError{err: err}
			}
			return nil
		}
	}
	return wrapJXRError("Decoder.DecodeStrips", d.decodeStripsLocked(ctx, write))
}

// decodeStripsLocked 在持锁状态下预检总容量和原生网格，创建一次熵行状态并同步推进最终样本消费者
// 入参: ctx 已规范化Context, write 同步消费者
// 返回: error 数据、能力、资源、关闭、读取、取消或消费者错误
func (d *Decoder) decodeStripsLocked(ctx context.Context, write RasterStripWriter) error {
	if d.closed {
		return ErrClosed
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if write == nil || len(d.data) == 0 {
		return fmt.Errorf("%w: JPEG XR strip consumer", ErrInvalid)
	}
	if d.source.container.uncompressed {
		return d.decodeUncompressedStripsLocked(ctx, write)
	}
	plan, err := d.planStrips(ctx)
	if err != nil {
		return err
	}
	return d.walkStrips(ctx, write, plan)
}

// planStrips 在读取熵包前校验行网格并构造复用行带布局
// 入参: ctx Context
// 返回: jxrStripPlan 行带布局, error 网格、能力或取消错误
func (d *Decoder) planStrips(ctx context.Context) (jxrStripPlan, error) {
	var plan jxrStripPlan
	if err := ctx.Err(); err != nil {
		return plan, err
	}
	source := &d.source
	s := &source.primary
	h := &s.header
	for _, stream := range [2]*jxrStream{s, source.alpha} {
		if stream != nil {
			if len(stream.header.columns) < 2 || len(stream.header.rows) < 2 {
				return plan, fmt.Errorf("%w: JPEG XR strip geometry", ErrUnsupported)
			}
		}
	}
	if color := source.container.format.color; color == 1 || color == 2 {
		if s.primary.color != color || h.left%2 != 0 || color == 1 && h.top%2 != 0 {
			return plan, fmt.Errorf("%w: JPEG XR native strip sampling alignment", ErrUnsupported)
		}
	}
	for _, component := range d.info.Components {
		if component.XStep == 0 || component.YStep == 0 || d.info.Bounds.Dx()%int(component.XStep) != 0 || d.info.Bounds.Dy()%int(component.YStep) != 0 {
			return plan, fmt.Errorf("%w: JPEG XR strip sampling grid", ErrUnsupported)
		}
	}
	transform := uint8(source.container.transform)
	region := jxrRegionPosition(image.Rect(0, 0, int(h.width), min(16, int(h.height))), int(h.width), int(h.height), transform)
	info, err := jxrRegionInfo(d.info, region)
	if err != nil {
		return plan, err
	}
	plan.info = info
	return plan, ctx.Err()
}

// walkStrips 按行布局推进所有有效包，不重复预检或在失败后切换解码策略
// 入参: ctx Context, write 同步行带消费者, plan 同一解码器的有效行布局
// 返回: error 数据、读取、取消或消费者错误
func (d *Decoder) walkStrips(ctx context.Context, write RasterStripWriter, plan jxrStripPlan) error {
	source := &d.source
	s := &source.primary
	h := &s.header
	cache, err := acquireJXRStripCache(ctx, plan.info)
	if err != nil {
		return err
	}
	defer cache.release()
	channels := max(3, s.primary.channels, source.container.format.channels)
	compCount := len(plan.info.Components)
	output := jxrStripRowOutput{write: write, cache: &cache.raster, output: jxrRegionRowOutput{source: source, width: int(h.width), height: int(h.height), transform: uint8(source.container.transform)}}
	if compCount <= len(output.compBuf) {
		output.components = output.compBuf[:compCount]
		output.planes = output.planeBuf[:compCount]
	} else {
		output.components = make([]ComponentInfo, compCount)
		output.planes = make([]imageComponents, compCount)
	}
	if channels <= len(output.output.valueBuf) {
		output.output.values = output.output.valueBuf[:channels]
		output.output.codes = output.output.codeBuf[:channels]
	} else {
		var pixelPool *jxrPixelScratch
		output.output.values, output.output.codes, pixelPool = getJXRPixelScratch(channels)
		defer putJXRPixelScratch(pixelPool)
	}
	if source.alpha != nil {
		primary := *source
		primary.alpha = nil
		primary.container.format.alpha = false
		output.output.source = &primary
	}
	d.bindInputContext(ctx)
	defer d.bindInputContext(nil)
	reader, err := newJXRStreamRows(ctx, source.container.image, s)
	if err != nil {
		return err
	}
	defer releaseJXRRowReader(reader)
	if source.alpha != nil {
		alphaReader, err := newJXRStreamRows(ctx, source.container.alpha, source.alpha)
		if err != nil {
			return err
		}
		defer releaseJXRRowReader(alphaReader)
		rows, err := newJXRReconstructedRows(ctx, source.alpha, alphaReader)
		if err != nil {
			return err
		}
		defer rows.release()
		output.alpha = &jxrStripAlphaRows{source: source.alpha, rows: rows, row: -1, number: source.container.format.number}
	}
	emit := jxrReconstructedRow(output.copy)
	var samples *jxrUpsampleRows
	frame := jxrRowReconstructionStream(s)
	if jxrUpsampleRowWork(&frame) != 0 {
		samples, err = newJXRUpsampleRows(ctx, &frame)
		if err != nil {
			return err
		}
		defer samples.release()
		emit = func(ctx context.Context, h *jxrHeader, views []jxrComponentView, alpha *jxrComponentView, row int) error {
			return samples.accept(ctx, jxrSampleRowOutput{strip: &output}, h, views, alpha, row)
		}
	}
	if err := walkJXRReconstructedRows(ctx, s, reader, emit); err != nil {
		return err
	}
	if samples != nil {
		if err := samples.finish(ctx, jxrSampleRowOutput{strip: &output}); err != nil {
			return err
		}
	}
	if output.alpha != nil {
		for output.alpha.rows.nextRow < output.alpha.rows.height {
			if _, _, err := output.alpha.rows.next(ctx); err != nil {
				return err
			}
		}
	}
	return ctx.Err()
}

// copy 复用独立行带描述及样本容量，转换完成后才调用消费者，并在返回后撤销临时Raster外壳
// 入参: ctx Context, h 最终样本窗口, views 主分量样本, alpha 透明度, row 原始宏块行号
// 返回: error 转换、网格、取消或消费者错误
func (output *jxrStripRowOutput) copy(ctx context.Context, h *jxrHeader, views []jxrComponentView, alpha *jxrComponentView, row int) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	s := &output.output.source.primary
	first, last := max(0, row*16-int(s.header.top)), min(int(s.header.height), (row+1)*16-int(s.header.top))
	if first >= last {
		return ctx.Err()
	}
	region := jxrRegionPosition(image.Rect(0, first, int(s.header.width), last), output.output.width, output.output.height, output.output.transform)
	output.view = *output.cache
	output.view.info.Bounds = image.Rect(0, 0, region.Dx(), region.Dy())
	output.view.info.Components = output.components
	output.view.planes = output.planes
	for index, component := range output.cache.info.Components {
		if region.Dx()%int(component.XStep) != 0 || region.Dy()%int(component.YStep) != 0 {
			output.view = Raster{}
			return fmt.Errorf("%w: JPEG XR strip component alignment", ErrInvalid)
		}
		component.Bounds = image.Rect(0, 0, region.Dx()/int(component.XStep), region.Dy()/int(component.YStep))
		output.components[index] = component
		plane := output.cache.planes[index]
		count := component.Bounds.Dx() * component.Bounds.Dy()
		if count > len(plane.values)+len(plane.words) {
			return fmt.Errorf("%w: JPEG XR strip view capacity", ErrInvalid)
		}
		clear(plane.values)
		clear(plane.words)
		plane.bounds = component.Bounds
		if len(plane.values) != 0 {
			plane.values = plane.values[:count]
		} else {
			plane.words = plane.words[:count]
		}
		output.planes[index] = plane
	}
	output.output.target, output.output.region = &output.view, region
	if err := output.output.copy(ctx, h, views, alpha, row); err != nil {
		output.view = Raster{}
		return err
	}
	if output.alpha != nil {
		if err := output.alpha.copy(ctx, &output.output, first, last); err != nil {
			output.view = Raster{}
			return err
		}
	}
	err := output.write(ctx, region, &output.view)
	output.view = Raster{}
	if err != nil {
		return err
	}
	return ctx.Err()
}

// copy 将独立透明度按其自身裁剪、位移和量化元数据转换到主流当前行带，最多保留一条借用最终行
// 入参: ctx Context, output 已转换主流行带, first, last 主图可见纵向范围
// 返回: error 透明度数据、数值、资源或取消错误
func (a *jxrStripAlphaRows) copy(ctx context.Context, output *jxrRegionRowOutput, first, last int) error {
	var storage [1]jxrComponentView
	for y := first; y < last; y++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		wanted := (y + int(a.source.header.top)) / 16
		for a.row < wanted {
			state, row, err := a.rows.next(ctx)
			if err != nil {
				return err
			}
			a.state, a.row = state, row
		}
		if a.row != wanted || a.state == nil {
			return fmt.Errorf("%w: JPEG XR strip alpha pairing", ErrInvalid)
		}
		plane := a.state.alpha
		if plane == nil {
			plane = &a.state.primary
		}
		views := plane.componentViewsStorage(&a.state.header, true, storage[:])
		sy := (y+int(a.source.header.top))%16 + int(a.state.header.top)
		dstPlane := &output.target.planes[len(output.target.planes)-1]
		if output.transform == 0 && dstPlane.words == nil && output.region.Min.X == 0 && output.region.Dx() == output.width && y >= output.region.Min.Y && y < output.region.Max.Y {
			if aSpec, ok := makeJXRUnsignedFastSpec(&a.state.header, &plane.plane, a.number, 1, true); ok {
				if aLayout, ok := checkJXRUnsignedViews(views, 1, int(a.source.header.left), sy, output.width, 1); ok {
					rowOff := (y - output.region.Min.Y) * output.region.Dx()
					aLeft := int(a.source.header.left)
					for start := 0; start < output.width; start += 1024 {
						if start > 0 {
							if err := ctx.Err(); err != nil {
								return err
							}
						}
						seg := min(1024, output.width-start)
						if err := jxrWriteUnsignedPlanarRow(&aSpec, aLayout, sy, aLeft+start, seg, dstPlane.values[rowOff+start:], nil, nil, nil); err != nil {
							return err
						}
					}
					continue
				}
			}
		}
		for x := range output.width {
			if x&1023 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			values := [1]int64{views[0].at(x+int(a.source.header.left), sy)}
			var codes [1]uint32
			if _, err := jxrRasterBitsComponents(&a.state.header, &plane.plane, a.number, values[:], true, codes[:]); err != nil {
				return err
			}
			px, py := jxrRasterPosition(x, y, output.width, output.height, output.transform)
			at := (py-output.region.Min.Y)*output.region.Dx() + px - output.region.Min.X
			dstPlane.storeBits(at, codes[0])
		}
	}
	return ctx.Err()
}

// release 归还空间行读取器持有的池化预测行、宏块工作区及结构体本身
func (r *jxrSpatialRows) release() {
	if r == nil {
		return
	}
	pooled := r.pooled
	for i := range r.rows {
		putJXRTileRow(r.rows[i])
		putJXRDecodedMacro(r.scratch[i])
	}
	r.bits = jxrBits{}
	r.quant = [2]jxrTileQuant{}
	r.quantList = [2][2][]uint8{}
	r.rows = [2]*jxrTileRow{}
	r.scratch = [2]*jxrDecodedMacro{}
	r.pooled = false
	if pooled {
		jxrSpatialRowsPool.Put(r)
	}
}

// readRow 按原包顺序读取一宏块行，保留未反量化预测值并覆盖调用方指定的系数行
// 入参: ctx Context, target 单行或整图系数目标, start 目标首宏块下标
// 返回: error 数据、目标容量、数值或取消错误，末行同时校验包尾对齐
func (r *jxrSpatialRows) readRow(ctx context.Context, target *jxrCoefficientImage, start int) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if r.next >= r.height || start < 0 {
		return fmt.Errorf("%w: JPEG XR spatial row sequence", ErrInvalid)
	}
	planes := [2]*jxrCoefficients{&target.primary, target.alpha}
	var highCleared [2]bool
	for i, p := range planes {
		if p == nil {
			if r.channels[i] != 0 {
				return fmt.Errorf("%w: JPEG XR spatial row missing plane", ErrInvalid)
			}
			continue
		}
		if p.plane.channels < 1 || p.plane.channels != r.channels[i] || start > len(p.info)-r.width || len(p.low)/(16*p.plane.channels) < start+r.width || len(p.high)/(256*p.plane.channels) < start+r.width {
			return fmt.Errorf("%w: JPEG XR spatial row coefficient storage", ErrInvalid)
		}
		clear(p.info[start : start+r.width])
		clear(p.low[start*16*p.plane.channels : (start+r.width)*16*p.plane.channels])
		if !p.highOnce && p.highDirty == nil {
			clear(p.high[start*256*p.plane.channels : (start+r.width)*256*p.plane.channels])
			highCleared[i] = true
		}
		r.rows[i].startRow()
	}
	for x := range r.width {
		if x > 0 && x&63 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		for i, p := range planes {
			if p == nil {
				continue
			}
			row, q := r.rows[i], &r.quant[i]
			m := jxrMacroContext{at: start + x, firstColumn: x == 0, firstRow: r.next == 0, reset: x%16 == 0, adapt: x == r.width-1 || x%16 == 0, left: &row.left, top: &row.top[x], corner: &row.corner}
			info := &p.info[m.at]
			if p.plane.bands != 3 {
				if q.lpCount > 1 && !q.useDC {
					info.lpIndex = uint8(readJXRQPIndex(&r.bits, q.lpCount))
				}
				if p.plane.bands < 2 {
					if q.useLP {
						info.hpIndex = info.lpIndex
					} else if q.hpCount > 1 {
						info.hpIndex = uint8(readJXRQPIndex(&r.bits, q.hpCount))
					}
				}
			}
			current := &row.current
			if err := p.readDC(&r.bits, &r.dc[i], q, m, &current.low, r.scratch[i]); err != nil {
				return err
			}
			if p.plane.bands != 3 {
				if err := p.readLP(&r.bits, &r.lp[i], q, m, &current.low, r.scratch[i]); err != nil {
					return err
				}
			}
			effective := max(p.plane.bands, uint8(r.decodeBand))
			if p.plane.bands < 2 {
				if err := p.readHP(&r.bits, &r.hp[i], m, true, r.trim, row.residual, current.pattern, highCleared[i]); err != nil {
					return err
				}
				if effective <= 1 {
					if effective == 1 && p.plane.bands == 0 {
						stripJXRFlexbits(&p.plane, info.bits, p.highMacro(m.at))
					}
					if err := p.finishHighComponents(m.at, q, r.scratch[i].low); err != nil {
						return err
					}
				} else {
					p.clearHighDirtyMacro(m.at)
				}
			}
			if effective == 3 && p.plane.bands != 3 {
				low := p.lowMacro(m.at)
				for ch := range p.plane.channels {
					clear(low[ch*16+1 : (ch+1)*16])
				}
			}
			if err := row.advance(x, current); err != nil {
				return err
			}
		}
	}
	r.next++
	if r.next == r.height {
		r.bits.align(true)
	}
	return r.bits.err
}

// release 归还频率行读取器持有的全部频带预测行、宏块工作区及结构体本身
func (r *jxrFrequencyRows) release() {
	if r == nil {
		return
	}
	pooled := r.pooled
	for band := range r.rows {
		for i := range r.rows[band] {
			putJXRTileRow(r.rows[band][i])
		}
	}
	for i := range r.scratch {
		putJXRDecodedMacro(r.scratch[i])
	}
	r.bits = [4]jxrBits{}
	r.quant = [2]jxrTileQuant{}
	r.quantList = [2][2][]uint8{}
	r.rows = [3][2]*jxrTileRow{}
	r.scratch = [2]*jxrDecodedMacro{}
	r.pooled = false
	if pooled {
		jxrFrequencyRowsPool.Put(r)
	}
}

// readRow 依次恢复当前宏块行的各频带，各频带预测缓存不与其他频带或反变换后的目标混用
// 入参: ctx Context, target 单行或环形系数目标, start 目标首宏块下标
// 返回: error 数据、目标容量、数值或取消错误，末行校验所有包尾对齐
func (r *jxrFrequencyRows) readRow(ctx context.Context, target *jxrCoefficientImage, start int) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if target == nil || r.next >= r.height || start < 0 {
		return fmt.Errorf("%w: JPEG XR frequency row sequence", ErrInvalid)
	}
	planes := [2]*jxrCoefficients{&target.primary, target.alpha}
	var highCleared [2]bool
	for i, p := range planes {
		if p == nil {
			if r.channels[i] != 0 {
				return fmt.Errorf("%w: JPEG XR frequency row missing plane", ErrInvalid)
			}
			continue
		}
		if p.plane.channels < 1 || p.plane.channels != r.channels[i] || p.plane.bands != r.bands[i] || start > len(p.info)-r.width || len(p.low)/(16*p.plane.channels) < start+r.width || len(p.high)/(256*p.plane.channels) < start+r.width {
			return fmt.Errorf("%w: JPEG XR frequency row coefficient storage", ErrInvalid)
		}
		clear(p.info[start : start+r.width])
		clear(p.low[start*16*p.plane.channels : (start+r.width)*16*p.plane.channels])
		if !p.highOnce && p.highDirty == nil {
			clear(p.high[start*256*p.plane.channels : (start+r.width)*256*p.plane.channels])
			highCleared[i] = true
		}
	}
	for band := range r.count {
		b := &r.bits[band]
		if band < 3 {
			for _, row := range r.rows[band] {
				if row != nil {
					row.startRow()
				}
			}
		}
		for x := range r.width {
			if x > 0 && x&63 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			for i, p := range planes {
				if p == nil || band >= 4-int(p.plane.bands) {
					continue
				}
				at, q := start+x, &r.quant[i]
				info := &p.info[at]
				if band == 3 {
					if err := refineJXRHigh(b, &p.plane, info.bits, r.trim, p.highMacro(at)); err != nil {
						return err
					}
					p.markHighDirtyBlocks(at, info.bits, r.trim)
					if err := p.finishHighComponents(at, q, r.scratch[i].low); err != nil {
						return err
					}
					continue
				}
				row := r.rows[band][i]
				m := jxrMacroContext{at: at, firstColumn: x == 0, firstRow: r.next == 0, reset: x%16 == 0, adapt: x == r.width-1 || x%16 == 0, left: &row.left, top: &row.top[x], corner: &row.corner}
				current := &row.current
				var err error
				switch band {
				case 0:
					err = p.readDC(b, &r.dc[i], q, m, &current.low, r.scratch[i])
					if err == nil && r.count == 1 && p.plane.bands != 3 {
						err = p.storeDCComponents(at, q, r.scratch[i].dc)
					}
				case 1:
					if q.lpCount > 1 && !q.useDC {
						info.lpIndex = uint8(readJXRQPIndex(b, q.lpCount))
					}
					err = p.readLP(b, &r.lp[i], q, m, &current.low, r.scratch[i])
				case 2:
					if q.useLP {
						info.hpIndex = info.lpIndex
					} else if q.hpCount > 1 {
						info.hpIndex = uint8(readJXRQPIndex(b, q.hpCount))
					}
					err = p.readHP(b, &r.hp[i], m, false, 0, row.residual, current.pattern, highCleared[i])
					if err == nil && (p.plane.bands == 1 || p.plane.bands == 0 && r.count == 3) {
						err = refineJXRHigh(b, &p.plane, info.bits, 15, p.highMacro(at))
						if err == nil {
							err = p.finishHighComponents(at, q, r.scratch[i].low)
						}
					}
				}
				if err != nil {
					return err
				}
				if err := row.advance(x, current); err != nil {
					return err
				}
			}
		}
	}
	r.next++
	if r.next == r.height {
		for band := range r.count {
			if band == 3 && !r.flexValid {
				continue
			}
			r.bits[band].align(true)
			if r.bits[band].err != nil {
				return r.bits[band].err
			}
		}
	}
	return ctx.Err()
}

// release 归还行重建游标持有的全部池化系数缓冲及结构体本身
func (r *jxrReconstructedRows) release() {
	if r == nil {
		return
	}
	pooled := r.pooled
	if r.pipeline != nil {
		r.pipeline.release()
	} else {
		r.raw.release()
	}
	*r = jxrReconstructedRows{}
	if pooled {
		jxrReconstructedRowsPool.Put(r)
	}
}

// next 推进到下一最终行，借用结果仅在下次推进前有效，最后两行只执行一次真实末边界刷新
// 入参: ctx Context
// 返回: *jxrCoefficientImage 最终样本窗口, int 原宏块行号, error 完结时为io.EOF，其他错误立即停止
func (r *jxrReconstructedRows) next(ctx context.Context) (*jxrCoefficientImage, int, error) {
	if err := ctx.Err(); err != nil {
		return nil, 0, err
	}
	if r.nextRow >= r.height {
		return nil, 0, io.EOF
	}
	row := r.nextRow
	if p := r.pipeline; p != nil {
		for r.read < min(r.height, row+3) {
			y := r.read
			if err := r.reader.readRow(ctx, &p.raw, (y%3)*p.width); err != nil {
				return nil, 0, err
			}
			if err := p.inverseFirst(ctx, y); err != nil {
				return nil, 0, err
			}
			if y > 0 {
				if err := p.inverseSecond(ctx, y-1); err != nil {
					return nil, 0, err
				}
			}
			r.read++
		}
		if row >= r.height-2 && !r.flushed {
			if err := p.inverseSecond(ctx, r.height-1); err != nil {
				return nil, 0, err
			}
			r.flushed = true
		}
		state, err := p.outputRow(ctx, row)
		if err != nil {
			return nil, 0, err
		}
		r.nextRow++
		return state, row, ctx.Err()
	}
	if err := r.reader.readRow(ctx, &r.raw, 0); err != nil {
		return nil, 0, err
	}
	for _, plane := range [2]*jxrCoefficients{&r.raw.primary, r.raw.alpha} {
		if plane == nil {
			continue
		}
		total := len(plane.info)
		if r.workers > 1 && total >= 32 {
			if err := jxrInverseBothParallel(ctx, plane, &r.raw.header, total, r.workers); err != nil {
				return nil, 0, err
			}
			continue
		}
		if err := plane.inverseFirstRange(ctx, &r.raw.header, 0, total); err != nil {
			return nil, 0, err
		}
		if err := plane.inverseSecondRange(ctx, &r.raw.header, 0, total); err != nil {
			return nil, 0, err
		}
	}
	r.nextRow++
	return &r.raw, row, ctx.Err()
}

// release 归还三组重叠邻行缓冲持有的池化系数切片及结构体本身
func (r *jxrInverseRows) release() {
	if r == nil {
		return
	}
	pooled := r.pooled
	r.raw.release()
	r.samples.release()
	r.work.release()
	*r = jxrInverseRows{}
	if pooled {
		jxrInverseRowsPool.Put(r)
	}
}

// inverseFirst 仅对刚读入的原始环形行执行首级逆变换，低通结果保留给相邻行后滤波
// 入参: ctx Context, row 全块宏块行号
// 返回: error 数值范围、行号或取消错误
func (r *jxrInverseRows) inverseFirst(ctx context.Context, row int) error {
	if row < 0 || row >= r.height {
		return fmt.Errorf("%w: JPEG XR inverse first row", ErrInvalid)
	}
	h := r.raw.header
	h.height, h.rows = 16, jxrSingleRow[:]
	for _, plane := range [2]*jxrCoefficients{&r.raw.primary, r.raw.alpha} {
		if plane == nil {
			continue
		}
		view := jxrCoefficientRow(plane, (row%3)*r.width, r.width)
		total := len(view.info)
		if r.workers > 1 && total >= 32 {
			if err := jxrInverseFirstParallel(ctx, view, h, total, r.workers); err != nil {
				return err
			}
			continue
		}
		if err := view.inverseFirstRange(ctx, &h, 0, total); err != nil {
			return err
		}
	}
	return ctx.Err()
}

// prepareWindow 复制目标行全部数据及跨越上下邻行边界所需的前后两行像素或低通系数到独立工作区，人工上下边缘不会冒充真实图像边缘
// 入参: ctx Context, row 全块宏块行号, samples 是否复制二级样本而非首级系数
// 返回: image.Rectangle 局部目标宏块行, [4]bool 左上右下真实边缘, error 行号或取消错误
func (r *jxrInverseRows) prepareWindow(ctx context.Context, row int, samples bool) (image.Rectangle, [4]bool, error) {
	if row < 0 || row >= r.height {
		return image.Rectangle{}, [4]bool{}, fmt.Errorf("%w: JPEG XR inverse row window", ErrInvalid)
	}
	first, last := max(0, row-1), min(r.height, row+2)
	top, bottom := 0, r.height
	if r.header.hardTiles {
		for tileRow := 0; tileRow+1 < len(r.header.rows); tileRow++ {
			if row < int(r.header.rows[tileRow+1]) {
				top, bottom = int(r.header.rows[tileRow]), int(r.header.rows[tileRow+1])
				break
			}
		}
		first, last = max(first, top), min(last, bottom)
		r.work.header.columns = r.header.columns
	}
	r.work.header.height, r.work.header.top, r.work.header.bottom = uint64((last-first)*16), 0, 0
	r.rowEnds[1] = uint32(last - first)
	r.work.header.rows = r.rowEnds[:]
	needNeighbors := r.header.overlap == 2 || (samples && r.header.overlap != 0)
	for i, target := range [2]*jxrCoefficients{&r.work.primary, r.work.alpha} {
		if target == nil {
			continue
		}
		source := [2]*jxrCoefficients{&r.raw.primary, r.raw.alpha}[i]
		if samples {
			source = [2]*jxrCoefficients{&r.samples.primary, r.samples.alpha}[i]
		}
		channels, color := source.plane.channels, source.plane.color
		for y := first; y < last; y++ {
			if err := ctx.Err(); err != nil {
				return image.Rectangle{}, [4]bool{}, err
			}
			stride := channels * 16 * r.width
			from, to := source.low, target.low
			if samples {
				stride *= 16
				from, to = source.high, target.high
			}
			if y == row {
				copy(to[(y-first)*stride:(y-first+1)*stride], from[(y%3)*stride:(y%3+1)*stride])
				continue
			}
			if !needNeighbors {
				continue
			}
			srcRow := from[(y%3)*stride : (y%3+1)*stride]
			dstRow := to[(y-first)*stride : (y-first+1)*stride]
			above := y < row
			if samples {
				jxrCopySampleNeighborRow(dstRow, srcRow, r.width, channels, color, above)
			} else {
				jxrCopyLowNeighborRow(dstRow, srcRow, r.width, channels, color, above)
			}
		}
	}
	return image.Rect(0, row-first, r.width, row-first+1), [4]bool{true, first == top, true, last == bottom}, nil
}

// inverseSecond 在首级邻行可用后恢复目标行样本，结果直接写入独立样本环等待二级后滤波
// 入参: ctx Context, row 全块宏块行号
// 返回: error 邻域、数值范围或取消错误
func (r *jxrInverseRows) inverseSecond(ctx context.Context, row int) error {
	core, edges, err := r.prepareWindow(ctx, row, false)
	if err != nil {
		return err
	}
	h := r.work.header
	for i, plane := range [2]*jxrCoefficients{&r.work.primary, r.work.alpha} {
		if plane == nil {
			continue
		}
		if r.header.overlap == 2 {
			if r.workers > 1 {
				plane.workers = r.workers
				if err := plane.filterWindowParallel(ctx, h, false, core, edges, false); err != nil {
					return err
				}
			} else if err := plane.filterWindow(ctx, &h, false, core, edges, false); err != nil {
				return err
			}
		}
		raw := [2]*jxrCoefficients{&r.raw.primary, r.raw.alpha}[i]
		view := jxrCoefficientRow(plane, core.Min.Y*r.width, r.width)
		original := jxrCoefficientRow(raw, (row%3)*r.width, r.width)
		view.high, view.info = original.high, original.info
		rowHeader := h
		rowHeader.height, rowHeader.rows = 16, jxrSingleRow[:]
		target := [2]*jxrCoefficients{&r.samples.primary, r.samples.alpha}[i]
		stride := r.width * plane.plane.channels * 256
		dstHigh := target.high[(row%3)*stride : (row%3+1)*stride]
		total := len(view.info)
		if r.workers > 1 && total >= 32 {
			if err := jxrInverseSecondIntoParallel(ctx, view, rowHeader, total, dstHigh, r.workers); err != nil {
				return err
			}
			continue
		}
		if err := view.inverseSecondRangeInto(ctx, &rowHeader, 0, total, dstHigh); err != nil {
			return err
		}
	}
	return ctx.Err()
}

// outputRow 在二级邻行可用后执行样本后滤波，返回的窗口视图仅在下一次状态操作前有效
// 入参: ctx Context, row 全块宏块行号
// 返回: *jxrCoefficientImage 已重建样本窗口，header.top指向目标行, error 邻域、数值范围或取消错误
func (r *jxrInverseRows) outputRow(ctx context.Context, row int) (*jxrCoefficientImage, error) {
	core, edges, err := r.prepareWindow(ctx, row, true)
	if err != nil {
		return nil, err
	}
	for _, plane := range [2]*jxrCoefficients{&r.work.primary, r.work.alpha} {
		if plane != nil {
			if r.workers > 1 {
				plane.workers = r.workers
				if err := plane.filterWindowParallel(ctx, r.work.header, true, core, edges, false); err != nil {
					return nil, err
				}
			} else if err := plane.filterWindow(ctx, &r.work.header, true, core, edges, false); err != nil {
				return nil, err
			}
		}
	}
	r.work.header.top = uint32(core.Min.Y * 16)
	return &r.work, ctx.Err()
}

// release 归还跨列分块行读取器当前持有的各列熵状态及结构体本身
func (r *jxrTileRows) release() {
	if r == nil {
		return
	}
	pooled := r.pooled
	for index := range r.readers {
		releaseJXRRowReader(r.readers[index])
	}
	*r = jxrTileRows{}
	if pooled {
		jxrTileRowsPool.Put(r)
	}
}

// tileRowRemaining 返回当前分块行自当前宏块行起剩余的连续宏块行数
// 返回: int 剩余行数，已达图像底部时为零
func (r *jxrTileRows) tileRowRemaining() int {
	if r.next >= r.height {
		return 0
	}
	row := r.tileRow
	for r.next >= int(r.source.header.rows[row+1]) {
		row++
	}
	return int(r.source.header.rows[row+1]) - r.next
}

// ensureTileRow 切换并初始化当前分块行对应的全部列读取器
// 入参: ctx Context, columns 分块列数
// 返回: error 读取、数据或取消错误
func (r *jxrTileRows) ensureTileRow(ctx context.Context, columns int) error {
	if r.activeRow == r.tileRow {
		return nil
	}
	for index := range r.readers {
		releaseJXRRowReader(r.readers[index])
	}
	clear(r.readers)
	for column := range columns {
		local := r.source
		var reader jxrCoefficientRows
		var err error
		if local.header.frequency {
			reader, err = newJXRFrequencyRows(ctx, r.data, &local, r.tileRow*columns+column)
		} else {
			if local.input != nil {
				local.input = &jxrReaderAt{source: local.input.source, ctx: ctx, base: local.input.base, size: local.input.size}
			}
			reader, err = newJXRSpatialRows(ctx, r.data, &local, r.tileRow*columns+column)
		}
		if err != nil {
			return err
		}
		r.readers[column] = reader
	}
	r.activeRow = r.tileRow
	return nil
}

// readRows 在同一分块行内一次批量读取多行系数，多列分块时单次屏障并发读取减少调度开销
// 入参: ctx Context, target 多行连续系数缓冲, count 本批连续行数
// 返回: error 行序列、容量、包、数值或取消错误
func (r *jxrTileRows) readRows(ctx context.Context, target *jxrCoefficientImage, count int) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if target == nil || count < 1 || r.next+count > r.height {
		return fmt.Errorf("%w: JPEG XR neighborhood row sequence", ErrInvalid)
	}
	total := count * r.width
	for index, plane := range [2]*jxrCoefficients{&target.primary, target.alpha} {
		expected := [2]*jxrPlane{&r.source.primary, r.source.alpha}[index]
		if plane == nil && expected == nil {
			continue
		}
		if plane == nil || expected == nil || plane.plane.channels != expected.channels || plane.plane.bands != expected.bands || len(plane.info) < total || len(plane.low)/(16*expected.channels) < total || len(plane.high)/(256*expected.channels) < total {
			return fmt.Errorf("%w: JPEG XR neighborhood row storage", ErrInvalid)
		}
	}
	for r.next >= int(r.source.header.rows[r.tileRow+1]) {
		r.tileRow++
	}
	if r.next+count > int(r.source.header.rows[r.tileRow+1]) {
		return fmt.Errorf("%w: JPEG XR neighborhood row sequence", ErrInvalid)
	}
	columns := len(r.source.header.columns) - 1
	if err := r.ensureTileRow(ctx, columns); err != nil {
		return err
	}
	if r.workers > 1 && columns > 1 {
		if err := r.readRowsParallel(ctx, target, count, columns); err != nil {
			return err
		}
	} else {
		for row := range count {
			base := row * r.width
			for column := range columns {
				if err := r.readers[column].readRow(ctx, target, base+int(r.source.header.columns[column])); err != nil {
					return err
				}
			}
		}
	}
	r.next += count
	return ctx.Err()
}

// readRowsParallel 在多核且多列分块路径上以单次屏障并发读取同分块行内的多行系数
// 入参: ctx Context, target 多行目标系数缓冲, count 连续行数, columns 分块列数
// 返回: error 读取或取消错误
func (r *jxrTileRows) readRowsParallel(ctx context.Context, target *jxrCoefficientImage, count, columns int) error {
	w := resolveJXRWorkers(r.workers, columns)
	return runJXRWorkers(ctx, w, columns, func(runCtx context.Context, column int) error {
		reader := r.readers[column]
		jxrBindReaderContext(reader, runCtx)
		defer jxrBindReaderContext(reader, nil)
		colStart := int(r.source.header.columns[column])
		for row := range count {
			if err := reader.readRow(runCtx, target, row*r.width+colStart); err != nil {
				return err
			}
		}
		return nil
	})
}

// readRow 保持每个原始分块内的行和频带顺序，将各列系数写入同一连续目标行的独立区间
// 入参: ctx Context, target 单行或环形系数缓冲, start 目标首宏块下标
// 返回: error 行序列、容量、包、数值或取消错误，失败后不可原地复用
func (r *jxrTileRows) readRow(ctx context.Context, target *jxrCoefficientImage, start int) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if target == nil || start < 0 || r.next >= r.height {
		return fmt.Errorf("%w: JPEG XR neighborhood row sequence", ErrInvalid)
	}
	for index, plane := range [2]*jxrCoefficients{&target.primary, target.alpha} {
		expected := [2]*jxrPlane{&r.source.primary, r.source.alpha}[index]
		if plane == nil && expected == nil {
			continue
		}
		if plane == nil || expected == nil || plane.plane.channels != expected.channels || plane.plane.bands != expected.bands || start > len(plane.info)-r.width || len(plane.low)/(16*expected.channels) < start+r.width || len(plane.high)/(256*expected.channels) < start+r.width {
			return fmt.Errorf("%w: JPEG XR neighborhood row storage", ErrInvalid)
		}
	}
	for r.next >= int(r.source.header.rows[r.tileRow+1]) {
		r.tileRow++
	}
	columns := len(r.source.header.columns) - 1
	if err := r.ensureTileRow(ctx, columns); err != nil {
		return err
	}
	if r.workers > 1 && columns > 1 {
		if err := r.readRowParallel(ctx, target, start, columns); err != nil {
			return err
		}
	} else {
		for column := range columns {
			if err := r.readers[column].readRow(ctx, target, start+int(r.source.header.columns[column])); err != nil {
				return err
			}
		}
	}
	r.next++
	return ctx.Err()
}

// readRowParallel 在多核且多列分块路径上并发读取当前分块行各列，与单核路径分离避免闭包逃逸
// 入参: ctx Context, target 目标系数行缓冲, start 目标首宏块下标, columns 分块列数
// 返回: error 读取或取消错误
func (r *jxrTileRows) readRowParallel(ctx context.Context, target *jxrCoefficientImage, start, columns int) error {
	w := resolveJXRWorkers(r.workers, columns)
	if w <= 1 {
		for column := range columns {
			if err := r.readers[column].readRow(ctx, target, start+int(r.source.header.columns[column])); err != nil {
				return err
			}
		}
		return nil
	}
	return runJXRWorkers(ctx, w, columns, func(runCtx context.Context, column int) error {
		return r.readers[column].readRow(runCtx, target, start+int(r.source.header.columns[column]))
	})
}

// copy 将最终样本同步交给唯一具体目标，不保存借用的行视图
// 入参: ctx Context, h 最终窗口, views 主分量, alpha 透明度, row 原宏块行号
// 返回: error 输出数据、数值或取消错误
func (output jxrSampleRowOutput) copy(ctx context.Context, h *jxrHeader, views []jxrComponentView, alpha *jxrComponentView, row int) error {
	if output.display != nil {
		return output.display.copy(ctx, h, views, alpha, row)
	}
	if output.strip != nil {
		return output.strip.copy(ctx, h, views, alpha, row)
	}
	if output.region == nil {
		return fmt.Errorf("%w: JPEG XR finalized sample target", ErrInvalid)
	}
	return output.region.copy(ctx, h, views, alpha, row)
}

// release 归还上采样三行样本缓存持有的池化存储及结构体本身
func (r *jxrUpsampleRows) release() {
	if r == nil {
		return
	}
	pooled := r.pooled
	r.image.release()
	*r = jxrUpsampleRows{}
	if pooled {
		jxrUpsampleRowsPool.Put(r)
	}
}

// accept 按三槽环形下标保存连续最终样本行并在下一行已完成时输出前一行，避免每行搬移已缓存邻行
// 入参: ctx Context, output 区域输出, h 当前样本窗口, views 主平面样本, alpha 透明度样本, row 原块行号
// 返回: error 行序列、容量、数值或取消错误
func (r *jxrUpsampleRows) accept(ctx context.Context, output jxrSampleRowOutput, h *jxrHeader, views []jxrComponentView, alpha *jxrComponentView, row int) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if row != r.count || row >= r.height || len(views) != r.image.primary.plane.channels || h.top%16 != 0 {
		return fmt.Errorf("%w: JPEG XR vertical sample row sequence", ErrInvalid)
	}
	slot := row % 3
	for i, p := range [2]*jxrCoefficients{&r.image.primary, r.image.alpha} {
		if p == nil {
			continue
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		view := &views[0]
		if i == 1 {
			view = alpha
		}
		stride := r.width * p.plane.channels * 256
		start := int(h.top/16) * stride
		if view == nil || view.columns != r.width || view.micro != 4 || view.stride != p.plane.channels*256 || view.offset != 0 || start > len(view.data)-stride {
			return fmt.Errorf("%w: JPEG XR vertical sample row storage", ErrInvalid)
		}
		copy(p.high[slot*stride:(slot+1)*stride], view.data[start:start+stride])
	}
	r.count++
	if r.count < 2 {
		return ctx.Err()
	}
	return r.emit(ctx, output, r.count-2)
}

// emit 在已完成的环形邻域中按原始扩展网格插值，局部top与环形槽表共同定位逻辑行与物理槽
// 入参: ctx Context, output 区域输出, row 原块行号
// 返回: error 数值、输出或取消错误
func (r *jxrUpsampleRows) emit(ctx context.Context, output jxrSampleRowOutput, row int) error {
	validRows := min(r.count, 3)
	firstRow := r.count - validRows
	local := row - firstRow
	r.rows[1] = uint32(validRows)
	r.image.header.height, r.image.header.top = uint64(validRows)*16, uint32(local)*16
	var storage [17]jxrComponentView
	views := r.image.primary.componentViewsStorage(&r.image.header, true, storage[:16:16])
	base := firstRow % 3
	if base != 0 {
		ringRows := [3]uint8{uint8(base), uint8((base + 1) % 3), uint8((base + 2) % 3)}
		for index := range views {
			views[index].ring = 1
			views[index].ringRows = ringRows
		}
	}
	var alpha *jxrComponentView
	if r.image.alpha != nil {
		alphaViews := r.image.alpha.componentViewsStorage(&r.image.header, true, storage[16:17:17])
		if base != 0 {
			alphaViews[0].ring = 1
			alphaViews[0].ringRows = [3]uint8{uint8(base), uint8((base + 1) % 3), uint8((base + 2) % 3)}
		}
		alpha = &alphaViews[0]
	}
	return output.copy(ctx, &r.image.header, views, alpha, row)
}

// finish 仅在全部原始行已校验后刷新最后一行，末边界由真实编码网格长度延拓
// 入参: ctx Context, output 区域输出
// 返回: error 缺行、数值、输出或取消错误
func (r *jxrUpsampleRows) finish(ctx context.Context, output jxrSampleRowOutput) error {
	if r.count != r.height || r.count < 1 {
		return fmt.Errorf("%w: JPEG XR incomplete vertical sample rows", ErrInvalid)
	}
	return r.emit(ctx, output, r.count-1)
}

// decodeUncompressedStripsLocked 按至多十六编码行一批读取无压缩容器图像并同步回调可复用行带
// 入参: ctx 已规范化Context, write 同步行带消费者
// 返回: error 数据、读取、资源、取消或消费者错误
func (d *Decoder) decodeUncompressedStripsLocked(ctx context.Context, write RasterStripWriter) error {
	d.bindInputContext(ctx)
	defer d.bindInputContext(nil)
	c := &d.source.container
	layout, err := jxrMakeUncompressedLayout(c.pixelFormat[15], c.format, c.width, c.height, c.separateAlpha())
	if err != nil {
		return err
	}
	codedW, codedH := int(c.width), int(c.height)
	transform := uint8(c.transform)
	firstHeight := min(16, codedH)
	firstRegion := jxrRegionPosition(image.Rect(0, 0, codedW, firstHeight), codedW, codedH, transform)
	firstInfo, err := jxrRegionInfo(d.info, firstRegion)
	if err != nil {
		return err
	}
	if layout.rowBufferWork() > uint64(^uint(0)>>1) {
		return fmt.Errorf("%w: uncompressed strip row capacity", ErrInvalid)
	}
	cache, err := acquireJXRStripCache(ctx, firstInfo)
	if err != nil {
		return err
	}
	defer cache.release()
	rowBuf, rowPool := getJXRByteBuf(int(layout.rowBytes))
	defer putJXRByteBuf(rowPool)
	var alphaBuf []byte
	var alphaPool *jxrByteBuf
	if !layout.planar && layout.separateAlpha {
		alphaBuf, alphaPool = getJXRByteBuf(int(layout.alphaRowBytes))
		defer putJXRByteBuf(alphaPool)
	}
	var planeStorage [8]imageComponents
	var compStorage [8]ComponentInfo
	viewPlanes := planeStorage[:]
	if len(cache.raster.planes) > len(viewPlanes) {
		viewPlanes = make([]imageComponents, len(cache.raster.planes))
	} else {
		viewPlanes = viewPlanes[:len(cache.raster.planes)]
	}
	viewComponents := compStorage[:]
	if len(cache.raster.info.Components) > len(viewComponents) {
		viewComponents = make([]ComponentInfo, len(cache.raster.info.Components))
	} else {
		viewComponents = viewComponents[:len(cache.raster.info.Components)]
	}
	view := Raster{planes: viewPlanes}
	for y0 := 0; y0 < codedH; y0 += 16 {
		if err := ctx.Err(); err != nil {
			return err
		}
		y1 := min(y0+16, codedH)
		dispRect := jxrRegionPosition(image.Rect(0, y0, codedW, y1), codedW, codedH, transform)
		copy(viewComponents, cache.raster.info.Components)
		view.info = cache.raster.info
		view.info.Bounds = image.Rect(0, 0, dispRect.Dx(), dispRect.Dy())
		view.info.Components = viewComponents
		for ci := range view.planes {
			comp := &viewComponents[ci]
			comp.Bounds = image.Rect(0, 0, dispRect.Dx()/int(comp.XStep), dispRect.Dy()/int(comp.YStep))
			count := comp.Bounds.Dx() * comp.Bounds.Dy()
			plane := cache.raster.planes[ci]
			plane.bounds = comp.Bounds
			if plane.words != nil {
				plane.words = plane.words[:count]
			} else {
				plane.values = plane.values[:count]
			}
			view.planes[ci] = plane
		}
		if err := d.decodeUncompressedInto(ctx, &view, dispRect, &layout, rowBuf, alphaBuf); err != nil {
			return err
		}
		if err := write(ctx, dispRect, &view); err != nil {
			return err
		}
	}
	return ctx.Err()
}
