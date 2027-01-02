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
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
	"sync"
)

// jxrTileSetting 保存一个分块的双平面量化参数及精细位截断量
type jxrTileSetting struct {
	quant [2]jxrTileQuant
	trim  uint8
}

// jxrStreamOutput 保存码流写入的精度策略与分块参数
type jxrStreamOutput struct {
	tiles        []jxrTileSetting
	rowOrder     bool
	exact        bool
	validated    bool
	mutableCoeff bool
	workers      int
}

// jxrPacketStream 管理可定位码流输出的头部写出、包偏移记录与索引表回填
type jxrPacketStream struct {
	stream   jxrStream
	options  jxrStreamOutput
	position int64
	indexAt  uint64
	prefix   uint64
	total    uint64
	bands    int
	tiles    int
}

// jxrEncodedStream 保存已完成熵编码的码流头部、各频带原始包切片与总载荷字节数，支持零拷贝流式拼装写出
type jxrEncodedStream struct {
	stream       jxrStream
	bandPackets  [4]jxrBitWriter
	tilePackets  [][4][]byte
	bands        int
	tiles        int
	payloadBytes uint64
	parallel     bool
}

// jxrFreqFlexMacro 保存单Tile频率模式子带流水线中单个宏块的高通残差与细化位数
type jxrFreqFlexMacro struct {
	bits [2][2]uint8
	high [2][]int32
}

// jxrFreqFlexChunk 保存单Tile频率模式HP到Flexbits子带间的固定批传递槽位
type jxrFreqFlexChunk struct {
	count int
	items [16]jxrFreqFlexMacro
}

// jxrSpatialPrepPlane 保存单Tile空间模式前置并行单个行带内一个平面的扁平预计算结果
type jxrSpatialPrepPlane struct {
	dc       []int64
	lp       [][16]int64
	maxAbs   [][16]int32
	lpIndex  []uint8
	hpIndex  []uint8
	scanMode []uint8
}

// jxrSpatialPrepBand 保存单Tile空间模式前置并行双槽流水线中单个行带槽的双平面状态
type jxrSpatialPrepBand struct {
	planes [2]jxrSpatialPrepPlane
	y0     int
	y1     int
	err    error
}

// encodeJXRCodestreamTo 共用独立码流和文件内逐包写出，输入布局与选项已由公开入口校验
// 入参: ctx 已规范化Context, w 当前位置为码流起点的输出, raster 原生图像, layout 编码布局, options 码流输出参数
// 返回: error 精度、取消、定位或写入错误
func encodeJXRCodestreamTo(ctx context.Context, w io.WriteSeeker, raster *Raster, layout jxrStream, options jxrStreamOutput) error {
	if raster == nil || raster.Bounds().Empty() || len(raster.info.Components) == 0 || raster.native == nil && len(raster.planes) == 0 || raster.native != nil && len(raster.planes) != 0 {
		return fmt.Errorf("%w: JPEG XR input raster storage", ErrInvalid)
	}
	s, err := newJXRInputStream(ctx, raster, layout)
	if err != nil {
		return err
	}
	if len(s.header.columns) > 2 || len(s.header.rows) > 2 {
		return encodeJXRHardTileSourceTo(ctx, w, raster.info, &s, options, true, func(loadCtx context.Context, plan jxrHardTileInput, local *Raster) (*Raster, error) {
			return copyJXRHardTile(loadCtx, raster, plan, local)
		})
	}
	state, err := forwardJXRNative(ctx, raster, &s, &options)
	if err != nil {
		return err
	}
	defer state.release()
	options.mutableCoeff = true
	return state.writeStreamTo(ctx, w, &s, options)
}

// beginJXRPacketStream 写出码流头与占位索引表，返回可复用的增量包提交状态
// 入参: ctx 已规范化Context, w 可定位输出, source 完整头部, options 输出参数
// 返回: *jxrPacketStream 增量包提交状态, error 预检、取消或I/O错误
func beginJXRPacketStream(ctx context.Context, w io.WriteSeeker, source *jxrStream, options jxrStreamOutput) (*jxrPacketStream, error) {
	if source == nil || w == nil {
		return nil, fmt.Errorf("%w: incremental stream parameters", ErrInvalid)
	}
	s := *source
	if !options.validated {
		if err := checkJXRStreamOutput(&s); err != nil {
			return nil, err
		}
	}
	tiles := (len(s.header.columns) - 1) * (len(s.header.rows) - 1)
	bands := 1
	if s.header.frequency {
		bands = 4 - int(s.primary.bands)
	}
	count := tiles * bands
	if len(options.tiles) != 1 && len(options.tiles) != tiles {
		return nil, fmt.Errorf("%w: incremental tile settings", ErrInvalid)
	}
	if !options.validated {
		for _, setting := range options.tiles {
			if setting.trim > 15 || !s.header.trim && setting.trim != 0 {
				return nil, fmt.Errorf("%w: incremental trim", ErrInvalid)
			}
			for index, plane := range [2]*jxrPlane{&s.primary, s.alpha} {
				if plane != nil {
					if err := checkJXRTileQuant(plane, &setting.quant[index]); err != nil {
						return nil, err
					}
				}
			}
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	position, err := w.Seek(0, io.SeekCurrent)
	if err != nil {
		return nil, err
	}
	if position < 0 {
		return nil, fmt.Errorf("%w: incremental output position", ErrInvalid)
	}
	ps := &jxrPacketStream{
		stream:   s,
		options:  options,
		position: position,
		bands:    bands,
		tiles:    tiles,
	}
	ps.stream.packets = make([]uint64, count)
	header := newJXRBitWriter(ctx)
	indexAt := writeJXRStreamHeaderChecked(&header, &ps.stream, true)
	if header.err != nil {
		return nil, header.err
	}
	ps.indexAt = indexAt
	ps.total, ps.prefix = uint64(len(header.data)), uint64(len(header.data))
	if ps.total > uint64(math.MaxInt64-position) {
		return nil, fmt.Errorf("%w: incremental output position", ErrInvalid)
	}
	if err := writeEncoderOutput(ctx, w, header.data); err != nil {
		return nil, err
	}
	return ps, nil
}

// patchJXRStreamIndexTable 在可定位输出中回填固定九字节宽度的码流包偏移索引表并恢复至码流末尾
// 入参: ctx 已规范化Context, w 可定位输出, streamPos 码流起始位置, indexAt 索引表相对偏移, total 码流总字节数, packets 各包相对偏移切片
// 返回: error 定位、写入或取消错误
func patchJXRStreamIndexTable(ctx context.Context, w io.WriteSeeker, streamPos int64, indexAt, total uint64, packets []uint64) error {
	if err := seekJXRImageOutput(ctx, w, uint64(streamPos)+indexAt); err != nil {
		return err
	}
	var patch [9 * 256]byte
	for at := 0; at < len(packets); {
		count := min(len(packets)-at, 256)
		for index := range count {
			patch[index*9] = 0xfc
			binary.BigEndian.PutUint64(patch[index*9+1:], packets[at+index])
		}
		if err := writeEncoderOutput(ctx, w, patch[:count*9]); err != nil {
			return err
		}
		at += count
	}
	return seekJXRImageOutput(ctx, w, uint64(streamPos)+total)
}

// encodeJXRFileTilesSequential 从逐块源顺序写出单图JXR容器文件到普通Writer，优先借用外部Scratch或内存暂存单遍写出
// 入参: ctx 已规范化Context, w 顺序输出, info 原生描述, read 逐块提供器, opts 文件分块参数
// 返回: error 元数据、能力、精度、源、取消或写入错误
func encodeJXRFileTilesSequential(ctx context.Context, w io.Writer, info Info, read RasterTileReader, opts *EncodeOptions) error {
	var settings EncodeOptions
	if opts != nil {
		settings = *opts
	}
	if err := checkJXREncodeOptions(settings); err != nil {
		return err
	}
	if settings.Format != FormatUnknown && settings.Format != FormatJXR || settings.TileSize.X == 0 || settings.TileSize.Y == 0 {
		return fmt.Errorf("%w: sequential file requires explicit Annex A tiles", ErrUnsupported)
	}
	if info.ImageType&ImageTypePreview != 0 {
		return fmt.Errorf("%w: JPEG XR preview requires corresponding image", ErrInvalid)
	}
	settings.Format = FormatJXR
	if settings.Scratch != nil {
		if sameInterfaceTarget(w, settings.Scratch) {
			return fmt.Errorf("%w: sequential tile scratch aliases output", ErrInvalid)
		}
		if err := seekJXRImageOutput(ctx, settings.Scratch, 0); err != nil {
			return err
		}
		stage := settings.Scratch
		settings.Scratch = nil
		if err := encodeJXRFileTileInput(ctx, stage, info, read, &settings, false); err != nil {
			return err
		}
		endPos, err := stage.Seek(0, io.SeekCurrent)
		if err != nil {
			return err
		}
		return copyJXRStageToWriter(ctx, w, stage, endPos)
	}
	mem := &jxrMemWriteSeeker{ctx: ctx}
	if err := encodeJXRFileTileInput(ctx, mem, info, read, &settings, false); err != nil {
		return err
	}
	return writeEncoderOutput(ctx, w, mem.data)
}

// writeJXRFileTo 共用已知布局的单图文件前缀和长度回填，具体输入方式由独立编码器处理
// 入参: ctx Context, w 起点为零的可定位输出, info 原生元数据, source 完整编码布局, options 码流参数, encode 主图码流编码器
// 返回: error 元数据、取消、定位或写入错误
func writeJXRFileTo(ctx context.Context, w io.WriteSeeker, info Info, source *jxrStream, options jxrStreamOutput, encode func(jxrStreamOutput) error) error {
	_, _, err := writeJXRFileAt(ctx, w, info, source, options, 8, encode)
	return err
}

// writeJXRFileAt 在指定目录位置逐包写当前图像，非首图不重复文件头并将目录地址转换为全文件坐标
// 入参: ctx Context, w 当前输出, info 原生信息, source 编码布局, options 码流参数, start 当前目录起点，首图为八, encode 码流编码器
// 返回: uint64 当前图像结束位置, uint64 当前目录链接位置, error 元数据、取消、定位或写入错误
func writeJXRFileAt(ctx context.Context, w io.WriteSeeker, info Info, source *jxrStream, options jxrStreamOutput, start uint64, encode func(jxrStreamOutput) error) (uint64, uint64, error) {
	if start < 8 || start&1 != 0 || start > math.MaxUint32 {
		return 0, 0, fmt.Errorf("%w: incremental file directory position", ErrInvalid)
	}
	delta := start - 8
	maxLocal := uint64(math.MaxUint32) - delta
	header, sizeAt, err := makeJXRFilePrefix(ctx, info, source)
	if err != nil {
		return 0, 0, err
	}
	prefix := uint64(len(header))
	if prefix >= maxLocal {
		return 0, 0, fmt.Errorf("%w: incremental file codestream capacity", ErrInvalid)
	}
	link, err := relocateJXRImageDirectory(header, start)
	if err != nil {
		return 0, 0, err
	}
	position, err := w.Seek(0, io.SeekCurrent)
	if err != nil {
		return 0, 0, err
	}
	wanted := int64(start)
	if start == 8 {
		wanted = 0
	} else {
		header = header[8:]
	}
	if position != wanted {
		return 0, 0, fmt.Errorf("%w: incremental file output position", ErrInvalid)
	}
	if err := writeEncoderOutput(ctx, w, header); err != nil {
		return 0, 0, err
	}
	header = nil
	if err := encode(options); err != nil {
		return 0, 0, err
	}
	if err := ctx.Err(); err != nil {
		return 0, 0, err
	}
	end, err := w.Seek(0, io.SeekCurrent)
	if err != nil {
		return 0, 0, err
	}
	streamStart := delta + prefix
	if end < 0 || uint64(end) < streamStart || uint64(end) > math.MaxUint32 {
		return 0, 0, fmt.Errorf("%w: incremental file output extent", ErrInvalid)
	}
	if err := patchJXRFileSize(ctx, w, delta+sizeAt, uint64(end)-streamStart, uint64(end)); err != nil {
		return 0, 0, err
	}
	return uint64(end), link, nil
}

// patchJXRFileSize 回填容器目录中的主图码流字节长度字段并恢复输出位置至码流末尾
// 入参: ctx 已规范化Context, w 可定位输出, sizeAt 长度字段绝对偏移, streamSize 主码流字节数, endPos 回填后恢复的流末尾
// 返回: error 定位、写入或取消错误
func patchJXRFileSize(ctx context.Context, w io.WriteSeeker, sizeAt, streamSize, endPos uint64) error {
	if err := seekJXRImageOutput(ctx, w, sizeAt); err != nil {
		return err
	}
	var count [4]byte
	binary.LittleEndian.PutUint32(count[:], uint32(streamSize))
	if err := writeEncoderOutput(ctx, w, count[:]); err != nil {
		return err
	}
	if err := seekJXRImageOutput(ctx, w, endPos); err != nil {
		return err
	}
	return ctx.Err()
}

// makeJXRFilePrefix 从同一已校验编码布局产生目录及元数据，不构造占位码流或假样本
// 入参: ctx Context, info 原生信息, source 编码布局
// 返回: []byte 独占文件前缀, uint64 主图长度字段位置, error 元数据或取消错误
func makeJXRFilePrefix(ctx context.Context, info Info, source *jxrStream) ([]byte, uint64, error) {
	data, offsets, err := makeJXRFilePrefixParts(ctx, info, source, nil)
	return data, offsets.imageSize, err
}

// makeJXRFilePrefixParts 从明确的主流和可选独立透明度头部生成目录，不需要完整压缩结果
// 入参: ctx Context, info 原生元数据, source 主图布局, alpha 可选独立透明度布局
// 返回: []byte 文件前缀, jxrContainerOffsets 全部待回填字段位置, error 元数据、布局或取消错误
func makeJXRFilePrefixParts(ctx context.Context, info Info, source, alpha *jxrStream) ([]byte, jxrContainerOffsets, error) {
	identifier, format, err := jxrRasterIdentifier(info, [16]byte{})
	if err != nil {
		return nil, jxrContainerOffsets{}, err
	}
	c := jxrContainer{width: source.header.width, height: source.header.height, transform: uint32(source.header.transform), format: format, pixelFormat: identifier, imageBands: uint32(source.primary.bands), profiles: source.profiles}
	c.setInfoMetadata(info)
	if alpha != nil {
		alphaPlane := alpha.separateAlphaPlane()
		if !info.Alpha || source.header.alpha || alpha.header.alpha != (alpha.alpha != nil) || alpha.primary.color != 0 || alpha.primary.channels != 1 || alphaPlane.color != 0 || alphaPlane.channels != 1 || source.header.width != alpha.header.width || source.header.height != alpha.header.height || source.header.depth != alpha.header.depth {
			return nil, jxrContainerOffsets{}, fmt.Errorf("%w: incremental separate alpha stream layout", ErrInvalid)
		}
		c.alphaBands = uint32(alphaPlane.bands)
	}
	exifNode, gpsNode, err := checkJXRContainerMetadataLayout(ctx, &c, alpha != nil)
	if err != nil {
		return nil, jxrContainerOffsets{}, err
	}
	b := newJXRBitWriter(ctx)
	if b.err != nil {
		return nil, jxrContainerOffsets{}, b.err
	}
	var offsets jxrContainerOffsets
	writeJXRContainerBytes(&b, &c, true, alpha != nil, &offsets, exifNode, gpsNode)
	if b.err != nil {
		return nil, jxrContainerOffsets{}, b.err
	}
	return b.data, offsets, nil
}

// writePayloadTo 按频带与分块顺序流式写出已编码包载荷，不执行整包合并拷贝
// 入参: ctx Context, w 目标输出流
// 返回: error 写入或取消错误
func (e *jxrEncodedStream) writePayloadTo(ctx context.Context, w io.Writer) error {
	if !e.parallel {
		for band := range e.bands {
			if err := writeEncoderOutput(ctx, w, e.bandPackets[band].data); err != nil {
				return err
			}
		}
		return ctx.Err()
	}
	for band := range e.bands {
		for tile := range e.tiles {
			if err := writeEncoderOutput(ctx, w, e.tilePackets[tile][band]); err != nil {
				return err
			}
		}
	}
	return ctx.Err()
}

// appendPayload 将已编码包载荷按频带与分块顺序追加至目标切片
// 入参: dst 已预留容量的目标切片
// 返回: []byte 追加后的切片
func (e *jxrEncodedStream) appendPayload(dst []byte) []byte {
	if !e.parallel {
		for band := range e.bands {
			dst = append(dst, e.bandPackets[band].data...)
		}
		return dst
	}
	for band := range e.bands {
		for tile := range e.tiles {
			dst = append(dst, e.tilePackets[tile][band]...)
		}
	}
	return dst
}

// close 保留编码流清理接口
func (e *jxrEncodedStream) close() {
}

// encodeStreamPackets 编码完整系数图像并产出未合并的频带包集合及包偏移索引，供零拷贝流式拼装或精确单次拼接复用
// 入参: ctx 已规范化Context, source 图像及平面头部, options 分块参数
// 返回: *jxrEncodedStream 未合并的频带包与索引状态, error 参数、精度或取消错误
func (img *jxrCoefficientImage) encodeStreamPackets(ctx context.Context, source *jxrStream, options jxrStreamOutput) (*jxrEncodedStream, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if img == nil || source == nil {
		return nil, fmt.Errorf("%w: JPEG XR image output", ErrInvalid)
	}
	s := *source
	if !options.validated {
		if err := checkJXRImageHeaders(&s); err != nil {
			return nil, err
		}
		if err := img.checkOutput(&s); err != nil {
			return nil, err
		}
	}
	tiles := (len(s.header.columns) - 1) * (len(s.header.rows) - 1)
	bands := 1
	if s.header.frequency {
		bands = 4 - int(s.primary.bands)
	}
	if uint64(tiles) > uint64(^uint(0)>>1)/uint64(bands)/8 {
		return nil, fmt.Errorf("%w: JPEG XR image output packet count", ErrInvalid)
	}
	if len(options.tiles) != 1 && len(options.tiles) != tiles {
		return nil, fmt.Errorf("%w: JPEG XR image output tile settings", ErrInvalid)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	s.packets = make([]uint64, tiles*bands)
	if !options.validated {
		for _, setting := range options.tiles {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			if setting.trim > 15 || !s.header.trim && setting.trim != 0 {
				return nil, fmt.Errorf("%w: JPEG XR image output trim", ErrInvalid)
			}
			for n, p := range [2]*jxrPlane{&s.primary, s.alpha} {
				if p != nil {
					if err := checkJXRTileQuant(p, &setting.quant[n]); err != nil {
						return nil, err
					}
				}
			}
		}
	}
	if !options.validated {
		if err := checkJXRProfileDeclarations(s.profiles); err != nil {
			return nil, err
		}
	}
	if tiles > 1 && options.workers > 1 {
		if enc, done, err := img.encodeStreamPacketsParallel(ctx, &s, options, tiles, bands); err != nil {
			return nil, err
		} else if done {
			return enc, nil
		}
	} else if tiles == 1 && s.header.frequency && bands >= 2 && options.workers > 1 {
		if enc, done, err := img.encodeSingleTileFrequencyParallel(ctx, &s, options, bands); err != nil {
			return nil, err
		} else if done {
			return enc, nil
		}
	} else if tiles == 1 && !s.header.frequency && options.workers > 1 && options.mutableCoeff {
		if enc, done, err := img.encodeSingleTileSpatialParallel(ctx, &s, options); err != nil {
			return nil, err
		} else if done {
			return enc, nil
		}
	}
	enc := &jxrEncodedStream{stream: s, bands: bands, tiles: tiles}
	output := jxrTileOutput{exact: options.exact, validated: true, mutableCoeff: options.mutableCoeff}
	for band := range bands {
		enc.bandPackets[band] = newJXRBitWriter(ctx)
		if enc.bandPackets[band].err != nil {
			return nil, enc.bandPackets[band].err
		}
		output.packet[band] = &enc.bandPackets[band]
	}
	for n, p := range [2]*jxrPlane{&s.primary, s.alpha} {
		if p != nil && (!options.mutableCoeff || p.bands >= 2) {
			output.macro[n].high = make([]int32, p.channels*256)
		}
	}
	for tile := range tiles {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		setting := &options.tiles[0]
		if len(options.tiles) != 1 {
			setting = &options.tiles[tile]
		}
		output.quant, output.trim = setting.quant, setting.trim
		offsets, err := img.writeTile(ctx, &s, tile, &output)
		if err != nil {
			return nil, err
		}
		copy(enc.stream.packets[tile*bands:(tile+1)*bands], offsets[:bands])
	}
	base := uint64(0)
	for band := range bands {
		length := uint64(len(enc.bandPackets[band].data))
		for tile := range tiles {
			enc.stream.packets[tile*bands+band] += base
		}
		base += length
	}
	enc.payloadBytes = base
	return enc, nil
}

// writeStream 编码完整系数图像并生成实际包索引，不修改输入头部、量化参数或系数
// 入参: ctx 已规范化Context, source 图像及平面头部, options 分块参数
// 返回: []byte 完整独立码流, error 参数、精度或取消错误
func (img *jxrCoefficientImage) writeStream(ctx context.Context, source *jxrStream, options jxrStreamOutput) ([]byte, error) {
	enc, err := img.encodeStreamPackets(ctx, source, options)
	if err != nil {
		return nil, err
	}
	defer enc.close()
	writer := newJXRBitWriter(ctx)
	writeJXRStreamHeaderChecked(&writer, &enc.stream, false)
	if writer.err != nil {
		return nil, writer.err
	}
	if !writer.reserve(writer.bit/8 + enc.payloadBytes) {
		return nil, writer.err
	}
	if !enc.parallel {
		for band := range enc.bands {
			writer.appendBytes(enc.bandPackets[band].data)
			if writer.err != nil {
				return nil, writer.err
			}
		}
	} else {
		for band := range enc.bands {
			for tile := range enc.tiles {
				writer.appendBytes(enc.tilePackets[tile][band])
				enc.tilePackets[tile][band] = nil
				if writer.err != nil {
					return nil, writer.err
				}
			}
		}
	}
	return writer.data, nil
}

// encodeStreamPacketsParallel 并行编码多个分块并返回未合并的分块包集合
// 入参: ctx 已规范化Context, s 已校验码流头部, options 写入选项, tiles 分块总数, bands 频带数
// 返回: *jxrEncodedStream 并行分块包集合, bool 是否由并行路径完成, error 编码或取消错误
func (img *jxrCoefficientImage) encodeStreamPacketsParallel(ctx context.Context, s *jxrStream, options jxrStreamOutput, tiles, bands int) (*jxrEncodedStream, bool, error) {
	workers := resolveJXRWorkers(options.workers, tiles)
	if workers <= 1 {
		return nil, false, nil
	}
	slotOutputs := make([]jxrTileOutput, workers)
	for slot := range workers {
		slotOutputs[slot] = jxrTileOutput{exact: options.exact, validated: true, mutableCoeff: options.mutableCoeff}
		for n, p := range [2]*jxrPlane{&s.primary, s.alpha} {
			if p != nil && (!options.mutableCoeff || p.bands >= 2) {
				slotOutputs[slot].macro[n].high = make([]int32, p.channels*256)
			}
		}
	}
	tileData := make([][4][]byte, tiles)
	err := runJXRWorkerSlots(ctx, workers, tiles, func(runCtx context.Context, slot, tile int) error {
		out := &slotOutputs[slot]
		setting := &options.tiles[0]
		if len(options.tiles) != 1 {
			setting = &options.tiles[tile]
		}
		out.quant, out.trim = setting.quant, setting.trim
		var localPackets [4]jxrBitWriter
		for band := range bands {
			localPackets[band] = newJXRBitWriter(runCtx)
			if localPackets[band].err != nil {
				return localPackets[band].err
			}
			out.packet[band] = &localPackets[band]
		}
		if _, err := img.writeTile(runCtx, s, tile, out); err != nil {
			return err
		}
		for band := range bands {
			tileData[tile][band] = localPackets[band].data
		}
		return nil
	})
	slotOutputs = nil
	if err != nil {
		return nil, true, err
	}
	base := uint64(0)
	for band := range bands {
		for tile := range tiles {
			s.packets[tile*bands+band] = base
			base += uint64(len(tileData[tile][band]))
		}
	}
	enc := &jxrEncodedStream{
		stream:       *s,
		tilePackets:  tileData,
		bands:        bands,
		tiles:        tiles,
		payloadBytes: base,
		parallel:     true,
	}
	return enc, true, nil
}

// encodeSingleTileSpatialParallel 在单Tile空间模式下通过双行带流水线前置多核并行完成高通量化、预测与CBP最大绝对值预计算，与主线程熵编码重叠执行
// 入参: ctx 已规范化Context, s 已校验码流头部, options 写入选项
// 返回: *jxrEncodedStream 已编码单块空间包, bool 是否由空间并行流水线完成, error 编码或取消错误
func (img *jxrCoefficientImage) encodeSingleTileSpatialParallel(ctx context.Context, s *jxrStream, options jxrStreamOutput) (*jxrEncodedStream, bool, error) {
	h := &s.header
	width, height := int(h.columns[1]), int(h.rows[1])
	if width*height < 64 {
		return nil, false, nil
	}
	planes := [2]*jxrCoefficients{&img.primary, img.alpha}
	setting := &options.tiles[0]
	for n, p := range planes {
		if p != nil && setting.quant[n].adaptive {
			for _, indices := range [][]uint8{setting.quant[n].lpIndex, setting.quant[n].hpIndex} {
				if len(indices) != 0 && uint64(len(indices)) != uint64(width)*uint64(height) {
					return nil, true, fmt.Errorf("%w: JPEG XR output macroblock selection size", ErrInvalid)
				}
			}
		}
	}
	enc := &jxrEncodedStream{stream: *s, bands: 1, tiles: 1}
	enc.bandPackets[0] = newJXRBitWriter(ctx)
	if enc.bandPackets[0].err != nil {
		return nil, true, enc.bandPackets[0].err
	}
	writer := &enc.bandPackets[0]
	estBytes := uint64(width) * uint64(height) * 48
	if options.exact {
		estBytes = uint64(width) * uint64(height) * 256
	}
	if estBytes < 4096 {
		estBytes = 4096
	}
	if estBytes <= 32<<20 {
		writer.data = make([]byte, 0, int(estBytes))
	}
	writeJXRPacketChecked(writer, s, -1, &setting.quant, setting.trim)
	if writer.err != nil {
		return nil, true, writer.err
	}
	var cacheRows [2]*jxrTileRow
	var flagsBuf [2][]bool
	for n, p := range planes {
		if p == nil {
			continue
		}
		row, err := newJXRTileRow(ctx, width, p.plane.channels)
		if err != nil {
			return nil, true, err
		}
		cacheRows[n] = row
		flagsBuf[n] = make([]bool, p.plane.channels)
	}
	bandRows := min(height, 16)
	capMacros := bandRows * width
	numBands := (height + bandRows - 1) / bandRows
	slotCount := min(2, numBands)
	var bandBufs [2]jxrSpatialPrepBand
	for slot := range slotCount {
		for n, p := range planes {
			if p == nil {
				continue
			}
			ch := p.plane.channels
			bp := &bandBufs[slot].planes[n]
			bp.dc = make([]int64, capMacros*ch)
			bp.lp = make([][16]int64, capMacros*ch)
			if p.plane.bands < 2 {
				bp.maxAbs = make([][16]int32, capMacros*ch)
			}
			bp.lpIndex = make([]uint8, capMacros)
			bp.hpIndex = make([]uint8, capMacros)
			bp.scanMode = make([]uint8, capMacros)
		}
	}
	prepWorkers := max(1, options.workers-1)
	if numBands == 1 {
		prepWorkers = options.workers
	}
	prepBand := func(runCtx context.Context, slot, y0, y1 int) {
		b := &bandBufs[slot]
		b.y0, b.y1, b.err = y0, y1, nil
		total := (y1 - y0) * width
		w, chunk, tasks := jxrMacroChunkPlan(total, 16, prepWorkers)
		runRange := func(workerCtx context.Context, start, end int) error {
			var workLowStack [2][64]int64
			var decodedStack [2][4][16]int64
			var workLow [2][]int64
			var decoded [2][][16]int64
			for n, p := range planes {
				if p == nil {
					continue
				}
				need := p.plane.channels * 16
				if need <= len(workLowStack[n]) {
					workLow[n] = workLowStack[n][:need]
				} else {
					workLow[n] = make([]int64, need)
				}
				if p.plane.legacyHighpassPrediction {
					if p.plane.channels <= len(decodedStack[n]) {
						decoded[n] = decodedStack[n][:p.plane.channels]
					} else {
						decoded[n] = make([][16]int64, p.plane.channels)
					}
				}
			}
			for local := start; local < end; local++ {
				if local&31 == 0 {
					if err := workerCtx.Err(); err != nil {
						return err
					}
				}
				y := y0 + local/width
				x := local % width
				at := y*width + x
				for n, p := range planes {
					if p == nil {
						continue
					}
					q := &setting.quant[n]
					info := &p.info[at]
					lpIndex, hpIndex := int(info.lpIndex), int(info.hpIndex)
					if q.adaptive {
						lpIndex, hpIndex = 0, 0
						if len(q.lpIndex) != 0 {
							lpIndex = int(q.lpIndex[at])
						}
						if q.useLP {
							hpIndex = lpIndex
						} else if len(q.hpIndex) != 0 {
							hpIndex = int(q.hpIndex[at])
						}
					}
					ch := p.plane.channels
					bp := &b.planes[n]
					dcOut := bp.dc[local*ch : (local+1)*ch]
					lpOut := bp.lp[local*ch : (local+1)*ch]
					var maxAbsOut [][16]int32
					if bp.maxAbs != nil {
						maxAbsOut = bp.maxAbs[local*ch : (local+1)*ch]
					}
					scanMode, err := p.prepareMacroIndependent(workerCtx, q, lpIndex, hpIndex, at, options.exact, dcOut, lpOut, maxAbsOut, workLow[n], decoded[n])
					if err != nil {
						return err
					}
					bp.lpIndex[local] = uint8(lpIndex)
					bp.hpIndex[local] = uint8(hpIndex)
					bp.scanMode[local] = scanMode
				}
			}
			return workerCtx.Err()
		}
		if w > 1 {
			b.err = runJXRWorkers(runCtx, w, tasks, func(workerCtx context.Context, task int) error {
				start := task * chunk
				return runRange(workerCtx, start, min(start+chunk, total))
			})
		} else {
			b.err = runRange(runCtx, 0, total)
		}
	}
	pipeCtx, pipeCancel := context.WithCancel(ctx)
	var inflight sync.WaitGroup
	var doneCh [2]chan struct{}
	startPrep := func(slot, bandIdx int) {
		y0 := bandIdx * bandRows
		y1 := min(y0+bandRows, height)
		ch := make(chan struct{})
		doneCh[slot] = ch
		inflight.Add(1)
		go func() {
			defer inflight.Done()
			defer close(ch)
			prepBand(pipeCtx, slot, y0, y1)
		}()
	}
	defer func() {
		pipeCancel()
		inflight.Wait()
	}()
	startPrep(0, 0)
	dc, lp, hp := [2]jxrDC{newJXRDC(), newJXRDC()}, [2]jxrLP{newJXRLP(), newJXRLP()}, [2]jxrHP{newJXRHP(), newJXRHP()}
	for bandIdx := range numBands {
		curSlot := bandIdx & 1
		<-doneCh[curSlot]
		if bandBufs[curSlot].err != nil {
			return nil, true, bandBufs[curSlot].err
		}
		if bandIdx+1 < numBands {
			startPrep((bandIdx+1)&1, bandIdx+1)
		}
		b := &bandBufs[curSlot]
		for y := b.y0; y < b.y1; y++ {
			for _, row := range cacheRows {
				if row != nil {
					row.startRow()
				}
			}
			for x := range width {
				if err := ctx.Err(); err != nil {
					return nil, true, err
				}
				local := (y-b.y0)*width + x
				at := y*width + x
				for n, p := range planes {
					if p == nil {
						continue
					}
					row := cacheRows[n]
					q := &setting.quant[n]
					ch := p.plane.channels
					bp := &b.planes[n]
					dcSlice := bp.dc[local*ch : (local+1)*ch]
					lpSlice := bp.lp[local*ch : (local+1)*ch]
					lpIndex := int(bp.lpIndex[local])
					hpIndex := int(bp.hpIndex[local])
					scanMode := bp.scanMode[local]
					storeJXRLowChecked(&p.plane, dcSlice, lpSlice, uint8(lpIndex), &row.current.low)
					dcMode, err := applyJXRDCChecked(&p.plane, dcSlice, &row.left.low, &row.top[x].low, &row.corner.low, x == 0, y == 0, true)
					if err != nil {
						return nil, true, err
					}
					if p.plane.bands != 3 {
						if err := applyJXRLPChecked(&p.plane, lpSlice, dcMode, uint8(lpIndex), &row.left.low, &row.top[x].low, true); err != nil {
							return nil, true, err
						}
					}
					if err := checkJXRWords(dcSlice, p.longWord); err != nil {
						return nil, true, err
					}
					for index := range ch {
						if err := checkJXRWords(lpSlice[index][1:], p.longWord); err != nil {
							return nil, true, err
						}
					}
					if p.plane.bands != 3 {
						if !q.useDC && q.lpCount > 1 {
							writeJXRQPIndex(writer, q.lpCount, lpIndex)
							if writer.err != nil {
								return nil, true, writer.err
							}
						}
						if p.plane.bands < 2 && !q.useLP && q.hpCount > 1 {
							writeJXRQPIndex(writer, q.hpCount, hpIndex)
							if writer.err != nil {
								return nil, true, writer.err
							}
						}
					}
					reset, adapt := x%16 == 0, x == width-1 || x%16 == 0
					dc[n].writeChecked(writer, &p.plane, dcSlice, adapt)
					if writer.err != nil {
						return nil, true, writer.err
					}
					current := jxrTileNeighbor{low: row.current.low, pattern: row.current.pattern}
					if p.plane.bands != 3 {
						lp[n].writeChecked(writer, &p.plane, lpSlice, reset, adapt, flagsBuf[n])
						if writer.err != nil {
							return nil, true, writer.err
						}
					}
					if p.plane.bands < 2 {
						pattern := current.pattern
						if err := makeJXRHighPatternFromMaxAbs(&p.plane, bp.maxAbs[local*ch:(local+1)*ch], hp[n].model.bits, pattern); err != nil {
							return nil, true, err
						}
						hp[n].cbp.residualChecked(&p.plane, pattern, row.left.pattern, row.top[x].pattern, x == 0, y == 0, row.residual)
						hp[n].cbp.writeChecked(writer, &p.plane, row.residual)
						if writer.err != nil {
							return nil, true, writer.err
						}
						control := jxrHPControl{vertical: scanMode == 1, spatial: true, reset: reset, adapt: adapt, trim: setting.trim}
						hp[n].writeChecked(writer, &p.plane, pattern, control, p.highMacro(at), options.exact)
						if writer.err != nil {
							return nil, true, writer.err
						}
						current.pattern = pattern
					}
					if err := row.advance(x, &current); err != nil {
						return nil, true, err
					}
				}
			}
		}
	}
	writer.align()
	if writer.err != nil {
		return nil, true, writer.err
	}
	enc.stream.packets[0] = 0
	enc.payloadBytes = uint64(len(writer.data))
	return enc, true, ctx.Err()
}

// encodeSingleTileFrequencyParallel 在单Tile频率模式下并发编码独立子带包，HP与Flexbits通过有界四槽批流水重叠执行
// 入参: ctx 已规范化Context, s 已校验码流头部, options 写入选项, bands 频带数
// 返回: *jxrEncodedStream 已编码单块频带包集合, bool 是否由子带并行路径完成, error 编码或取消错误
func (img *jxrCoefficientImage) encodeSingleTileFrequencyParallel(ctx context.Context, s *jxrStream, options jxrStreamOutput, bands int) (*jxrEncodedStream, bool, error) {
	h := &s.header
	width, height := int(h.columns[1]), int(h.rows[1])
	if width*height < 64 {
		return nil, false, nil
	}
	planes := [2]*jxrCoefficients{&img.primary, img.alpha}
	setting := &options.tiles[0]
	for n, p := range planes {
		if p != nil && setting.quant[n].adaptive {
			for _, indices := range [][]uint8{setting.quant[n].lpIndex, setting.quant[n].hpIndex} {
				if len(indices) != 0 && uint64(len(indices)) != uint64(width)*uint64(height) {
					return nil, true, fmt.Errorf("%w: JPEG XR output macroblock selection size", ErrInvalid)
				}
			}
		}
	}
	needFlex := bands == 4 && (img.primary.plane.bands == 0 || img.alpha != nil && img.alpha.plane.bands == 0)
	enc := &jxrEncodedStream{stream: *s, bands: bands, tiles: 1}
	for band := range bands {
		enc.bandPackets[band] = newJXRBitWriter(ctx)
		writeJXRPacketChecked(&enc.bandPackets[band], s, band, &setting.quant, setting.trim)
		if enc.bandPackets[band].err != nil {
			return nil, true, enc.bandPackets[band].err
		}
	}
	pipeCtx, pipeCancel := context.WithCancel(ctx)
	defer pipeCancel()
	for band := range bands {
		enc.bandPackets[band].ctx = pipeCtx
		enc.bandPackets[band].noCancel = false
	}
	var bandErrs [4]error
	var wg sync.WaitGroup
	recordBandErr := func(band int, err error) {
		if err != nil {
			bandErrs[band] = err
			pipeCancel()
		}
	}
	quantIndices := func(q *jxrTileQuant, info *jxrMacroInfo, idx int) (int, int) {
		lpIdx, hpIdx := int(info.lpIndex), int(info.hpIndex)
		if q.adaptive {
			lpIdx, hpIdx = 0, 0
			if len(q.lpIndex) != 0 {
				lpIdx = int(q.lpIndex[idx])
			}
			if q.useLP {
				hpIdx = lpIdx
			} else if len(q.hpIndex) != 0 {
				hpIdx = int(q.hpIndex[idx])
			}
		}
		return lpIdx, hpIdx
	}
	wg.Add(1)
	go func() {
		defer wg.Done()
		var rows [2]*jxrTileRow
		var macros [2]jxrEncodedMacro
		dc := [2]jxrDC{newJXRDC(), newJXRDC()}
		defer func() {
			for n := range rows {
				putJXRTileRow(rows[n])
			}
		}()
		for n, p := range planes {
			if p == nil {
				continue
			}
			var err error
			if err = macros[n].prepareLowStorage(p.plane.channels); err != nil {
				recordBandErr(0, err)
				return
			}
			rows[n], err = getJXRTileRow(pipeCtx, width, p.plane.channels)
			if err != nil {
				recordBandErr(0, err)
				return
			}
		}
		w0 := &enc.bandPackets[0]
		for y := range height {
			for _, row := range rows {
				if row != nil {
					row.startRow()
				}
			}
			for x := range width {
				if err := pipeCtx.Err(); err != nil {
					recordBandErr(0, err)
					return
				}
				at := y*width + x
				for n, p := range planes {
					if p == nil {
						continue
					}
					row, q, sc := rows[n], &setting.quant[n], &macros[n]
					lpIdx, hpIdx := quantIndices(q, &p.info[at], at)
					if lpIdx < 0 || lpIdx >= q.lpCount || hpIdx < 0 || hpIdx >= q.hpCount || p.plane.bands < 2 && q.useLP && hpIdx != lpIdx {
						recordBandErr(0, fmt.Errorf("%w: JPEG XR encoder quantization index", ErrInvalid))
						return
					}
					low := p.lowMacro(at)
					vals := sc.workLow
					if p.longWord {
						for i, v := range low {
							vals[i] = int64(v)
						}
					} else {
						var lowOv uint32
						for i, v := range low {
							lowOv |= uint32(v) + 32768
							vals[i] = int64(v)
						}
						if lowOv >= 65536 {
							recordBandErr(0, fmt.Errorf("%w: JPEG XR 16-bit coefficient range", ErrInvalid))
							return
						}
					}
					if p.plane.bands == 3 {
						for ch := range p.plane.channels {
							cnt := 16
							if ch != 0 && p.plane.color == 1 {
								cnt = 4
							} else if ch != 0 && p.plane.color == 2 {
								cnt = 8
							}
							for k := 1; k < cnt; k++ {
								if options.exact && vals[ch*16+k] != 0 {
									recordBandErr(0, fmt.Errorf("%w: JPEG XR omitted lowpass precision", ErrUnsupported))
									return
								}
								vals[ch*16+k] = 0
							}
						}
					}
					if err := quantJXRLowChecked(pipeCtx, &p.plane, vals, q.dc[:p.plane.channels], q.lp[lpIdx][:p.plane.channels], p.longWord, options.exact); err != nil {
						recordBandErr(0, err)
						return
					}
					clear(sc.dc)
					clear(sc.lp)
					for ch := range p.plane.channels {
						sc.dc[ch] = vals[ch*16]
						copy(sc.lp[ch][1:], vals[ch*16+1:(ch+1)*16])
					}
					sc.cache = row.current.low
					storeJXRLowChecked(&p.plane, sc.dc[:p.plane.channels], sc.lp[:p.plane.channels], uint8(lpIdx), &sc.cache)
					if _, err := applyJXRDCChecked(&p.plane, sc.dc[:p.plane.channels], &row.left.low, &row.top[x].low, &row.corner.low, x == 0, y == 0, true); err != nil {
						recordBandErr(0, err)
						return
					}
					if err := checkJXRWords(sc.dc[:p.plane.channels], p.longWord); err != nil {
						recordBandErr(0, err)
						return
					}
					dc[n].writeChecked(w0, &p.plane, sc.dc, x == width-1 || x%16 == 0)
					if w0.err != nil {
						recordBandErr(0, w0.err)
						return
					}
					current := jxrTileNeighbor{low: sc.cache, pattern: row.current.pattern}
					if err := row.advance(x, &current); err != nil {
						recordBandErr(0, err)
						return
					}
				}
			}
		}
		w0.align()
		recordBandErr(0, w0.err)
	}()
	wg.Add(1)
	go func() {
		defer wg.Done()
		var rows [2]*jxrTileRow
		var macros [2]jxrEncodedMacro
		lp := [2]jxrLP{newJXRLP(), newJXRLP()}
		defer func() {
			for n := range rows {
				putJXRTileRow(rows[n])
			}
		}()
		for n, p := range planes {
			if p == nil || p.plane.bands == 3 {
				continue
			}
			var err error
			if err = macros[n].prepareLowStorage(p.plane.channels); err != nil {
				recordBandErr(1, err)
				return
			}
			rows[n], err = getJXRTileRow(pipeCtx, width, p.plane.channels)
			if err != nil {
				recordBandErr(1, err)
				return
			}
		}
		w1 := &enc.bandPackets[1]
		for y := range height {
			for _, row := range rows {
				if row != nil {
					row.startRow()
				}
			}
			for x := range width {
				if err := pipeCtx.Err(); err != nil {
					recordBandErr(1, err)
					return
				}
				at := y*width + x
				for n, p := range planes {
					if p == nil || p.plane.bands == 3 {
						continue
					}
					row, q, sc := rows[n], &setting.quant[n], &macros[n]
					lpIdx, hpIdx := quantIndices(q, &p.info[at], at)
					if lpIdx < 0 || lpIdx >= q.lpCount || hpIdx < 0 || hpIdx >= q.hpCount || p.plane.bands < 2 && q.useLP && hpIdx != lpIdx {
						recordBandErr(1, fmt.Errorf("%w: JPEG XR encoder quantization index", ErrInvalid))
						return
					}
					low := p.lowMacro(at)
					vals := sc.workLow
					if p.longWord {
						for i, v := range low {
							vals[i] = int64(v)
						}
					} else {
						var lowOv uint32
						for i, v := range low {
							lowOv |= uint32(v) + 32768
							vals[i] = int64(v)
						}
						if lowOv >= 65536 {
							recordBandErr(1, fmt.Errorf("%w: JPEG XR 16-bit coefficient range", ErrInvalid))
							return
						}
					}
					if err := quantJXRLowChecked(pipeCtx, &p.plane, vals, q.dc[:p.plane.channels], q.lp[lpIdx][:p.plane.channels], p.longWord, options.exact); err != nil {
						recordBandErr(1, err)
						return
					}
					clear(sc.dc)
					clear(sc.lp)
					for ch := range p.plane.channels {
						sc.dc[ch] = vals[ch*16]
						copy(sc.lp[ch][1:], vals[ch*16+1:(ch+1)*16])
					}
					sc.cache = row.current.low
					storeJXRLowChecked(&p.plane, sc.dc[:p.plane.channels], sc.lp[:p.plane.channels], uint8(lpIdx), &sc.cache)
					mode, err := applyJXRDCChecked(&p.plane, sc.dc[:p.plane.channels], &row.left.low, &row.top[x].low, &row.corner.low, x == 0, y == 0, true)
					if err != nil {
						recordBandErr(1, err)
						return
					}
					if err := applyJXRLPChecked(&p.plane, sc.lp[:p.plane.channels], mode, uint8(lpIdx), &row.left.low, &row.top[x].low, true); err != nil {
						recordBandErr(1, err)
						return
					}
					for ch := range p.plane.channels {
						if err := checkJXRWords(sc.lp[ch][1:], p.longWord); err != nil {
							recordBandErr(1, err)
							return
						}
					}
					if !q.useDC && q.lpCount > 1 {
						writeJXRQPIndex(w1, q.lpCount, lpIdx)
						if w1.err != nil {
							recordBandErr(1, w1.err)
							return
						}
					}
					lp[n].writeChecked(w1, &p.plane, sc.lp, x%16 == 0, x == width-1 || x%16 == 0, sc.flags)
					if w1.err != nil {
						recordBandErr(1, w1.err)
						return
					}
					current := jxrTileNeighbor{low: sc.cache, pattern: row.current.pattern}
					if err := row.advance(x, &current); err != nil {
						recordBandErr(1, err)
						return
					}
				}
			}
		}
		w1.align()
		recordBandErr(1, w1.err)
	}()
	if bands >= 3 {
		var flexCh chan int
		var flexFree chan int
		var chunks [4]jxrFreqFlexChunk
		if needFlex {
			flexCh = make(chan int, len(chunks))
			flexFree = make(chan int, len(chunks))
			for ci := range chunks {
				for n, p := range planes {
					if p != nil && p.plane.bands == 0 {
						slab := make([]int32, 16*p.plane.channels*256)
						for mi := range 16 {
							chunks[ci].items[mi].high[n] = slab[mi*p.plane.channels*256 : (mi+1)*p.plane.channels*256]
						}
					}
				}
				flexFree <- ci
			}
			wg.Add(1)
			go func() {
				defer wg.Done()
				w3 := &enc.bandPackets[3]
				for ci := range flexCh {
					if pipeCtx.Err() == nil && w3.err == nil {
						ch := &chunks[ci]
						for mi := range ch.count {
							for n, p := range planes {
								if p != nil && p.plane.bands == 0 {
									writeJXRHighFlexChecked(w3, &p.plane, ch.items[mi].bits[n], setting.trim, ch.items[mi].high[n], options.exact)
									if w3.err != nil {
										recordBandErr(3, w3.err)
										break
									}
								}
							}
							if w3.err != nil {
								break
							}
						}
					}
					flexFree <- ci
				}
				if w3.err == nil && pipeCtx.Err() == nil {
					w3.align()
					recordBandErr(3, w3.err)
				}
			}()
		} else if bands == 4 {
			enc.bandPackets[3].align()
			recordBandErr(3, enc.bandPackets[3].err)
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			if needFlex {
				defer close(flexCh)
			}
			var rows [2]*jxrTileRow
			var macros [2]jxrEncodedMacro
			var localHigh [2][]int32
			hp := [2]jxrHP{newJXRHP(), newJXRHP()}
			defer func() {
				for n := range rows {
					putJXRTileRow(rows[n])
				}
			}()
			for n, p := range planes {
				if p == nil {
					continue
				}
				if err := macros[n].prepareLowStorage(p.plane.channels); err != nil {
					recordBandErr(2, err)
					return
				}
				if p.plane.bands < 2 {
					var err error
					rows[n], err = getJXRTileRow(pipeCtx, width, p.plane.channels)
					if err != nil {
						recordBandErr(2, err)
						return
					}
					if !needFlex || p.plane.bands != 0 {
						localHigh[n] = make([]int32, p.plane.channels*256)
					}
				}
			}
			w2 := &enc.bandPackets[2]
			chunkIdx := -1
			if needFlex {
				chunkIdx = <-flexFree
				chunks[chunkIdx].count = 0
			}
			flushChunk := func() bool {
				if !needFlex || chunkIdx < 0 || chunks[chunkIdx].count == 0 {
					return true
				}
				flexCh <- chunkIdx
				chunkIdx = <-flexFree
				chunks[chunkIdx].count = 0
				return pipeCtx.Err() == nil
			}
			for y := range height {
				for _, row := range rows {
					if row != nil {
						row.startRow()
					}
				}
				for x := range width {
					if err := pipeCtx.Err(); err != nil {
						recordBandErr(2, err)
						return
					}
					at := y*width + x
					mi := 0
					if needFlex {
						mi = chunks[chunkIdx].count
					}
					for n, p := range planes {
						if p == nil {
							continue
						}
						q, sc := &setting.quant[n], &macros[n]
						lpIdx, hpIdx := quantIndices(q, &p.info[at], at)
						if lpIdx < 0 || lpIdx >= q.lpCount || hpIdx < 0 || hpIdx >= q.hpCount || p.plane.bands < 2 && q.useLP && hpIdx != lpIdx {
							recordBandErr(2, fmt.Errorf("%w: JPEG XR encoder quantization index", ErrInvalid))
							return
						}
						highSrc := p.highMacro(at)
						if !p.longWord {
							var highOv uint32
							for _, v := range highSrc {
								highOv |= uint32(v) + 32768
							}
							if highOv >= 65536 {
								recordBandErr(2, fmt.Errorf("%w: JPEG XR 16-bit coefficient range", ErrInvalid))
								return
							}
						}
						if p.plane.bands >= 2 {
							if options.exact {
								for ch := range p.plane.channels {
									blks := 16
									if ch != 0 && p.plane.color == 1 {
										blks = 4
									} else if ch != 0 && p.plane.color == 2 {
										blks = 8
									}
									for blk := range blks {
										for k := 1; k < 16; k++ {
											if highSrc[ch*256+blk*16+k] != 0 {
												recordBandErr(2, fmt.Errorf("%w: JPEG XR omitted highpass precision", ErrUnsupported))
												return
											}
										}
									}
								}
							}
							continue
						}
						low := p.lowMacro(at)
						vals := sc.workLow
						for i, v := range low {
							vals[i] = int64(v)
						}
						if err := quantJXRLowChecked(pipeCtx, &p.plane, vals, q.dc[:p.plane.channels], q.lp[lpIdx][:p.plane.channels], p.longWord, options.exact); err != nil {
							recordBandErr(2, err)
							return
						}
						clear(sc.dc)
						clear(sc.lp)
						for ch := range p.plane.channels {
							sc.dc[ch] = vals[ch*16]
							copy(sc.lp[ch][1:], vals[ch*16+1:(ch+1)*16])
						}
						if needFlex && p.plane.bands == 0 {
							sc.high = chunks[chunkIdx].items[mi].high[n]
						} else {
							sc.high = localHigh[n]
						}
						copy(sc.high[:len(highSrc)], highSrc)
						if err := p.prepareHighpass(pipeCtx, q, lpIdx, hpIdx, options.exact, sc); err != nil {
							recordBandErr(2, err)
							return
						}
						if !q.useLP && q.hpCount > 1 {
							writeJXRQPIndex(w2, q.hpCount, hpIdx)
							if w2.err != nil {
								recordBandErr(2, w2.err)
								return
							}
						}
						row := rows[n]
						pattern := row.current.pattern
						if err := makeJXRHighPatternChecked(&p.plane, sc.high, hp[n].model.bits, pattern); err != nil {
							recordBandErr(2, err)
							return
						}
						residual := row.residual
						hp[n].cbp.residualChecked(&p.plane, pattern, row.left.pattern, row.top[x].pattern, x == 0, y == 0, residual)
						hp[n].cbp.writeChecked(w2, &p.plane, residual)
						if w2.err != nil {
							recordBandErr(2, w2.err)
							return
						}
						control := jxrHPControl{vertical: sc.scanMode == 1, spatial: false, reset: x%16 == 0, adapt: x == width-1 || x%16 == 0, trim: setting.trim}
						flexBits := hp[n].writeChecked(w2, &p.plane, pattern, control, sc.high, options.exact)
						if w2.err != nil {
							recordBandErr(2, w2.err)
							return
						}
						if needFlex && p.plane.bands == 0 {
							chunks[chunkIdx].items[mi].bits[n] = flexBits
						}
						current := jxrTileNeighbor{low: row.current.low, pattern: pattern}
						if err := row.advance(x, &current); err != nil {
							recordBandErr(2, err)
							return
						}
					}
					if needFlex {
						chunks[chunkIdx].count++
						if chunks[chunkIdx].count == len(chunks[chunkIdx].items) {
							if !flushChunk() {
								return
							}
						}
					}
				}
			}
			if needFlex && chunkIdx >= 0 && chunks[chunkIdx].count > 0 {
				flexCh <- chunkIdx
			}
			w2.align()
			recordBandErr(2, w2.err)
		}()
	}
	wg.Wait()
	for band := range bands {
		enc.bandPackets[band].ctx = ctx
	}
	var firstErr error
	for band := range bands {
		if bandErrs[band] != nil {
			if firstErr == nil || (errors.Is(firstErr, context.Canceled) && !errors.Is(bandErrs[band], context.Canceled)) {
				firstErr = bandErrs[band]
			}
		}
	}
	if firstErr != nil {
		for band := range bands {
			enc.bandPackets[band].reset()
		}
		return nil, true, firstErr
	}
	base := uint64(0)
	for band := range bands {
		length := uint64(len(enc.bandPackets[band].data))
		enc.stream.packets[band] = base
		base += length
	}
	enc.payloadBytes = base
	return enc, true, nil
}

// checkOutput 校验变换系数与输出头部的布局，允许独立选择包布局及显示方向
// 入参: s 所属码流头部
// 返回: error 参数、字段或系数容量错误
func (img *jxrCoefficientImage) checkOutput(s *jxrStream) error {
	if img == nil || s == nil {
		return fmt.Errorf("%w: JPEG XR output coefficient image", ErrInvalid)
	}
	h := &s.header
	if err := checkJXRHeader(h); err != nil {
		return err
	}
	old := &img.header
	if old.width != h.width || old.height != h.height || old.top != h.top || old.left != h.left || old.bottom != h.bottom || old.right != h.right || old.color != h.color || old.depth != h.depth || old.overlap != h.overlap || old.hardTiles != h.hardTiles || old.longWord != h.longWord || old.redBlue != h.redBlue || !slices.Equal(old.columns, h.columns) || !slices.Equal(old.rows, h.rows) {
		return fmt.Errorf("%w: JPEG XR output coefficient header", ErrInvalid)
	}
	if h.alpha != (s.alpha != nil) || (img.alpha != nil) != (s.alpha != nil) || s.alpha != nil && s.alpha.bands < s.primary.bands {
		return fmt.Errorf("%w: JPEG XR output coefficient alpha", ErrInvalid)
	}
	count := uint64(h.columns[len(h.columns)-1]) * uint64(h.rows[len(h.rows)-1])
	descriptors := [2]*jxrPlane{&s.primary, s.alpha}
	for n, p := range [2]*jxrCoefficients{&img.primary, img.alpha} {
		if p == nil {
			continue
		}
		if err := checkJXRPlaneHeader(h, &p.plane, n != 0); err != nil {
			return err
		}
		if !p.plane.equal(*descriptors[n]) || p.longWord != h.longWord || uint64(len(p.info)) != count || uint64(len(p.low)) != count*uint64(p.plane.channels)*16 || uint64(len(p.high)) != count*uint64(p.plane.channels)*256 {
			return fmt.Errorf("%w: JPEG XR output coefficient layout", ErrInvalid)
		}
	}
	return nil
}

// writeStreamTo 共用实际分块包编码并回填固定宽度索引，完整系数保持只读且包缓冲逐块复用
// 入参: ctx 已规范化Context, w 可定位输出, source 图像头部, options 分块参数
// 返回: error 格式、精度、取消、定位或写入错误
func (state *jxrCoefficientImage) writeStreamTo(ctx context.Context, w io.WriteSeeker, source *jxrStream, options jxrStreamOutput) error {
	if state == nil || source == nil {
		return fmt.Errorf("%w: incremental stream parameters", ErrInvalid)
	}
	if !options.validated {
		if err := state.checkOutput(source); err != nil {
			return err
		}
	}
	ps, err := beginJXRPacketStream(ctx, w, source, options)
	if err != nil {
		return err
	}
	if ps.tiles == 1 && !ps.stream.header.frequency && options.workers > 1 && options.mutableCoeff {
		enc, done, err := state.encodeSingleTileSpatialParallel(ctx, &ps.stream, options)
		if err != nil {
			return err
		}
		if done {
			if err := ps.commitTile(ctx, w, 0, &enc.bandPackets); err != nil {
				return err
			}
			return ps.finish(ctx, w)
		}
	}
	var packets [4]jxrBitWriter
	output := jxrTileOutput{exact: options.exact, validated: true, mutableCoeff: options.mutableCoeff}
	for band := range ps.bands {
		packets[band] = newJXRBitWriter(ctx)
		if packets[band].err != nil {
			return packets[band].err
		}
		output.packet[band] = &packets[band]
	}
	for index, plane := range [2]*jxrPlane{&ps.stream.primary, ps.stream.alpha} {
		if plane != nil && (!options.mutableCoeff || plane.bands >= 2) {
			output.macro[index].high = make([]int32, plane.channels*256)
		}
	}
	for ordinal := range ps.tiles {
		if err := ctx.Err(); err != nil {
			return err
		}
		tile := ordinal
		if options.rowOrder && ps.stream.header.transform&5 != 0 {
			tile = jxrDisplayTileIndex(&ps.stream.header, ordinal)
		}
		setting := &options.tiles[0]
		if len(options.tiles) != 1 {
			setting = &options.tiles[tile]
		}
		output.quant, output.trim = setting.quant, setting.trim
		for band := range ps.bands {
			packet := &packets[band]
			clear(packet.data)
			packet.data, packet.bit = packet.data[:0], 0
		}
		if _, err := state.writeTile(ctx, source, tile, &output); err != nil {
			return err
		}
		if err := ps.commitTile(ctx, w, tile, &packets); err != nil {
			return err
		}
	}
	return ps.finish(ctx, w)
}

// commitTile 记录偏移并按频带顺序写出单块包字节
// 入参: ctx 已规范化Context, w 可定位输出, tile 编码分块序号, packets 单块已编码频带包
// 返回: error 溢出、取消或I/O错误
func (ps *jxrPacketStream) commitTile(ctx context.Context, w io.WriteSeeker, tile int, packets *[4]jxrBitWriter) error {
	for band := range ps.bands {
		length := uint64(len(packets[band].data))
		if ps.total > uint64(math.MaxInt64-ps.position) || length > uint64(math.MaxInt64-ps.position)-ps.total {
			return fmt.Errorf("%w: incremental combined packet byte capacity", ErrInvalid)
		}
		ps.stream.packets[tile*ps.bands+band] = ps.total - ps.prefix
		if err := writeEncoderOutput(ctx, w, packets[band].data); err != nil {
			return err
		}
		ps.total += length
	}
	return nil
}

// finish 在需要时回填码流包偏移索引表
// 入参: ctx 已规范化Context, w 可定位输出
// 返回: error 定位、写入或取消错误
func (ps *jxrPacketStream) finish(ctx context.Context, w io.WriteSeeker) error {
	if ps.stream.header.index {
		if err := patchJXRStreamIndexTable(ctx, w, ps.position, ps.indexAt, ps.total, ps.stream.packets); err != nil {
			return err
		}
	}
	return ctx.Err()
}
