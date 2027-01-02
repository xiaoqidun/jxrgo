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
	"fmt"
	"image"
	"io"
	"math"
	"slices"
)

// ImageInput 指定多图文件中的一幅原生图像及其编码选项，Options为nil采用无损JXR
// Raster、Tiles与Rows三选一，可自由混排流式编码多页或主图与预览图
// Info或Raster.Info中的ImageType控制预览及页序列语义
type ImageInput struct {
	Raster  *Raster
	Info    Info
	Tiles   RasterTileReader
	Rows    RasterRowReader
	Options *EncodeOptions
}

// FileEncodeOptions 指定多图文件的可选编码暂存选项
// Scratch提供写入普通顺序io.Writer时的可选外部可定位暂存，须支持从零点随机读写与扩展
type FileEncodeOptions struct {
	Scratch io.ReadWriteSeeker
}

// jxrFileImagePlan 保存预览格式校验所需的固定标识，不缓存编码图像
type jxrFileImagePlan struct {
	identifier [16]byte
}

// jxrTileImagePlan 保存调用前的独占元数据和量化配置快照，不保留其他图像的系数或样本
type jxrTileImagePlan struct {
	info       Info
	read       RasterTileReader
	rows       RasterRowReader
	raster     *Raster
	options    EncodeOptions
	identifier [16]byte
}

// jxrScanImageDirectories 顺序校验容器目录链，保留指定目录的视图并收集各目录偏移
// 入参: ctx Context, current 首目录视图, anchor 环路检测锚点偏移, index 目标序号, read 目录读取回调
// 返回: jxrDirectory 选中目录视图, int 目录总数, []uint64 完整目录偏移表, error 目录、序号或取消错误
func jxrScanImageDirectories(ctx context.Context, current jxrDirectory, anchor uint64, index int, read func(uint64) (jxrDirectory, error)) (jxrDirectory, int, []uint64, error) {
	length := current.dataSize()
	selected := jxrDirectory{}
	power, span, count := uint64(1), uint64(0), 0
	offset := anchor
	var offsets []uint64
	for {
		if err := ctx.Err(); err != nil {
			return jxrDirectory{}, 0, nil, err
		}
		offsets = append(offsets, offset)
		if count == index {
			selected = current
		}
		count++
		next := uint64(current.next)
		if next == 0 {
			break
		}
		span++
		if next == anchor || uint64(count) > length/2 {
			return jxrDirectory{}, 0, nil, fmt.Errorf("%w: JPEG XR image directory cycle", ErrInvalid)
		}
		if span == power {
			anchor, power, span = next, power*2, 0
		}
		offset = next
		var err error
		current, err = read(next)
		if err != nil {
			return jxrDirectory{}, 0, nil, err
		}
	}
	if index >= count {
		return jxrDirectory{}, 0, nil, fmt.Errorf("%w: JPEG XR image index", ErrInvalid)
	}
	return selected, count, offsets, nil
}

// cloneJXRReaderAt 复制随机读取视图的只读边界与底层读取源并分配独立缓冲，避免多解码器并发竞争
// 入参: src 原随机读取视图，nil返回nil
// 返回: *jxrReaderAt 独立缓冲的随机读取视图
func cloneJXRReaderAt(src *jxrReaderAt) *jxrReaderAt {
	if src == nil {
		return nil
	}
	return &jxrReaderAt{source: src.source, base: src.base, size: src.size}
}

// EncodeImages 逐图流式编码并写入JXR多图容器文件，支持整图Raster、逐块Tiles与单遍顺序行源Rows自由混排，每图写完后才链接前一目录
// w实现io.WriteSeeker时原地零拷贝直写且须位于文件起点；普通顺序io.Writer优先借用opts.Scratch或内存暂存回填后流式拷贝，不关闭或截断输出
// 入参: ctx Context，nil采用Background, w 目标输出流, images 按目录顺序排列的图像, opts 可选暂存选项
// 返回: error 容器关系、格式、精度、取消、定位或写入错误
func EncodeImages(ctx context.Context, w io.Writer, images []ImageInput, opts *FileEncodeOptions) error {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if w == nil || len(images) == 0 {
		return &FormatError{Op: "EncodeImages", Detail: "JPEG XR image file input"}
	}
	var scratch io.ReadWriteSeeker
	if opts != nil {
		scratch = opts.Scratch
	}
	if ws, ok := w.(io.WriteSeeker); ok {
		return wrapJXRError("EncodeImages", encodeJXRImagesSeeker(ctx, ws, images))
	}
	if scratch != nil {
		if sameInterfaceTarget(w, scratch) {
			return wrapJXRError("EncodeImages", fmt.Errorf("%w: multi-image scratch aliases output", ErrInvalid))
		}
		if err := seekJXRImageOutput(ctx, scratch, 0); err != nil {
			return wrapJXRError("EncodeImages", err)
		}
		if err := encodeJXRImagesSeeker(ctx, scratch, images); err != nil {
			return wrapJXRError("EncodeImages", err)
		}
		endPos, err := scratch.Seek(0, io.SeekCurrent)
		if err != nil {
			return wrapJXRError("EncodeImages", err)
		}
		return wrapJXRError("EncodeImages", copyJXRStageToWriter(ctx, w, scratch, endPos))
	}
	mem := &jxrMemWriteSeeker{ctx: ctx}
	if err := encodeJXRImagesSeeker(ctx, mem, images); err != nil {
		return wrapJXRError("EncodeImages", err)
	}
	return wrapJXRError("EncodeImages", writeEncoderOutput(ctx, w, mem.data))
}

// encodeJXRImagesSeeker 在可定位输出上校验多图源类型并分派纯整图或自由混排多图编码流程
// 入参: ctx 已规范化Context, w 可定位输出, images 按目录顺序排列的图像
// 返回: error 容器关系、格式、精度、取消、定位或写入错误
func encodeJXRImagesSeeker(ctx context.Context, w io.WriteSeeker, images []ImageInput) error {
	hasTiles, hasRows := false, false
	for _, item := range images {
		sources := 0
		if item.Raster != nil {
			sources++
		}
		if item.Tiles != nil {
			sources++
			hasTiles = true
		}
		if item.Rows != nil {
			sources++
			hasRows = true
		}
		if sources != 1 {
			return fmt.Errorf("%w: image input must set exactly one of Raster, Tiles or Rows", ErrInvalid)
		}
	}
	if !hasTiles && !hasRows {
		return encodeJXRImages(ctx, w, images)
	}
	return encodeJXRImagesMixed(ctx, w, images)
}

// encodeJXRImages 执行纯整图多图预检与逐包增量写出，不保留单幅完整压缩缓冲
// 入参: ctx 已规范化Context, w 可定位输出, images 按目录顺序的输入
// 返回: error 元数据、关系、能力、精度、取消或I/O错误
func encodeJXRImages(ctx context.Context, w io.WriteSeeker, images []ImageInput) error {
	if _, err := planJXRImageFile(ctx, images); err != nil {
		return err
	}
	position, err := w.Seek(0, io.SeekCurrent)
	if err != nil {
		return err
	}
	if position != 0 {
		return fmt.Errorf("%w: JPEG XR image file output position", ErrInvalid)
	}
	end, previous := uint64(8), uint64(0)
	for index, input := range images {
		if err := ctx.Err(); err != nil {
			return err
		}
		if end > math.MaxUint32 {
			return fmt.Errorf("%w: JPEG XR image file offset overflow", ErrInvalid)
		}
		options, err := jxrFileImageOptions(input.Options)
		if err != nil {
			return err
		}
		end, previous, err = writeJXRFileImageTo(ctx, w, input.Raster, &options, end, previous, index == len(images)-1)
		if err != nil {
			return err
		}
	}
	return ctx.Err()
}

// planJXRImageFile 预检全部原生存储、编码选项及预览和页序列约束
// 入参: ctx Context, images 图像输入
// 返回: []jxrFileImagePlan 固定计划, error 元数据、关系或取消错误
func planJXRImageFile(ctx context.Context, images []ImageInput) ([]jxrFileImagePlan, error) {
	plans := make([]jxrFileImagePlan, len(images))
	for index, input := range images {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if input.Raster == nil || input.Raster.Bounds().Empty() || len(input.Raster.info.Components) == 0 || input.Raster.native == nil && len(input.Raster.planes) == 0 || input.Raster.native != nil && len(input.Raster.planes) != 0 {
			return nil, fmt.Errorf("%w: JPEG XR image raster", ErrInvalid)
		}
		options, err := jxrFileImageOptions(input.Options)
		if err != nil {
			return nil, err
		}
		if err := checkJXREncodeOptions(options); err != nil {
			return nil, err
		}
		info := input.Raster.info
		if options.SeparateAlpha && !info.Alpha {
			return nil, fmt.Errorf("%w: JPEG XR separate alpha without source alpha", ErrInvalid)
		}
		if info.ImageType&^3 != 0 {
			return nil, fmt.Errorf("%w: JPEG XR image type", ErrInvalid)
		}
		plans[index].identifier, _, err = jxrRasterIdentifier(info, [16]byte{})
		if err != nil {
			return nil, err
		}
	}
	if err := checkJXRImageSequence(ctx, len(images), func(index int) (Info, [16]byte, Orientation) {
		orientation := OrientationNone
		if images[index].Options != nil {
			orientation = images[index].Options.Orientation
		}
		return images[index].Raster.info, plans[index].identifier, orientation
	}); err != nil {
		return nil, err
	}
	return plans, nil
}

// jxrPreviewFormat 检查允许用于不同原始格式图像的预览GUID，完全相同GUID由调用方先行允许
// 入参: id 标准GUID末字节
// 返回: bool 是否为明确列出的预览格式
func jxrPreviewFormat(id byte) bool {
	if id >= 0x20 && id <= 0x25 || id >= 0x2e && id <= 0x33 {
		return true
	}
	switch id {
	case 0x08, 0x0c, 0x0f, 0x1c, 0x2c, 0x44, 0x45, 0x48, 0x4c, 0x4d, 0x50, 0x54, 0x56:
		return true
	default:
		return false
	}
}

// jxrFileImageOptions 校验并复制单幅多图选项并确保输出格式为FormatJXR
// 入参: original 当前图像选项
// 返回: EncodeOptions 独立选项副本, error 文件类型错误
func jxrFileImageOptions(original *EncodeOptions) (EncodeOptions, error) {
	options := EncodeOptions{}
	if original != nil {
		options = *original
	}
	if options.Format != FormatUnknown && options.Format != FormatJXR {
		return options, fmt.Errorf("%w: JPEG XR multi-image file format", ErrInvalid)
	}
	options.Format = FormatJXR
	return options, nil
}

// writeJXRFileImageTo 逐包写一幅原图，完成索引、长度和偶数填充后才链接前图
// 入参: ctx Context, w 可定位输出, raster 当前原生图像, options 图像编码选项, start 当前目录位置, previous 前一链接位置, last 是否最后图像
// 返回: uint64 文件结束位置, uint64 当前链接位置, error 格式、精度、取消或I/O错误
func writeJXRFileImageTo(ctx context.Context, w io.WriteSeeker, raster *Raster, options *EncodeOptions, start, previous uint64, last bool) (uint64, uint64, error) {
	if start < 8 || start > math.MaxUint32 || options == nil {
		return 0, 0, fmt.Errorf("%w: incremental image file parameters", ErrInvalid)
	}
	var end, link uint64
	var err error
	if options.Uncompressed {
		selected := *options
		meta := jxrWithContainerMetadata(raster.info, &selected)
		reader := func(cbCtx context.Context, y int, target *Raster) error {
			for idx, comp := range target.info.Components {
				srcComp, cErr := raster.component(idx)
				if cErr != nil {
					return cErr
				}
				srcX0 := srcComp.info.Bounds.Min.X
				srcY0 := srcComp.info.Bounds.Min.Y + y/int(comp.YStep)
				if cErr := copyJXRComponentRect(cbCtx, &target.planes[idx], srcComp, srcX0, srcY0, comp.Bounds.Dx(), comp.Bounds.Dy()); cErr != nil {
					return cErr
				}
			}
			return nil
		}
		end, link, err = encodeJXRRowsUncompressedPreparedAt(ctx, w, meta, reader, selected, start)
	} else if options.SeparateAlpha {
		end, link, err = writeJXRSeparateFileAt(ctx, w, raster, *options, start)
	} else {
		layout, output, planErr := makeJXREncodingPlan(ctx, raster, options)
		if planErr != nil {
			return 0, 0, planErr
		}
		end, link, err = writeJXRFileAt(ctx, w, jxrWithContainerMetadata(raster.info, options), &layout, output.stream, start, func(settings jxrStreamOutput) error {
			return encodeJXRCodestreamTo(ctx, w, raster, layout, settings)
		})
	}
	if err != nil {
		return 0, 0, err
	}
	return finishJXRImageOutput(ctx, w, start, end, previous, link, last, "incremental image file")
}

// relocateJXRImageDirectory 共用完整图像及仅目录前缀的地址重定位，不读取或推测压缩包
// 入参: data 目录位于八的独占文件缓冲或前缀, start 当前目录在完整文件中的起点
// 返回: uint64 全文件目录链接位置, error 目录、类型、地址或溢出错误
func relocateJXRImageDirectory(data []byte, start uint64) (uint64, error) {
	if start < 8 || start&1 != 0 || start > math.MaxUint32 {
		return 0, fmt.Errorf("%w: JPEG XR relocated directory position", ErrInvalid)
	}
	directory, err := readJXRDirectory(data)
	if err != nil || binary.LittleEndian.Uint32(data[4:]) != 8 || directory.next != 0 {
		return 0, fmt.Errorf("%w: JPEG XR generated image directory", ErrInvalid)
	}
	link := start + 2 + uint64(len(directory.entries))
	if link > math.MaxUint32 {
		return 0, fmt.Errorf("%w: JPEG XR relocated directory offset overflow", ErrInvalid)
	}
	for index := range len(directory.entries) / 12 {
		entry := directory.entries[index*12 : (index+1)*12]
		tag, typ := binary.LittleEndian.Uint16(entry), binary.LittleEndian.Uint16(entry[2:])
		if typ == 0 || typ > 12 {
			return 0, fmt.Errorf("%w: JPEG XR generated field type", ErrInvalid)
		}
		count := uint64(binary.LittleEndian.Uint32(entry[4:]))
		width := jxrTIFFTypeWidth[typ]
		size := width * count
		if (tag == 0x8769 || tag == 0x8825) && typ == 4 && count == 1 {
			if start > 8 {
				localOffset := uint64(binary.LittleEndian.Uint32(entry[8:]))
				if err := relocateJXRSubIFD(data, localOffset, start-8, tag == 0x8769, nil); err != nil {
					return 0, err
				}
				position := localOffset + start - 8
				if position > math.MaxUint32 {
					return 0, fmt.Errorf("%w: JPEG XR relocated Sub-IFD offset overflow", ErrInvalid)
				}
				binary.LittleEndian.PutUint32(entry[8:], uint32(position))
			}
			continue
		}
		if size > 4 || tag == 0xbcc0 || tag == 0xbcc2 {
			position := uint64(binary.LittleEndian.Uint32(entry[8:])) + start - 8
			if position > math.MaxUint32 {
				return 0, fmt.Errorf("%w: JPEG XR relocated field offset overflow", ErrInvalid)
			}
			binary.LittleEndian.PutUint32(entry[8:], uint32(position))
		}
	}
	return link, nil
}

// finishJXRImageOutput 校验32位容器偏移、执行偶数边界填充并最后提交前一目录链接，不在未完成图像上提前建立链接
// 入参: ctx Context, w 可定位输出, start 当前目录, end 当前图像结束位置, previous 前一链接位置, link 当前链接位置, last 是否末图, scope 错误范围前缀
// 返回: uint64 文件结束位置, uint64 当前链接位置, error 溢出、取消、定位或写入错误
func finishJXRImageOutput(ctx context.Context, w io.WriteSeeker, start, end, previous, link uint64, last bool, scope string) (uint64, uint64, error) {
	if end > math.MaxUint32 {
		return 0, 0, fmt.Errorf("%w: %s output offset overflow", ErrInvalid, scope)
	}
	if !last && end&1 != 0 {
		if end == math.MaxUint32 {
			return 0, 0, fmt.Errorf("%w: %s alignment offset overflow", ErrInvalid, scope)
		}
		if err := writeEncoderOutput(ctx, w, []byte{0}); err != nil {
			return 0, 0, err
		}
		end++
	}
	if previous != 0 {
		if err := seekJXRImageOutput(ctx, w, previous); err != nil {
			return 0, 0, err
		}
		var next [4]byte
		binary.LittleEndian.PutUint32(next[:], uint32(start))
		if err := writeEncoderOutput(ctx, w, next[:]); err != nil {
			return 0, 0, err
		}
		if err := seekJXRImageOutput(ctx, w, end); err != nil {
			return 0, 0, err
		}
	}
	return end, link, ctx.Err()
}

// seekJXRImageOutput 检查输出定位结果，保留底层错误并响应取消
// 入参: ctx Context, w 可定位输出, position 文件绝对位置
// 返回: error 定位协议、底层或取消错误
func seekJXRImageOutput(ctx context.Context, w io.WriteSeeker, position uint64) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	actual, err := w.Seek(int64(position), io.SeekStart)
	if err != nil {
		return err
	}
	if actual != int64(position) {
		return fmt.Errorf("%w: JPEG XR output seek position", ErrInvalid)
	}
	return nil
}

// checkJXRImageSequence 共用容器页序列和预览对应规则，不要求源已持有完整样本或建立全部编码索引
// 入参: ctx Context, count 图像数, describe 按序返回已校验且调用期间不变的描述、GUID和请求方向
// 返回: error 页标志、实际编码尺寸、预览对应、格式或取消错误
func checkJXRImageSequence(ctx context.Context, count int, describe func(int) (Info, [16]byte, Orientation)) error {
	var dimensions [2]image.Point
	pages := ImageTypeDefault
	for index := range count {
		if err := ctx.Err(); err != nil {
			return err
		}
		info, _, orientation := describe(index)
		if info.ImageType&^3 != 0 || orientation > OrientationRotate90FlipXY {
			return fmt.Errorf("%w: JPEG XR image type or orientation", ErrInvalid)
		}
		if index == 0 {
			pages = info.ImageType & ImageTypePage
		}
		if info.ImageType&ImageTypePage != pages {
			return fmt.Errorf("%w: JPEG XR mixed page image types", ErrInvalid)
		}
		if pages != 0 {
			format, err := rasterPixelFormat(info)
			if err != nil {
				return err
			}
			transform, err := jxrInputTransform(info, format.color, uint8(orientation))
			if err != nil {
				return err
			}
			shape := info.Bounds.Size()
			if transform&4 != 0 {
				shape.X, shape.Y = shape.Y, shape.X
			}
			group := int(info.ImageType & ImageTypePreview)
			if dimensions[group] != (image.Point{}) && dimensions[group] != shape {
				return fmt.Errorf("%w: JPEG XR page image dimensions", ErrInvalid)
			}
			dimensions[group] = shape
		}
	}
	base := 0
	for index := range count {
		if err := ctx.Err(); err != nil {
			return err
		}
		info, identifier, _ := describe(index)
		if info.ImageType&ImageTypePreview == 0 {
			continue
		}
		for base < count {
			if err := ctx.Err(); err != nil {
				return err
			}
			other, _, _ := describe(base)
			if other.ImageType&ImageTypePreview == 0 {
				break
			}
			base++
		}
		if base == count {
			return fmt.Errorf("%w: JPEG XR preview without image", ErrInvalid)
		}
		_, original, _ := describe(base)
		if identifier != original && !jxrPreviewFormat(identifier[15]) {
			return fmt.Errorf("%w: JPEG XR preview pixel format", ErrInvalid)
		}
		base++
	}
	return ctx.Err()
}

// encodeJXRImagesMixed 逐图流式编码自由混排的整图Raster、逐块Tiles与单遍行源Rows多图JXR容器，每图写完后才链接前一目录
// 入参: ctx 已规范化Context, w 可定位输出, images 按目录顺序排列的多图输入
// 返回: error 参数、描述、对应关系、能力、精度、提供器、取消或I/O错误
func encodeJXRImagesMixed(ctx context.Context, w io.WriteSeeker, images []ImageInput) error {
	plans, err := planJXRMixedImageFile(ctx, images)
	if err != nil {
		return err
	}
	position, err := w.Seek(0, io.SeekCurrent)
	if err != nil {
		return err
	}
	if position != 0 {
		return fmt.Errorf("%w: JPEG XR image file output position", ErrInvalid)
	}
	end, previous := uint64(8), uint64(0)
	for index := range plans {
		if err := ctx.Err(); err != nil {
			return err
		}
		if end > math.MaxUint32 {
			return fmt.Errorf("%w: JPEG XR image file offset overflow", ErrInvalid)
		}
		plan := &plans[index]
		options, err := jxrFileImageOptions(&plan.options)
		if err != nil {
			return err
		}
		if plan.raster != nil {
			end, previous, err = writeJXRFileImageTo(ctx, w, plan.raster, &options, end, previous, index == len(plans)-1)
		} else if plan.read != nil {
			end, previous, err = writeJXRTileFileImageTo(ctx, w, plan, options, end, previous, index == len(plans)-1)
		} else {
			end, previous, err = writeJXRRowFileImageTo(ctx, w, plan, options, end, previous, index == len(plans)-1)
		}
		if err != nil {
			return err
		}
	}
	return ctx.Err()
}

// planJXRMixedImageFile 统一预检Raster、Tiles与Rows混排多图的元数据、页序列关系与独占量化快照
// 入参: ctx Context, images 多图输入
// 返回: []jxrTileImagePlan 独占快照, error 元数据、选项、关系或取消错误
func planJXRMixedImageFile(ctx context.Context, images []ImageInput) ([]jxrTileImagePlan, error) {
	plans := make([]jxrTileImagePlan, len(images))
	for index, input := range images {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		options, err := jxrFileImageOptions(input.Options)
		if err != nil {
			return nil, err
		}
		if err := checkJXREncodeOptions(options); err != nil {
			return nil, err
		}
		if input.Raster != nil {
			if input.Raster.Bounds().Empty() || len(input.Raster.info.Components) == 0 || input.Raster.native == nil && len(input.Raster.planes) == 0 || input.Raster.native != nil && len(input.Raster.planes) != 0 {
				return nil, fmt.Errorf("%w: JPEG XR image raster", ErrInvalid)
			}
			info := input.Raster.info
			if options.SeparateAlpha && !info.Alpha {
				return nil, fmt.Errorf("%w: JPEG XR separate alpha without source alpha", ErrInvalid)
			}
			identifier, _, err := jxrRasterIdentifier(info, [16]byte{})
			if err != nil {
				return nil, err
			}
			plans[index] = jxrTileImagePlan{info: info, raster: input.Raster, options: options, identifier: identifier}
			continue
		}
		if input.Tiles != nil && (options.TileSize.X == 0 || options.TileSize.Y == 0) {
			return nil, fmt.Errorf("%w: tiled images require explicit tiles", ErrUnsupported)
		}
		info, err := prepareJXRTileInfo(ctx, input.Info, options)
		if err != nil {
			return nil, err
		}
		if options.SeparateAlpha && !info.Alpha {
			return nil, fmt.Errorf("%w: JPEG XR separate alpha without source alpha", ErrInvalid)
		}
		clearJXRMergedMetadata(&options)
		identifier, format, err := jxrRasterIdentifier(info, [16]byte{})
		if err != nil {
			return nil, err
		}
		if input.Tiles != nil {
			reader := input.Tiles
			wrapped := func(ctx context.Context, region image.Rectangle, target *Raster) error {
				if err := reader(ctx, region, target); err != nil {
					return jxrCallbackError{err: err}
				}
				return nil
			}
			plans[index] = jxrTileImagePlan{info: info, read: wrapped, options: options, identifier: identifier}
			continue
		}
		if !options.Uncompressed && options.TileSize == (image.Point{}) {
			resolved := jxrResolveEncodeOptions(options)
			if resolved.TileSize == (image.Point{}) {
				tileSize, err := jxrDefaultRowTileSize(info, format, resolved)
				if err != nil {
					return nil, err
				}
				options.TileSize = tileSize
			}
		}
		reader := input.Rows
		wrapped := func(ctx context.Context, y int, target *Raster) error {
			if err := reader(ctx, y, target); err != nil {
				return jxrCallbackError{err: err}
			}
			return nil
		}
		plans[index] = jxrTileImagePlan{info: info, rows: wrapped, options: options, identifier: identifier}
	}
	if err := checkJXRImageSequence(ctx, len(plans), func(index int) (Info, [16]byte, Orientation) {
		return plans[index].info, plans[index].identifier, plans[index].options.Orientation
	}); err != nil {
		return nil, err
	}
	for index := range plans {
		plan := &plans[index]
		if plan.raster != nil || plan.options.Uncompressed {
			continue
		}
		options, err := snapshotJXRTileOptions(ctx, plan.info, plan.options)
		if err != nil {
			return nil, err
		}
		plan.options = options
	}
	return plans, ctx.Err()
}

// clearJXRMergedMetadata 清空已合并并深拷贝至目标Info的容器元数据覆盖字段，避免二次覆盖或回调篡改
// 入参: options 待清理的编码选项指针
func clearJXRMergedMetadata(options *EncodeOptions) {
	options.Resolution = nil
	options.ICCProfile = nil
	options.ColorHint = nil
	options.ColorEncoding = nil
	options.EXIF = nil
	options.GPS = nil
	options.XMP = nil
	options.IPTC = nil
	options.Description = nil
}

// snapshotJXRTileOptions 复制完整量化配置，不让首图回调改变后图的集合、复用和索引
// 入参: ctx Context, info 已校验原生描述, options 已合并基本选项
// 返回: EncodeOptions 独占选项, error 平面、量化或取消错误
func snapshotJXRTileOptions(ctx context.Context, info Info, options EncodeOptions) (EncodeOptions, error) {
	options = jxrResolveEncodeOptions(options)
	if (options.Alpha != nil || options.SeparateAlpha) && !info.Alpha {
		return options, fmt.Errorf("%w: tiled image alpha options without alpha", ErrInvalid)
	}
	if err := checkJXRQuantizationGeometry(ctx, info, options); err != nil {
		return options, err
	}
	metadata := Raster{info: info}
	main := PlaneOptions{Band: options.Band, Scaled: options.Scaled, Shift: options.Shift, Float: options.Float, Quantization: options.Quantization}
	_, err := makeJXREncodePlane(ctx, &metadata, main, false, options.Alpha == nil, options.Lossy, options.Overlap)
	if err != nil {
		return options, err
	}
	if options.Float != nil {
		value := *options.Float
		options.Float = &value
	}
	clearJXRMergedMetadata(&options)
	if options.Window != nil {
		value := *options.Window
		options.Window = &value
	}
	if options.ChromaCenteringX != nil {
		value := *options.ChromaCenteringX
		options.ChromaCenteringX = &value
	}
	if options.ChromaCenteringY != nil {
		value := *options.ChromaCenteringY
		options.ChromaCenteringY = &value
	}
	if options.Quantization != nil {
		quantization, err := snapshotJXRQuantization(ctx, options.Quantization, false)
		if err != nil {
			return options, err
		}
		options.Quantization = quantization
	}
	if options.Alpha != nil {
		value := *options.Alpha
		_, err := makeJXREncodePlane(ctx, &metadata, value, true, false, options.Lossy, options.Overlap)
		if err != nil {
			return options, err
		}
		if value.Float != nil {
			floating := *value.Float
			value.Float = &floating
		}
		if value.Quantization != nil {
			quantization, err := snapshotJXRQuantization(ctx, value.Quantization, false)
			if err != nil {
				return options, err
			}
			value.Quantization = quantization
		}
		options.Alpha = &value
	}
	return options, ctx.Err()
}

// writeJXRTileFileImageTo 在全文件坐标中只构建当前源的计划，完整包及字段完成后才链接前图
// 入参: ctx Context, w 当前输出, plan 当前独占描述, options 编码选项, start 当前目录, previous 前链接, last 是否末图
// 返回: uint64 文件末尾, uint64 当前链接位置, error 布局、提供器、取消或I/O错误
func writeJXRTileFileImageTo(ctx context.Context, w io.WriteSeeker, plan *jxrTileImagePlan, options EncodeOptions, start, previous uint64, last bool) (uint64, uint64, error) {
	var end, link uint64
	var err error
	if options.SeparateAlpha {
		input, planErr := makeJXRSeparateTileInput(ctx, plan.info, options)
		if planErr != nil {
			return 0, 0, planErr
		}
		end, link, err = writeJXRSeparateTileAt(ctx, w, &input, start, plan.read)
	} else {
		metadata := Raster{info: plan.info}
		source, output, planErr := makeJXREncodingPlanChecked(ctx, &metadata, &options)
		if planErr != nil {
			return 0, 0, planErr
		}
		end, link, err = writeJXRFileAt(ctx, w, plan.info, &source, output.stream, start, func(selected jxrStreamOutput) error {
			return encodeJXRProvidedTilesTo(ctx, w, plan.info, &source, selected, plan.read)
		})
	}
	if err != nil {
		return 0, 0, err
	}
	return finishJXRImageOutput(ctx, w, start, end, previous, link, last, "tiled image file")
}

// writeJXRRowFileImageTo 在多图文件指定目录位置按单遍行流编码单幅图像并完成偶数对齐与目录链接
// 入参: ctx Context, w 当前输出, plan 当前独占计划, options 编码选项, start 当前目录起点, previous 前一链接位置, last 是否末图
// 返回: uint64 文件末尾位置, uint64 当前链接位置, error 布局、提供器、取消或I/O错误
func writeJXRRowFileImageTo(ctx context.Context, w io.WriteSeeker, plan *jxrTileImagePlan, options EncodeOptions, start, previous uint64, last bool) (uint64, uint64, error) {
	var end, link uint64
	var err error
	if options.Uncompressed {
		end, link, err = encodeJXRRowsUncompressedPreparedAt(ctx, w, plan.info, plan.rows, options, start)
	} else {
		input := jxrStripContainerMetadata(plan.info)
		formatInfo, fmtErr := rasterPixelFormat(input)
		if fmtErr != nil {
			return 0, 0, fmtErr
		}
		var alpha jxrAlphaRowStorage
		if options.SeparateAlpha {
			alpha, err = makeJXRAlphaRowStorage(input, options.Scratch)
			if err != nil {
				return 0, 0, err
			}
		}
		height, ringHeightErr := jxrRingHeight(input, formatInfo.color, options)
		if ringHeightErr != nil {
			return 0, 0, ringHeightErr
		}
		cacheInfo, ringErr := jxrRegionInfo(input, image.Rect(0, 0, input.Bounds.Dx(), height))
		if ringErr != nil {
			return 0, 0, ringErr
		}
		step := 1
		for _, component := range input.Components {
			step = max(step, int(component.YStep))
		}
		source := jxrRowInput{info: cacheInfo, read: plan.rows, height: input.Bounds.Dy(), step: step}
		if options.SeparateAlpha {
			end, link, err = encodeJXRSeparateRowsPreparedAt(ctx, w, plan.info, &source, &alpha, options, start)
		} else {
			metadata := Raster{info: plan.info}
			streamLayout, output, planErr := makeJXREncodingPlanChecked(ctx, &metadata, &options)
			if planErr != nil {
				return 0, 0, planErr
			}
			output.stream.rowOrder = true
			end, link, err = writeJXRFileAt(ctx, w, plan.info, &streamLayout, output.stream, start, func(selected jxrStreamOutput) error {
				return encodeJXRProvidedTilesTo(ctx, w, plan.info, &streamLayout, selected, source.load)
			})
		}
	}
	if err != nil {
		return 0, 0, err
	}
	return finishJXRImageOutput(ctx, w, start, end, previous, link, last, "row image file")
}

// ImageCount 计数JPEG XR容器目录链中的图像数量，独立码流固定返回一，不重建像素或校验各图像全部码流
// 顺序遍历并检测目录环路，确保目录链接完整有效
// 入参: ctx Context，nil采用Background
// 返回: int 图像数量, error 目录、取消或关闭错误
func (d *Decoder) ImageCount(ctx context.Context) (int, error) {
	if d == nil {
		return 0, ErrClosed
	}
	if ctx == nil {
		ctx = context.Background()
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	_, count, err := d.imageDirectory(ctx, -1)
	if err != nil {
		return 0, wrapJXRError("Decoder.ImageCount", err)
	}
	return count, nil
}

// ImageInfo 按ImageCount的索引顺序读取指定图像的独立信息，不改变默认首图及其缓存
// ImageType保留预览及页序列标志，预览图的对应关系按目录顺序解释
// 入参: ctx Context，nil采用Background, index 从零开始的目录序号
// 返回: Info 独立元数据副本, error 序号、数据、资源、取消或关闭错误
func (d *Decoder) ImageInfo(ctx context.Context, index int) (Info, error) {
	if d == nil {
		return Info{}, ErrClosed
	}
	if ctx == nil {
		ctx = context.Background()
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	selected, err := d.imageDecoder(ctx, index)
	if err != nil {
		return Info{}, wrapJXRError("Decoder.ImageInfo", err)
	}
	info := cloneInfo(selected.info)
	if err := ctx.Err(); err != nil {
		return Info{}, err
	}
	if selected != d {
		selected.emitWarnings()
	}
	return info, nil
}

// ImageDecoder 按ImageCount的索引顺序创建指定图像的独立子解码器，共享底层随机读取源与只读输入
// 子解码器继承KeepOrientation、Band、Workers、LegacyHighpassPrediction与Warning，支持Info、Decode、DecodeStrips、DecodeRegion、DecodeReduced与独立Close，与父解码器严格并发安全
// 入参: ctx Context，nil采用Background, index 从零开始的目录序号
// 返回: *Decoder 独立子图像解码器, error 序号、数据、取消或关闭错误
func (d *Decoder) ImageDecoder(ctx context.Context, index int) (*Decoder, error) {
	if d == nil {
		return nil, ErrClosed
	}
	if ctx == nil {
		ctx = context.Background()
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	selected, err := d.imageDecoderIndependent(ctx, index, nil)
	if err != nil {
		return nil, wrapJXRError("Decoder.ImageDecoder", err)
	}
	return selected, nil
}

// ImageDecoderWithOptions 按ImageCount的索引顺序创建指定图像的独立子解码器并允许显式覆写解码选项
// opts为nil时等价于ImageDecoder继承父解码器选项；opts非nil时为子解码器启用独立Workers、Band、KeepOrientation、LegacyHighpassPrediction与Warning
// 入参: ctx Context，nil采用Background, index 从零开始的目录序号, opts 可选独立解码选项
// 返回: *Decoder 独立子图像解码器, error 序号、选项、数据、取消或关闭错误
func (d *Decoder) ImageDecoderWithOptions(ctx context.Context, index int, opts *DecodeOptions) (*Decoder, error) {
	if d == nil {
		return nil, ErrClosed
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if _, _, err := parseJXRDecodeOptions(opts); err != nil {
		return nil, wrapJXRError("Decoder.ImageDecoderWithOptions", err)
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	selected, err := d.imageDecoderIndependent(ctx, index, opts)
	if err != nil {
		return nil, wrapJXRError("Decoder.ImageDecoderWithOptions", err)
	}
	return selected, nil
}

// DecodeImage 校验目录链接并重建指定图像，主图及独立透明度使用该目录自己的字段及码流
// 不把整幅输入复制为单图文件
// 入参: ctx Context，nil采用Background, index 从零开始的目录序号
// 返回: *Raster 独立原生图像, error 序号、数据、能力、取消或关闭错误
func (d *Decoder) DecodeImage(ctx context.Context, index int) (*Raster, error) {
	if d == nil {
		return nil, ErrClosed
	}
	if ctx == nil {
		ctx = context.Background()
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	raster, err := d.decodeImageLocked(ctx, index)
	if err != nil {
		return nil, wrapJXRError("Decoder.DecodeImage", err)
	}
	return raster, nil
}

// decodeImageLocked 在持有父解码器锁时解码明确图像
// 入参: ctx Context, index 图像序号
// 返回: *Raster 独占图像, error 解码错误
func (d *Decoder) decodeImageLocked(ctx context.Context, index int) (*Raster, error) {
	selected, err := d.imageDecoder(ctx, index)
	if err != nil {
		return nil, err
	}
	if selected == d {
		return d.decodeLocked(ctx)
	}
	selected.emitWarnings()
	return selected.decodeLocked(ctx)
}

// imageDirectory 首次顺序检查整条目录链并惰性缓存偏移表，后续多页随机查询降至O(1)定位
// 入参: ctx 已规范化Context, index 目标序号，负一表示只计数
// 返回: jxrDirectory 目标目录视图, int 总数, error 目录、序号、取消或关闭错误
func (d *Decoder) imageDirectory(ctx context.Context, index int) (jxrDirectory, int, error) {
	if d.closed {
		return jxrDirectory{}, 0, ErrClosed
	}
	if err := ctx.Err(); err != nil {
		return jxrDirectory{}, 0, err
	}
	if len(d.data) < 8 || index < -1 {
		return jxrDirectory{}, 0, fmt.Errorf("%w: JPEG XR image directory request", ErrInvalid)
	}
	if d.source.format == FormatCodestream || d.singleImage {
		if index > 0 {
			return jxrDirectory{}, 0, fmt.Errorf("%w: JPEG XR image index", ErrInvalid)
		}
		return jxrDirectory{}, 1, nil
	}
	if d.dirScanned {
		count := len(d.dirOffsets)
		if index == -1 {
			return jxrDirectory{}, count, nil
		}
		if index >= count {
			return jxrDirectory{}, 0, fmt.Errorf("%w: JPEG XR image index", ErrInvalid)
		}
		if d.fileInput != nil {
			defer func() { d.fileInput.ctx = nil }()
		}
		dir, err := d.imageDirectoryAt(ctx, d.dirOffsets[index])
		if err != nil {
			return jxrDirectory{}, 0, err
		}
		return dir, count, nil
	}
	if d.fileInput != nil {
		defer func() { d.fileInput.ctx = nil }()
	}
	anchor := uint64(binary.LittleEndian.Uint32(d.data[4:]))
	current, err := d.imageDirectoryAt(ctx, anchor)
	if err != nil {
		return jxrDirectory{}, 0, err
	}
	selected, count, offsets, err := jxrScanImageDirectories(ctx, current, anchor, index, func(offset uint64) (jxrDirectory, error) {
		return d.imageDirectoryAt(ctx, offset)
	})
	if err != nil {
		return jxrDirectory{}, 0, err
	}
	if offsets != nil && len(offsets) == count {
		d.dirOffsets = slices.Clip(offsets)
		d.dirScanned = true
	}
	return selected, count, nil
}

// imageDecoder 在首图锁保护下建立临时独占目标视图，共享输入但不缓存其他图像
// 入参: ctx 已规范化Context, index 从零开始的目录序号
// 返回: *Decoder 首图自身或独占临时解码器, error 目录、数据、取消或关闭错误
func (d *Decoder) imageDecoder(ctx context.Context, index int) (*Decoder, error) {
	if d.closed {
		return nil, ErrClosed
	}
	if index < 0 {
		return nil, fmt.Errorf("%w: JPEG XR image index", ErrInvalid)
	}
	if index == 0 && d.dirScanned {
		return d, ctx.Err()
	}
	directory, _, err := d.imageDirectory(ctx, index)
	if err != nil {
		return nil, err
	}
	if index == 0 {
		return d, nil
	}
	return d.parseDirectoryDecoderWithOptions(ctx, &directory, false, nil)
}

// imageDecoderIndependent 在持有父解码器锁时建立与父解码器完全无可变状态共享的独立单图子解码器
// 入参: ctx 已规范化Context, index 从零开始的目录序号, opts 可选独立解码选项覆写
// 返回: *Decoder 独立子图像解码器, error 目录、数据、取消或关闭错误
func (d *Decoder) imageDecoderIndependent(ctx context.Context, index int, opts *DecodeOptions) (*Decoder, error) {
	if d.closed {
		return nil, ErrClosed
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if index < 0 {
		return nil, fmt.Errorf("%w: JPEG XR image index", ErrInvalid)
	}
	directory, _, err := d.imageDirectory(ctx, index)
	if err != nil {
		return nil, err
	}
	if d.source.format == FormatCodestream || d.singleImage {
		source := d.source
		primaryInput := source.primary.input
		if primaryInput == nil {
			primaryInput = source.container.imageInput
		}
		var clonedPrimary *jxrReaderAt
		if primaryInput != nil {
			clonedPrimary = cloneJXRReaderAt(primaryInput)
			if source.primary.input != nil {
				source.primary.input = clonedPrimary
			}
			if source.container.imageInput != nil {
				source.container.imageInput = clonedPrimary
			}
		}
		if source.primary.alpha != nil {
			primaryAlpha := *source.primary.alpha
			source.primary.alpha = &primaryAlpha
		}
		if source.alpha != nil {
			alphaCopy := *source.alpha
			if alphaCopy.alpha != nil {
				alphaPlane := *alphaCopy.alpha
				alphaCopy.alpha = &alphaPlane
			}
			source.alpha = &alphaCopy
		}
		var alphaInput *jxrReaderAt
		if source.alpha != nil {
			alphaInput = source.alpha.input
		}
		if alphaInput == nil {
			alphaInput = source.container.alphaInput
		}
		if alphaInput != nil {
			clonedAlpha := clonedPrimary
			if alphaInput != primaryInput {
				clonedAlpha = cloneJXRReaderAt(alphaInput)
			}
			if source.alpha != nil && source.alpha.input != nil {
				source.alpha.input = clonedAlpha
			}
			if source.container.alphaInput != nil {
				source.container.alphaInput = clonedAlpha
			}
		}
		workers := d.workers
		band := d.decodeBand
		legacyHighpass := d.legacyHighpassPrediction
		keepOrientation := d.keepOrientation
		warning := d.warning
		diagnostics := d.diagnostics
		info := cloneInfo(d.info)
		if opts != nil {
			resolved, optWarning, err := parseJXRDecodeOptions(opts)
			if err != nil {
				return nil, err
			}
			workers = resolved.Workers
			band = resolved.Band
			legacyHighpass = resolved.LegacyHighpassPrediction
			keepOrientation = resolved.KeepOrientation
			warning = optWarning
			if len(diagnostics) != 0 && warning == nil {
				return nil, fmt.Errorf("%w: non-standard JPEG XR input", ErrInvalid)
			}
			if keepOrientation {
				source.container.transform = 0
			} else {
				source.container.transform = uint32(source.container.orientation)
			}
			source.primary.primary.legacyHighpassPrediction = legacyHighpass
			if source.primary.alpha != nil {
				source.primary.alpha.legacyHighpassPrediction = legacyHighpass
			}
			if source.alpha != nil {
				source.alpha.primary.legacyHighpassPrediction = legacyHighpass
				if source.alpha.alpha != nil {
					source.alpha.alpha.legacyHighpassPrediction = legacyHighpass
				}
			}
			if source.container.transform != d.source.container.transform {
				info = cloneInfo(source.info())
			}
			if err := checkJXRDimensions(uint64(info.Bounds.Dx()), uint64(info.Bounds.Dy())); err != nil {
				return nil, err
			}
		}
		selected := &Decoder{data: d.data, borrowed: d.borrowed, source: source, info: info, singleImage: true, legacyHighpassPrediction: legacyHighpass, keepOrientation: keepOrientation, warning: warning, diagnostics: diagnostics}
		selected.setWorkers(workers)
		selected.setDecodeBand(band)
		selected.bindInputContext(nil)
		if opts != nil {
			selected.emitWarnings()
		}
		return selected, nil
	}
	return d.parseDirectoryDecoderWithOptions(ctx, &directory, true, opts)
}

// parseDirectoryDecoderWithOptions 解析指定容器目录并按继承或显式独立选项装配子图像解码器
// 入参: ctx 已规范化Context, directory 目标容器目录, independent 是否构建独立单图子解码器, opts 可选独立解码选项
// 返回: *Decoder 目标图像解码器, error 数据、能力或取消错误
func (d *Decoder) parseDirectoryDecoderWithOptions(ctx context.Context, directory *jxrDirectory, independent bool, opts *DecodeOptions) (*Decoder, error) {
	workers := d.workers
	band := d.decodeBand
	legacyHighpass := d.legacyHighpassPrediction
	keepOrientation := d.keepOrientation
	warning := d.warning
	if opts != nil {
		resolved, optWarning, err := parseJXRDecodeOptions(opts)
		if err != nil {
			return nil, err
		}
		workers = resolved.Workers
		band = resolved.Band
		legacyHighpass = resolved.LegacyHighpassPrediction
		keepOrientation = resolved.KeepOrientation
		warning = optWarning
	}
	parser := jxrParser{ctx: ctx, legacyHighpassPrediction: legacyHighpass, warning: warning}
	if d.fileInput != nil {
		d.fileInput.ctx = ctx
		defer func() { d.fileInput.ctx = nil }()
	}
	container, err := parser.directoryContainer(directory)
	if err != nil {
		return nil, err
	}
	source, err := parser.containerSource(&container)
	if err != nil {
		return nil, err
	}
	if keepOrientation {
		source.container.transform = 0
	}
	info, err := parser.info(&source)
	if err != nil {
		return nil, err
	}
	var fileInput *jxrReaderAt
	if !independent && d.fileInput != nil {
		fileInput = d.fileInput
	}
	selected := &Decoder{data: d.data, borrowed: d.borrowed, source: source, info: info, singleImage: independent, fileInput: fileInput, legacyHighpassPrediction: legacyHighpass, keepOrientation: keepOrientation, warning: warning, diagnostics: parser.diagnostics}
	selected.setWorkers(workers)
	selected.setDecodeBand(band)
	selected.bindInputContext(nil)
	if independent {
		selected.emitWarnings()
	}
	return selected, nil
}
