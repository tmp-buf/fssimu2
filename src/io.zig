const std = @import("std");
const c = @import("c");
const imgio = @import("simpleimgio");
const print = std.debug.print;

pub const Image = struct {
    width: usize,
    height: usize,
    channels: u8, // 1=Gray,2=GrayA,3=RGB,4=RGBA
    data: []u8, // interleaved, row-major

    pub fn deinit(self: *Image, allocator: std.mem.Allocator) void {
        allocator.free(self.data);
        self.* = undefined;
    }
};

pub fn loadJPEG(allocator: std.mem.Allocator, sys_io: std.Io, path: []const u8) !Image {
    const file = try std.Io.Dir.cwd().openFile(sys_io, path, .{});

    const file_ptr = c.fdopen(file.handle, "rb");
    if (file_ptr == null) {
        file.close(sys_io);
        return error.FailedToOpenFile;
    }
    defer _ = c.fclose(file_ptr);

    var cinfo: c.jpeg_decompress_struct = undefined;
    var jerr: c.jpeg_error_mgr = undefined;

    cinfo.err = c.jpeg_std_error(&jerr);
    c.jpeg_create_decompress(&cinfo);
    defer c.jpeg_destroy_decompress(&cinfo);

    c.jpeg_stdio_src(&cinfo, file_ptr);

    if (c.jpeg_read_header(&cinfo, c.TRUE) != c.JPEG_HEADER_OK)
        return error.InvalidJPEGHeader;

    // libjpeg cannot convert CMYK/YCCK to RGB, so decode CMYK and convert per row below
    const is_cmyk = cinfo.jpeg_color_space == c.JCS_CMYK or cinfo.jpeg_color_space == c.JCS_YCCK;
    if (cinfo.num_components == 1)
        cinfo.out_color_space = c.JCS_GRAYSCALE
    else if (is_cmyk)
        cinfo.out_color_space = c.JCS_CMYK
    else
        cinfo.out_color_space = c.JCS_RGB;

    if (c.jpeg_start_decompress(&cinfo) != c.TRUE) {
        return error.JPEGDecompressFailed;
    }

    const width: usize = @intCast(cinfo.output_width);
    const height: usize = @intCast(cinfo.output_height);
    const in_channels: usize = @intCast(cinfo.output_components);
    const channels: usize = if (is_cmyk) 3 else in_channels;

    const row_stride: usize = width * channels;
    const out_buf: []u8 = try allocator.alloc(u8, height * row_stride);
    errdefer allocator.free(out_buf);

    const row_buf = try allocator.alloc(u8, width * in_channels);
    defer allocator.free(row_buf);

    // Adobe CMYK JPEGs store inverted values
    const inverted = cinfo.saw_Adobe_marker != 0;

    for (0..height) |y| {
        var row_pointers: [1][*c]u8 = .{row_buf.ptr};
        if (c.jpeg_read_scanlines(&cinfo, &row_pointers, 1) != 1)
            return error.JPEGReadScanlinesFailed;
        const dst = out_buf[y * row_stride .. (y + 1) * row_stride];
        if (!is_cmyk) {
            @memcpy(dst, row_buf);
            continue;
        }
        for (0..width) |x| {
            const px = row_buf[x * 4 ..][0..4];
            const k: u32 = if (inverted) px[3] else 255 - @as(u32, px[3]);
            for (0..3) |i| {
                const ink: u32 = if (inverted) px[i] else 255 - @as(u32, px[i]);
                dst[x * 3 + i] = @intCast((ink * k + 127) / 255);
            }
        }
    }

    if (c.jpeg_finish_decompress(&cinfo) != c.TRUE)
        return error.JPEGFinishDecompressFailed;

    return .{
        .width = @intCast(width),
        .height = @intCast(height),
        .channels = @intCast(channels),
        .data = out_buf,
    };
}

fn round16To8(allocator: std.mem.Allocator, src: []const u16) ![]u8 {
    const out = try allocator.alloc(u8, src.len);
    for (src, out) |v, *o| o.* = @intCast((@as(u32, v) * 255 + 32767) / 65535);
    return out;
}

test round16To8 {
    const out = try round16To8(std.testing.allocator, &.{ 0, 128, 129, 56438, 65535 });
    defer std.testing.allocator.free(out);
    try std.testing.expectEqualSlices(u8, &.{ 0, 0, 1, 220, 255 }, out);
}

pub fn loadPNG(allocator: std.mem.Allocator, sys_io: std.Io, path: []const u8) !Image {
    const file = try std.Io.Dir.cwd().openFile(sys_io, path, .{});
    defer file.close(sys_io);
    const size = try file.length(sys_io);
    const buf = try allocator.alloc(u8, size);
    defer allocator.free(buf);
    if (try file.readPositionalAll(sys_io, buf, 0) != buf.len) return error.UnexpectedEof;

    const ctx = c.spng_ctx_new(0);
    if (ctx == null) return error.FailedCreateContext;
    defer c.spng_ctx_free(ctx);

    if (c.spng_set_png_buffer(ctx, buf.ptr, buf.len) != 0)
        return error.SetBufferFailed;

    var ihdr: c.struct_spng_ihdr = undefined;
    if (c.spng_get_ihdr(ctx, &ihdr) != 0)
        return error.GetHeaderFailed;

    // libspng reduces 16-bit to 8-bit by truncation; decode at 16 bits and round instead.
    if (ihdr.bit_depth == 16) {
        var size16: usize = 0;
        if (c.spng_decoded_image_size(ctx, c.SPNG_FMT_RGBA16, &size16) != 0) return error.ImageSizeFailed;
        const buf16 = try allocator.alloc(u16, size16 / 2);
        defer allocator.free(buf16);
        if (c.spng_decode_image(ctx, buf16.ptr, size16, c.SPNG_FMT_RGBA16, 0) != 0) return error.DecodeFailed;

        return .{
            .width = ihdr.width,
            .height = ihdr.height,
            .channels = 4,
            .data = try round16To8(allocator, buf16),
        };
    }

    // prefer RGB8 (ignore alpha), but if alpha, decode RGBA8 & strip later.
    const fmt: c_int = switch (ihdr.color_type) {
        c.SPNG_COLOR_TYPE_TRUECOLOR => c.SPNG_FMT_RGB8,
        c.SPNG_COLOR_TYPE_TRUECOLOR_ALPHA => c.SPNG_FMT_RGBA8,
        c.SPNG_COLOR_TYPE_GRAYSCALE => c.SPNG_FMT_RGBA8, // libspng expands to RGBA; we'll drop A later
        c.SPNG_COLOR_TYPE_GRAYSCALE_ALPHA => c.SPNG_FMT_RGBA8,
        c.SPNG_COLOR_TYPE_INDEXED => c.SPNG_FMT_RGBA8,
        else => c.SPNG_FMT_RGBA8,
    };

    var out_size: usize = 0;
    if (c.spng_decoded_image_size(ctx, fmt, &out_size) != 0) return error.ImageSizeFailed;

    const out_buf = try allocator.alloc(u8, out_size);
    errdefer allocator.free(out_buf);

    if (c.spng_decode_image(ctx, out_buf.ptr, out_size, fmt, 0) != 0) return error.DecodeFailed;

    const channels: u8 = switch (fmt) {
        c.SPNG_FMT_RGB8 => 3,
        else => 4,
    };

    return .{
        .width = ihdr.width,
        .height = ihdr.height,
        .channels = channels,
        .data = out_buf,
    };
}

pub fn loadWebP(allocator: std.mem.Allocator, sys_io: std.Io, path: []const u8) !Image {
    const file = try std.Io.Dir.cwd().openFile(sys_io, path, .{});
    defer file.close(sys_io);
    const size = try file.length(sys_io);
    const buf = try allocator.alloc(u8, size);
    defer allocator.free(buf);
    if (try file.readPositionalAll(sys_io, buf, 0) != buf.len) return error.UnexpectedEof;

    var width: c_int = 0;
    var height: c_int = 0;
    const data = c.WebPDecodeRGBA(buf.ptr, buf.len, &width, &height);
    if (data == null) return error.WebPDecodeFailed;
    defer c.WebPFree(data);

    const out_size = @as(usize, @intCast(width)) * @as(usize, @intCast(height)) * 4;
    const out_buf = try allocator.alloc(u8, out_size);
    errdefer allocator.free(out_buf);
    @memcpy(out_buf, @as([*]const u8, @ptrCast(data))[0..out_size]);

    return .{
        .width = @intCast(width),
        .height = @intCast(height),
        .channels = 4,
        .data = out_buf,
    };
}

pub fn loadAVIF(allocator: std.mem.Allocator, sys_io: std.Io, path: []const u8) !Image {
    const file = try std.Io.Dir.cwd().openFile(sys_io, path, .{});
    defer file.close(sys_io);
    const size = try file.length(sys_io);
    const buf = try allocator.alloc(u8, size);
    defer allocator.free(buf);
    if (try file.readPositionalAll(sys_io, buf, 0) != buf.len) return error.UnexpectedEof;

    const decoder = c.avifDecoderCreate();
    if (decoder == null) return error.AvifCreateDecoderFailed;
    defer c.avifDecoderDestroy(decoder);

    // decode the first frame
    var r = c.avifDecoderSetIOMemory(decoder, buf.ptr, buf.len);
    if (r != c.AVIF_RESULT_OK) return error.AvifSetIOMemoryFailed;
    r = c.avifDecoderParse(decoder);
    if (r != c.AVIF_RESULT_OK) return error.AvifParseFailed;
    r = c.avifDecoderNextImage(decoder);
    if (r != c.AVIF_RESULT_OK) return error.AvifNoImageDecoded;

    // request 8-bit RGB out
    var rgb = c.avifRGBImage{};
    c.avifRGBImageSetDefaults(&rgb, decoder[0].image);
    rgb.format = c.AVIF_RGB_FORMAT_RGB;
    rgb.depth = 8;

    r = c.avifRGBImageAllocatePixels(&rgb);
    if (r != c.AVIF_RESULT_OK) return error.AvifAllocatePixelsFailed;
    defer c.avifRGBImageFreePixels(&rgb);

    r = c.avifImageYUVToRGB(decoder[0].image, &rgb);
    if (r != c.AVIF_RESULT_OK) return error.AvifYUVToRGBFailed;

    const img_ptr = decoder[0].image;
    const width: usize = @intCast(img_ptr.*.width);
    const height: usize = @intCast(img_ptr.*.height);
    const rowBytes: usize = @intCast(rgb.rowBytes);
    const channels: usize = 3;

    const out_size = width * height * channels;
    const out_buf = try allocator.alloc(u8, out_size);
    errdefer allocator.free(out_buf);

    const src_pixels: [*]const u8 = @ptrCast(rgb.pixels);
    const src_all: []const u8 = src_pixels[0..(rowBytes * height)];
    for (0..height) |y| {
        const src_off = y * rowBytes;
        const dst_off = y * width * channels;
        @memcpy(out_buf[dst_off .. dst_off + width * channels], src_all[src_off .. src_off + width * channels]);
    }

    return .{
        .width = width,
        .height = height,
        .channels = @intCast(channels),
        .data = out_buf,
    };
}

pub fn loadJXL(allocator: std.mem.Allocator, sys_io: std.Io, path: []const u8) !Image {
    const file = try std.Io.Dir.cwd().openFile(sys_io, path, .{});
    defer file.close(sys_io);
    const size = try file.length(sys_io);
    const buf = try allocator.alloc(u8, size);
    defer allocator.free(buf);
    if (try file.readPositionalAll(sys_io, buf, 0) != buf.len) return error.UnexpectedEof;

    const dec = c.JxlDecoderCreate(null) orelse return error.JxlCreateDecoderFailed;
    defer c.JxlDecoderDestroy(dec);

    if (c.JxlDecoderSubscribeEvents(dec, c.JXL_DEC_BASIC_INFO | c.JXL_DEC_COLOR_ENCODING | c.JXL_DEC_FULL_IMAGE) != c.JXL_DEC_SUCCESS)
        return error.JxlSubscribeEventsFailed;
    if (c.JxlDecoderSetInput(dec, buf.ptr, buf.len) != c.JXL_DEC_SUCCESS) return error.JxlSetInputFailed;
    c.JxlDecoderCloseInput(dec);

    var info: c.JxlBasicInfo = undefined;
    var format: c.JxlPixelFormat = undefined;
    // decode at 16 bits and round to 8 ourselves; libjxl's own 8-bit output differs from plain rounding
    var buf16: ?[]u16 = null;
    defer if (buf16) |b| allocator.free(b);

    // decode the first frame
    while (true) {
        switch (c.JxlDecoderProcessInput(dec)) {
            c.JXL_DEC_BASIC_INFO => {
                if (c.JxlDecoderGetBasicInfo(dec, &info) != c.JXL_DEC_SUCCESS) return error.JxlBasicInfoFailed;
                format = .{
                    .num_channels = info.num_color_channels + @as(u32, if (info.alpha_bits > 0) 1 else 0),
                    .data_type = c.JXL_TYPE_UINT16,
                    .endianness = c.JXL_NATIVE_ENDIAN,
                    .@"align" = 0,
                };
            },
            c.JXL_DEC_COLOR_ENCODING => {
                // only converts XYB (lossy) images; others stay in their coded space like the other loaders
                var srgb: c.JxlColorEncoding = undefined;
                c.JxlColorEncodingSetToSRGB(&srgb, @intFromBool(info.num_color_channels == 1));
                if (c.JxlDecoderSetPreferredColorProfile(dec, &srgb) != c.JXL_DEC_SUCCESS) return error.JxlSetColorProfileFailed;
            },
            c.JXL_DEC_NEED_IMAGE_OUT_BUFFER => {
                var out_size: usize = 0;
                if (c.JxlDecoderImageOutBufferSize(dec, &format, &out_size) != c.JXL_DEC_SUCCESS) return error.JxlOutBufferSizeFailed;
                const b = try allocator.alloc(u16, out_size / 2);
                buf16 = b;
                if (c.JxlDecoderSetImageOutBuffer(dec, &format, b.ptr, out_size) != c.JXL_DEC_SUCCESS) return error.JxlSetOutBufferFailed;
            },
            c.JXL_DEC_FULL_IMAGE, c.JXL_DEC_SUCCESS => break,
            c.JXL_DEC_NEED_MORE_INPUT => return error.UnexpectedEof,
            else => return error.JxlDecodeFailed,
        }
    }

    return .{
        .width = info.xsize,
        .height = info.ysize,
        .channels = @intCast(format.num_channels),
        .data = try round16To8(allocator, buf16 orelse return error.JxlNoImageDecoded),
    };
}

fn simpleImageToRaster(allocator: std.mem.Allocator, simple_in: imgio.Image) !Image {
    var simple = simple_in;

    if (simple.depth < 1 or simple.depth > 4) {
        simple.deinit(allocator);
        return error.UnsupportedChannelCount;
    }

    if (simple.maxval == 255 and simple.kind != .bitmap) {
        return .{
            .width = simple.width,
            .height = simple.height,
            .channels = simple.depth,
            .data = simple.data,
        };
    }

    var eight = simple.to8Bit(allocator) catch |err| {
        simple.deinit(allocator);
        return err;
    };
    simple.deinit(allocator);

    if (eight.depth < 1 or eight.depth > 4) {
        eight.deinit(allocator);
        return error.UnsupportedChannelCount;
    }
    return .{
        .width = eight.width,
        .height = eight.height,
        .channels = eight.depth,
        .data = eight.data,
    };
}

pub fn loadSimpleImage(allocator: std.mem.Allocator, sys_io: std.Io, path: []const u8) !Image {
    const simple = if (hasExtension(path, ".qoi"))
        try imgio.decodeQoiFile(sys_io, allocator, path)
    else if (hasExtension(path, ".pam"))
        try imgio.decodePamFile(sys_io, allocator, path)
    else
        try imgio.decodePnmFile(sys_io, allocator, path);

    return simpleImageToRaster(allocator, simple);
}

pub fn loadImage(allocator: std.mem.Allocator, sys_io: std.Io, path: []const u8) !Image {
    if (hasExtension(path, ".png"))
        return loadPNG(allocator, sys_io, path)
    else if (hasExtension(path, ".pam") or hasExtension(path, ".pnm") or hasExtension(path, ".pbm") or hasExtension(path, ".pgm") or hasExtension(path, ".ppm") or hasExtension(path, ".qoi"))
        return loadSimpleImage(allocator, sys_io, path)
    else if (hasExtension(path, ".jpg") or hasExtension(path, ".jpeg"))
        return loadJPEG(allocator, sys_io, path)
    else if (hasExtension(path, ".webp"))
        return loadWebP(allocator, sys_io, path)
    else if (hasExtension(path, ".avif"))
        return loadAVIF(allocator, sys_io, path)
    else if (hasExtension(path, ".jxl"))
        return loadJXL(allocator, sys_io, path)
    else {
        print("Error: Unrecognized image format; fssimu2 supports PNG, PNM/PAM, QOI, JPG, WEBP, AVIF, JXL, or Y4M\n", .{});
        return error.UnrecognizedImageFormat;
    }
}

/// Y4M has no standard range field; ffmpeg writes XCOLORRANGE=FULL for full-range video.
pub fn y4mIsFullRange(sys_io: std.Io, file: std.Io.File) !bool {
    var buf: [4096]u8 = undefined;
    const n = try file.readPositionalAll(sys_io, &buf, 0);
    const line = buf[0 .. std.mem.indexOfScalar(u8, buf[0..n], '\n') orelse n];
    var it = std.mem.tokenizeScalar(u8, line, ' ');
    while (it.next()) |tok| {
        if (std.ascii.eqlIgnoreCase(tok, "XCOLORRANGE=FULL")) return true;
    }
    return false;
}

pub fn hasExtension(path: []const u8, ext: []const u8) bool {
    if (path.len < ext.len) return false;
    const tail = path[path.len - ext.len ..];
    return std.ascii.eqlIgnoreCase(tail, ext);
}

pub fn toRGB8(allocator: std.mem.Allocator, img: Image) ![]u8 {
    const pixels = img.width * img.height;
    const rgb = try allocator.alloc(u8, pixels * 3);
    switch (img.channels) {
        3 => {
            // direct copy
            for (0..pixels) |i| {
                rgb[i * 3 + 0] = img.data[i * 3 + 0];
                rgb[i * 3 + 1] = img.data[i * 3 + 1];
                rgb[i * 3 + 2] = img.data[i * 3 + 2];
            }
        },
        4 => {
            for (0..pixels) |i| {
                rgb[i * 3 + 0] = img.data[i * 4 + 0];
                rgb[i * 3 + 1] = img.data[i * 4 + 1];
                rgb[i * 3 + 2] = img.data[i * 4 + 2];
            }
        },
        1 => {
            // replicate grayscale channel
            for (0..pixels) |i| {
                const g = img.data[i];
                rgb[i * 3 + 0] = g;
                rgb[i * 3 + 1] = g;
                rgb[i * 3 + 2] = g;
            }
        },
        2 => {
            // grayscale + alpha -> ignore alpha
            for (0..pixels) |i| {
                const g = img.data[i * 2 + 0];
                rgb[i * 3 + 0] = g;
                rgb[i * 3 + 1] = g;
                rgb[i * 3 + 2] = g;
            }
        },
        else => return error.UnsupportedChannelCount,
    }
    return rgb;
}

pub fn yuv420FrameToRGB8Into(allocator: std.mem.Allocator, dst: []u8, frame: imgio.YuvFrame, full_range: bool) !void {
    var eight_storage: ?imgio.YuvFrame = null;
    defer if (eight_storage) |*eight| eight.deinit(allocator);

    const frame8 = if (frame.bit_depth == .b8) frame else blk: {
        eight_storage = try frame.to8Bit(allocator);
        break :blk eight_storage.?;
    };

    try yuv420ToRGB8Into(dst, frame8.width, frame8.height, frame8.y, frame8.u, frame8.v, full_range);
}

fn yuv420ToRGB8Into(dst: []u8, width: usize, height: usize, y: []const u8, u: []const u8, v: []const u8, full_range: bool) !void {
    const pixels = width * height;
    if (dst.len < pixels * 3) return error.BufferTooSmall;
    if (y.len < pixels) return error.BadPlaneSize;
    const chroma_width = (width + 1) / 2;
    const chroma_height = (height + 1) / 2;
    if (u.len < chroma_width * chroma_height or v.len < chroma_width * chroma_height) return error.BadPlaneSize;

    const y_off: f32 = if (full_range) 0.0 else 16.0;
    const y_range: f32 = if (full_range) 255.0 else 219.0;
    const c_range: f32 = if (full_range) 255.0 else 224.0;

    // BT.709 YUV to RGB conversion. Every per-sample term depends on one byte,
    // so the divisions are done once per byte value instead of once per pixel.
    var y_lut: [256]f32 = undefined;
    var r_v: [256]f32 = undefined;
    var g_u: [256]f32 = undefined;
    var g_v: [256]f32 = undefined;
    var b_u: [256]f32 = undefined;
    for (0..256) |n| {
        const p: f32 = @floatFromInt(n);
        const c_f = (p - 128.0) / c_range;
        y_lut[n] = (p - y_off) / y_range;
        r_v[n] = 1.5748 * c_f;
        g_u[n] = 0.1873 * c_f;
        g_v[n] = 0.4681 * c_f;
        b_u[n] = 1.8556 * c_f;
    }

    const N = 8;
    const V = @Vector(N, f32);

    for (0..height) |j| {
        const y_row = y[j * width ..][0..width];
        const u_row = u[(j / 2) * chroma_width ..][0..chroma_width];
        const v_row = v[(j / 2) * chroma_width ..][0..chroma_width];
        const dst_row = dst[j * width * 3 ..][0 .. width * 3];

        var i: usize = 0;
        while (i + N <= width) : (i += N) {
            var yf: [N]f32 = undefined;
            var rv: [N]f32 = undefined;
            var gu: [N]f32 = undefined;
            var gv: [N]f32 = undefined;
            var bu: [N]f32 = undefined;
            inline for (0..N) |k| {
                const pu = u_row[(i + k) / 2];
                const pv = v_row[(i + k) / 2];
                yf[k] = y_lut[y_row[i + k]];
                rv[k] = r_v[pv];
                gu[k] = g_u[pu];
                gv[k] = g_v[pv];
                bu[k] = b_u[pu];
            }
            const y_f: V = yf;
            const r: [N]u8 = unitToByte(N, y_f + @as(V, rv));
            const g: [N]u8 = unitToByte(N, y_f - @as(V, gu) - @as(V, gv));
            const b: [N]u8 = unitToByte(N, y_f + @as(V, bu));
            inline for (0..N) |k| {
                dst_row[(i + k) * 3 + 0] = r[k];
                dst_row[(i + k) * 3 + 1] = g[k];
                dst_row[(i + k) * 3 + 2] = b[k];
            }
        }
        while (i < width) : (i += 1) {
            const y_f = y_lut[y_row[i]];
            const pu = u_row[i / 2];
            const pv = v_row[i / 2];
            dst_row[i * 3 + 0] = unitToByte(1, @splat(y_f + r_v[pv]))[0];
            dst_row[i * 3 + 1] = unitToByte(1, @splat(y_f - g_u[pu] - g_v[pv]))[0];
            dst_row[i * 3 + 2] = unitToByte(1, @splat(y_f + b_u[pu]))[0];
        }
    }
}

inline fn unitToByte(comptime n: comptime_int, v: @Vector(n, f32)) @Vector(n, u8) {
    const F = @Vector(n, f32);
    const scaled = v * @as(F, @splat(255.0));
    return @intFromFloat(@round(@min(@max(scaled, @as(F, @splat(0.0))), @as(F, @splat(255.0)))));
}

fn savePNG(sys_io: std.Io, path: []const u8, rgba_data: []const u8, width: u32, height: u32) !void {
    const ctx = c.spng_ctx_new(c.SPNG_CTX_ENCODER);
    if (ctx == null) return error.FailedCreateContext;
    defer c.spng_ctx_free(ctx);

    if (c.spng_set_option(ctx, c.SPNG_ENCODE_TO_BUFFER, 1) != 0)
        return error.FailedSetOption;

    var ihdr: c.spng_ihdr = undefined;
    ihdr.width = width;
    ihdr.height = height;
    ihdr.bit_depth = 8;
    ihdr.color_type = c.SPNG_COLOR_TYPE_TRUECOLOR_ALPHA;
    ihdr.compression_method = 0;
    ihdr.filter_method = 0;
    ihdr.interlace_method = 0;

    if (c.spng_set_ihdr(ctx, &ihdr) != 0)
        return error.FailedSetIhdr;
    if (c.spng_encode_image(ctx, rgba_data.ptr, rgba_data.len, c.SPNG_FMT_PNG, c.SPNG_ENCODE_FINALIZE) != 0)
        return error.FailedEncode;

    var png_size: usize = 0;
    const png_buf = c.spng_get_png_buffer(ctx, &png_size, null);
    if (png_buf == null) return error.FailedGetBuffer;
    defer c.free(png_buf);

    const file = try std.Io.Dir.cwd().createFile(sys_io, path, .{});
    defer file.close(sys_io);
    const png_slice = @as([*]const u8, @ptrCast(png_buf))[0..png_size];
    try file.writeStreamingAll(sys_io, png_slice);
}

fn saveTarga(allocator: std.mem.Allocator, sys_io: std.Io, path: []const u8, bgra_data: []const u8, width: u16, height: u16) !void {
    const pixels = @as(usize, width) * @as(usize, height);
    const tga_data = try allocator.alloc(u8, 18 + pixels * 4);
    defer allocator.free(tga_data);

    tga_data[0] = 0; // ID length
    tga_data[1] = 0; // Color map type
    tga_data[2] = 2; // Image type (uncompressed true-color)
    @memset(tga_data[3..8], 0); // Color map spec (5 bytes, all 0)

    std.mem.writeInt(u16, tga_data[8..10], 0, .little); // X-origin
    std.mem.writeInt(u16, tga_data[10..12], 0, .little); // Y-origin
    std.mem.writeInt(u16, tga_data[12..14], width, .little); // Width
    std.mem.writeInt(u16, tga_data[14..16], height, .little); // Height

    tga_data[16] = 32; // Pixel depth
    tga_data[17] = 8; // Image descriptor (alpha depth 8)

    var offset: usize = 18;
    for (0..height) |i| {
        const row_start = (height - 1 - i) * width * 4;
        @memcpy(tga_data[offset .. offset + width * 4], bgra_data[row_start .. row_start + width * 4]);
        offset += width * 4;
    }

    const file = try std.Io.Dir.cwd().createFile(sys_io, path, .{});
    defer file.close(sys_io);
    try file.writeStreamingAll(sys_io, tga_data);
}

pub fn saveErrorMap(allocator: std.mem.Allocator, sys_io: std.Io, path: []const u8, error_map: []const u32, width: u32, height: u32) !void {
    const pixels = @as(usize, width) * @as(usize, height);
    if (hasExtension(path, ".tga")) {
        // TGA stores dimensions as u16
        if (width > std.math.maxInt(u16) or height > std.math.maxInt(u16)) return error.ImageTooLargeForTga;
        // Convert to BGRA for TGA
        const bgra_data = try allocator.alloc(u8, pixels * 4);
        defer allocator.free(bgra_data);
        for (0..pixels) |i| {
            const color = error_map[i];
            bgra_data[i * 4 + 0] = @intCast((color >> 16) & 0xFF); // B
            bgra_data[i * 4 + 1] = @intCast((color >> 8) & 0xFF); // G
            bgra_data[i * 4 + 2] = @intCast((color >> 0) & 0xFF); // R
            bgra_data[i * 4 + 3] = @intCast((color >> 24) & 0xFF); // A
        }
        try saveTarga(allocator, sys_io, path, bgra_data, @intCast(width), @intCast(height));
    } else {
        // Convert to RGBA for PNG
        const rgba_data = try allocator.alloc(u8, pixels * 4);
        defer allocator.free(rgba_data);
        for (0..pixels) |i| {
            const color = error_map[i];
            rgba_data[i * 4 + 0] = @intCast((color >> 0) & 0xFF); // R
            rgba_data[i * 4 + 1] = @intCast((color >> 8) & 0xFF); // G
            rgba_data[i * 4 + 2] = @intCast((color >> 16) & 0xFF); // B
            rgba_data[i * 4 + 3] = @intCast((color >> 24) & 0xFF); // A
        }
        try savePNG(sys_io, path, rgba_data, width, height);
    }
}
