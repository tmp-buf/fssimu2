const std = @import("std");
const builtin = @import("builtin");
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

/// Rounds 16 samples at once. Explicit SIMD because Zig 0.17 disables LLVM's loop vectorizer.
inline fn round16x16(v: @Vector(16, u16)) @Vector(16, u8) {
    const V = @Vector(16, u32);
    return @intCast((@as(V, v) * @as(V, @splat(255)) + @as(V, @splat(32767))) / @as(V, @splat(65535)));
}

inline fn round16(v: u16) u8 {
    return @intCast((@as(u32, v) * 255 + 32767) / 65535);
}

fn round16To8(allocator: std.mem.Allocator, src: []const u16) ![]u8 {
    const out = try allocator.alloc(u8, src.len);
    var i: usize = 0;
    while (i + 16 <= src.len) : (i += 16) out[i..][0..16].* = round16x16(src[i..][0..16].*);
    for (src[i..], out[i..]) |v, *o| o.* = round16(v);
    return out;
}

test round16To8 {
    const out = try round16To8(std.testing.allocator, &.{ 0, 128, 129, 56438, 65535 });
    defer std.testing.allocator.free(out);
    try std.testing.expectEqualSlices(u8, &.{ 0, 0, 1, 220, 255 }, out);
}

fn round16RgbaToRgb8(allocator: std.mem.Allocator, src: []const u16) ![]u8 {
    const pixels = src.len / 4;
    const out = try allocator.alloc(u8, pixels * 3);
    const drop_alpha = [12]i32{ 0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14 };
    var i: usize = 0;
    while (i + 4 <= pixels) : (i += 4) {
        const px = round16x16(src[i * 4 ..][0..16].*);
        out[i * 3 ..][0..12].* = @shuffle(u8, px, undefined, drop_alpha);
    }
    while (i < pixels) : (i += 1) {
        inline for (0..3) |k| out[i * 3 + k] = round16(src[i * 4 + k]);
    }
    return out;
}

test "16-bit rounding matches scalar for every value" {
    const a = std.testing.allocator;
    // 65539 samples / 16387 pixels: neither is a multiple of the vector width.
    const src = try a.alloc(u16, 65539 + 9);
    defer a.free(src);
    for (src, 0..) |*v, i| v.* = @truncate(i);

    const flat = try round16To8(a, src[0..65539]);
    defer a.free(flat);
    for (src[0..65539], flat) |v, o| try std.testing.expectEqual(round16(v), o);

    const rgb = try round16RgbaToRgb8(a, src);
    defer a.free(rgb);
    try std.testing.expectEqual(src.len / 4 * 3, rgb.len);
    for (0..src.len / 4) |p| {
        for (0..3) |k| try std.testing.expectEqual(round16(src[p * 4 + k]), rgb[p * 3 + k]);
    }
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
            .channels = 3,
            .data = try round16RgbaToRgb8(allocator, buf16),
        };
    }

    // libspng supports SPNG_FMT_RGB8 for all color types, avoiding RGBA->RGB stripping later.
    const fmt: c_int = c.SPNG_FMT_RGB8;

    var out_size: usize = 0;
    if (c.spng_decoded_image_size(ctx, fmt, &out_size) != 0) return error.ImageSizeFailed;

    const out_buf = try allocator.alloc(u8, out_size);
    errdefer allocator.free(out_buf);

    if (c.spng_decode_image(ctx, out_buf.ptr, out_size, fmt, 0) != 0) return error.DecodeFailed;

    return .{
        .width = ihdr.width,
        .height = ihdr.height,
        .channels = 3,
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
    const data = c.WebPDecodeRGB(buf.ptr, buf.len, &width, &height);
    if (data == null) return error.WebPDecodeFailed;
    defer c.WebPFree(data);

    const out_size = @as(usize, @intCast(width)) * @as(usize, @intCast(height)) * 3;
    const out_buf = try allocator.alloc(u8, out_size);
    errdefer allocator.free(out_buf);
    @memcpy(out_buf, @as([*]const u8, @ptrCast(data))[0..out_size]);

    return .{
        .width = @intCast(width),
        .height = @intCast(height),
        .channels = 3,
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

/// Fast single-allocation loader for 8-bit binary PAM (P7) and PNM (P5/P6) files.
/// Avoids reading the entire file into a temporary buffer and copying it again.
/// Returns null if the file uses a non-fast variant (ASCII, 16-bit, bitmap, etc.),
/// letting the caller fall back to simpleimgio.
fn tryLoadFastRawPnmOrPam(allocator: std.mem.Allocator, sys_io: std.Io, path: []const u8) !?Image {
    const file = try std.Io.Dir.cwd().openFile(sys_io, path, .{});
    defer file.close(sys_io);

    var hdr: [4096]u8 = undefined;
    const n = try file.readPositionalAll(sys_io, &hdr, 0);
    if (n < 4 or hdr[0] != 'P') return null;

    var width: usize = 0;
    var height: usize = 0;
    var channels: u8 = 0;
    var data_start: usize = 0;

    if (hdr[1] == '7') {
        const end_hdr = std.mem.indexOf(u8, hdr[0..n], "ENDHDR\n") orelse
            std.mem.indexOf(u8, hdr[0..n], "ENDHDR\r\n") orelse return null;
        data_start = if (std.mem.startsWith(u8, hdr[end_hdr..n], "ENDHDR\r\n"))
            end_hdr + "ENDHDR\r\n".len
        else
            end_hdr + "ENDHDR\n".len;

        var maxval: u32 = 0;
        var lines = std.mem.tokenizeAny(u8, hdr[0..end_hdr], "\r\n");
        while (lines.next()) |line_raw| {
            const line = std.mem.trim(u8, line_raw, " \t");
            if (line.len == 0 or line[0] == '#') continue;
            var it = std.mem.tokenizeAny(u8, line, " \t");
            const key = it.next() orelse continue;
            const val = it.next() orelse continue;
            if (std.mem.eql(u8, key, "WIDTH")) {
                width = std.fmt.parseInt(usize, val, 10) catch return null;
            } else if (std.mem.eql(u8, key, "HEIGHT")) {
                height = std.fmt.parseInt(usize, val, 10) catch return null;
            } else if (std.mem.eql(u8, key, "DEPTH")) {
                const d = std.fmt.parseInt(usize, val, 10) catch return null;
                if (d < 1 or d > 4) return null;
                channels = @intCast(d);
            } else if (std.mem.eql(u8, key, "MAXVAL")) {
                maxval = std.fmt.parseInt(u32, val, 10) catch return null;
            } else if (std.mem.eql(u8, key, "TUPLTYPE")) {
                if (std.mem.eql(u8, val, "BLACKANDWHITE")) return null;
            }
        }
        if (width == 0 or height == 0 or channels == 0 or maxval != 255) return null;
    } else if (hdr[1] == '5' or hdr[1] == '6') {
        channels = if (hdr[1] == '6') 3 else 1;
        var pos: usize = 2;
        var tokens: [3]usize = undefined;
        for (0..3) |ti| {
            while (pos < n) {
                const ch = hdr[pos];
                if (ch == ' ' or ch == '\t' or ch == '\n' or ch == '\r') {
                    pos += 1;
                } else if (ch == '#') {
                    while (pos < n and hdr[pos] != '\n') pos += 1;
                } else break;
            }
            const start = pos;
            while (pos < n and hdr[pos] != ' ' and hdr[pos] != '\t' and hdr[pos] != '\n' and hdr[pos] != '\r') pos += 1;
            if (pos == start or pos >= n) return null;
            tokens[ti] = std.fmt.parseInt(usize, hdr[start..pos], 10) catch return null;
        }
        // Single whitespace separator after maxval
        pos += 1;
        if (pos > n or tokens[0] == 0 or tokens[1] == 0 or tokens[2] != 255) return null;
        width = tokens[0];
        height = tokens[1];
        data_start = pos;
    } else {
        return null;
    }

    const total = std.math.mul(usize, std.math.mul(usize, width, height) catch return null, channels) catch return null;
    const file_len = try file.length(sys_io);
    if (data_start + total > file_len) return null;

    const data = try allocator.alloc(u8, total);
    errdefer allocator.free(data);

    const in_hdr = @min(total, n - data_start);
    @memcpy(data[0..in_hdr], hdr[data_start .. data_start + in_hdr]);
    if (in_hdr < total) {
        const read_n = try file.readPositionalAll(sys_io, data[in_hdr..], data_start + in_hdr);
        if (read_n != total - in_hdr) return error.UnexpectedEof;
    }

    return .{
        .width = width,
        .height = height,
        .channels = channels,
        .data = data,
    };
}

pub fn loadSimpleImage(allocator: std.mem.Allocator, sys_io: std.Io, path: []const u8) !Image {
    if (!hasExtension(path, ".qoi")) {
        if (try tryLoadFastRawPnmOrPam(allocator, sys_io, path)) |fast| return fast;
    }
    const simple = if (hasExtension(path, ".qoi"))
        try imgio.decodeQoiFile(sys_io, allocator, path)
    else if (hasExtension(path, ".pam"))
        try imgio.decodePamFile(sys_io, allocator, path)
    else
        try imgio.decodePnmFile(sys_io, allocator, path);

    return simpleImageToRaster(allocator, simple);
}

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

/// Streaming Y4M reader that reads frame payloads directly into caller-owned buffers,
/// avoiding per-frame allocations and kernel page-fault overhead.
pub const Y4mReader = struct {
    allocator: std.mem.Allocator,
    file: std.Io.File,
    sys_io: std.Io,
    reader: std.Io.File.Reader,
    reader_buf: []u8,

    width: usize,
    height: usize,
    bit_depth: imgio.BitDepth,
    full_range: bool,
    y_bytes: usize,
    c_bytes: usize,
    frame_bytes: usize,

    pub fn init(allocator: std.mem.Allocator, sys_io: std.Io, file: std.Io.File) !Y4mReader {
        const reader_buf = try allocator.alloc(u8, 64 * 1024);
        errdefer allocator.free(reader_buf);

        var r: Y4mReader = .{
            .allocator = allocator,
            .file = file,
            .sys_io = sys_io,
            .reader = file.readerStreaming(sys_io, reader_buf),
            .reader_buf = reader_buf,
            .width = 0,
            .height = 0,
            .bit_depth = .b8,
            .full_range = false,
            .y_bytes = 0,
            .c_bytes = 0,
            .frame_bytes = 0,
        };

        const line = (r.reader.interface.takeDelimiter('\n') catch |err| switch (err) {
            error.ReadFailed => return error.ReadFailed,
            error.StreamTooLong => return error.LineTooLong,
        }) orelse return error.UnexpectedEof;

        var it = std.mem.tokenizeScalar(u8, line, ' ');
        const magic = it.next() orelse return error.NotY4M;
        if (!std.mem.eql(u8, magic, "YUV4MPEG2")) return error.NotY4M;

        while (it.next()) |tok| {
            if (tok.len == 0) continue;
            switch (tok[0]) {
                'W' => r.width = std.fmt.parseInt(usize, tok[1..], 10) catch return error.BadNumber,
                'H' => r.height = std.fmt.parseInt(usize, tok[1..], 10) catch return error.BadNumber,
                'I' => if (tok.len < 2 or tok[1] != 'p') return error.UnsupportedInterlace,
                'C' => {
                    const ct = tok[1..];
                    if (!std.mem.startsWith(u8, ct, "420")) return error.UnsupportedChroma;
                    if (containsIgnoreCase(ct, "p9"))
                        r.bit_depth = .b9
                    else if (containsIgnoreCase(ct, "p10"))
                        r.bit_depth = .b10
                    else if (containsIgnoreCase(ct, "p12"))
                        r.bit_depth = .b12
                    else if (containsIgnoreCase(ct, "p16"))
                        r.bit_depth = .b16
                    else
                        r.bit_depth = .b8;
                },
                else => {
                    if (std.ascii.eqlIgnoreCase(tok, "XCOLORRANGE=FULL")) r.full_range = true;
                },
            }
        }
        if (r.width == 0 or r.height == 0) return error.InvalidDimensions;

        const bps: usize = if (r.bit_depth == .b8) 1 else 2;
        const cw = (r.width + 1) / 2;
        const ch = (r.height + 1) / 2;
        r.y_bytes = r.width * r.height * bps;
        r.c_bytes = cw * ch * bps;
        r.frame_bytes = r.y_bytes + 2 * r.c_bytes;
        return r;
    }

    pub fn deinit(self: *Y4mReader) void {
        self.allocator.free(self.reader_buf);
        self.* = undefined;
    }

    /// Reads the next frame payload directly into `dst` (must be `frame_bytes` long).
    /// Returns false on clean EOF.
    pub fn readFrameInto(self: *Y4mReader, dst: []u8) !bool {
        const line = (self.reader.interface.takeDelimiter('\n') catch |err| switch (err) {
            error.ReadFailed => return error.ReadFailed,
            error.StreamTooLong => return error.LineTooLong,
        }) orelse return false;
        if (!std.mem.startsWith(u8, line, "FRAME")) return error.BadFrameMarker;

        self.reader.interface.readSliceAll(dst[0..self.frame_bytes]) catch |err| switch (err) {
            error.ReadFailed => return error.ReadFailed,
            error.EndOfStream => return error.UnexpectedEof,
        };
        return true;
    }

    /// Down-converts a high-bit-depth (>8-bit little-endian u16) YUV420 payload into an 8-bit payload.
    pub fn convertTo8Bit(self: *const Y4mReader, src: []const u8, dst8: []u8) void {
        const maxval: u32 = switch (self.bit_depth) {
            .b8 => 255,
            .b9 => 511,
            .b10 => 1023,
            .b12 => 4095,
            .b16 => 65535,
        };
        const half = maxval / 2;
        const samples = self.frame_bytes / 2;
        for (0..samples) |i| {
            const v: u32 = @as(u32, src[i * 2]) | (@as(u32, src[i * 2 + 1]) << 8);
            const clamped = @min(v, maxval);
            dst8[i] = @intCast((clamped * 255 + half) / maxval);
        }
    }
};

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

fn convertRgba32RowToBgra(dst: []u8, src: []const u32) void {
    const n = src.len;
    var i: usize = 0;
    if (comptime builtin.target.cpu.arch.endian() == .little) {
        const src_bytes = std.mem.sliceAsBytes(src);
        const mask = @Vector(32, i32){
            2,  1,  0,  3,  6,  5,  4,  7,
            10, 9,  8,  11, 14, 13, 12, 15,
            18, 17, 16, 19, 22, 21, 20, 23,
            26, 25, 24, 27, 30, 29, 28, 31,
        };
        while (i + 8 <= n) : (i += 8) {
            const v: @Vector(32, u8) = src_bytes[i * 4 ..][0..32].*;
            dst[i * 4 ..][0..32].* = @shuffle(u8, v, undefined, mask);
        }
    }
    while (i < n) : (i += 1) {
        const color = src[i];
        dst[i * 4 + 0] = @intCast((color >> 16) & 0xFF); // B
        dst[i * 4 + 1] = @intCast((color >> 8) & 0xFF); // G
        dst[i * 4 + 2] = @intCast((color >> 0) & 0xFF); // R
        dst[i * 4 + 3] = @intCast((color >> 24) & 0xFF); // A
    }
}

fn saveTargaFromRgba32(allocator: std.mem.Allocator, sys_io: std.Io, path: []const u8, error_map: []const u32, width: u16, height: u16) !void {
    const w: usize = width;
    const h: usize = height;
    const row_bytes = w * 4;

    var header: [18]u8 = undefined;
    header[0] = 0; // ID length
    header[1] = 0; // Color map type
    header[2] = 2; // Image type (uncompressed true-color)
    @memset(header[3..8], 0); // Color map spec (5 bytes, all 0)
    std.mem.writeInt(u16, header[8..10], 0, .little); // X-origin
    std.mem.writeInt(u16, header[10..12], 0, .little); // Y-origin
    std.mem.writeInt(u16, header[12..14], width, .little); // Width
    std.mem.writeInt(u16, header[14..16], height, .little); // Height
    header[16] = 32; // Pixel depth
    header[17] = 8; // Image descriptor (alpha depth 8, bottom-left origin)

    const file = try std.Io.Dir.cwd().createFile(sys_io, path, .{});
    defer file.close(sys_io);
    try file.writeStreamingAll(sys_io, &header);

    if (row_bytes == 0 or h == 0) return;

    // Stream flipped BGRA rows in ~256 KiB chunks to avoid 66+ MB temp allocations at 4K.
    const chunk_rows: usize = @max(1, @min(h, 262144 / row_bytes));
    const chunk_buf = try allocator.alloc(u8, chunk_rows * row_bytes);
    defer allocator.free(chunk_buf);

    var y_out: usize = 0;
    while (y_out < h) {
        const rows = @min(chunk_rows, h - y_out);
        for (0..rows) |r| {
            const src_y = h - 1 - (y_out + r);
            convertRgba32RowToBgra(
                chunk_buf[r * row_bytes ..][0..row_bytes],
                error_map[src_y * w ..][0..w],
            );
        }
        try file.writeStreamingAll(sys_io, chunk_buf[0 .. rows * row_bytes]);
        y_out += rows;
    }
}

pub fn saveErrorMap(allocator: std.mem.Allocator, sys_io: std.Io, path: []const u8, error_map: []const u32, width: u32, height: u32) !void {
    const pixels = @as(usize, width) * @as(usize, height);
    if (hasExtension(path, ".tga")) {
        // TGA stores dimensions as u16
        if (width > std.math.maxInt(u16) or height > std.math.maxInt(u16)) return error.ImageTooLargeForTga;
        try saveTargaFromRgba32(allocator, sys_io, path, error_map[0..pixels], @intCast(width), @intCast(height));
    } else {
        // On little-endian targets, packed 0xAABBGGRR u32 pixels already have RGBA byte order.
        if (comptime builtin.target.cpu.arch.endian() == .little) {
            try savePNG(sys_io, path, std.mem.sliceAsBytes(error_map[0..pixels]), width, height);
            return;
        }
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
