const std = @import("std");
const math = std.math;
const scl = @import("linearlight.zig");
const err_map = @import("err_map.zig");

// SSIMULACRA2 Metric Implementation

pub const Ssimu2Error = error{
    InvalidChannelCount,
    OutOfMemory,
};

const K_SIZE = 9;
const RADIUS = 4;
const VEC_LEN = 8;
const F32x8 = @Vector(VEC_LEN, f32);
const F32x4 = @Vector(4, f32);
const U32x8 = @Vector(VEC_LEN, u32);
const F64x4 = @Vector(4, f64);

/// Target size, in floats, of one strip of one plane. Each scale is processed
/// in strips of this many pixels so the working set stays in cache.
const strip_budget_floats: usize = 16 * 1024;
const MIN_STRIP_ROWS = 4;
/// Rows the XYB ring holds beyond one strip: a blur halo above and below,
/// plus one row to keep the rows produced so far even, plus one spare.
const WIN_EXTRA_ROWS = 2 * RADIUS + 2;
/// Rows of linear RGB produced at once beyond one strip (first strip: lower halo).
const LIN_EXTRA_ROWS = RADIUS + 2;

fn stripRows(stride: u32, h: u32) u32 {
    const rows = strip_budget_floats / @max(stride, 1);
    return @intCast(@min(@max(rows, MIN_STRIP_ROWS), h));
}

/// Upper bound of `stripRows(stride, h) * stride` over every scale of an image `width` wide.
fn maxStripFloats(width: u32) usize {
    return @max(strip_budget_floats, @as(usize, MIN_STRIP_ROWS) * width);
}

/// Per-strip buffers, carved out of `Workspace.strip`.
const StripBuffers = struct {
    /// product of two XYB planes, with blur halo
    prod: []f32,
    /// s11, s22, s12, mu1, mu2
    blurred: [5][]f32,
    /// ring of the most recent XYB rows, per image
    win: [2][3][]f32,
    /// linear RGB rows of scale 0, per image
    lin: [2][3][]f32,

    fn floats(width: u32) usize {
        const m = maxStripFloats(width);
        const w: usize = width;
        return (m + 2 * RADIUS * w) + 5 * m + 6 * (m + WIN_EXTRA_ROWS * w) + 6 * (m + LIN_EXTRA_ROWS * w);
    }

    fn carve(buf: []f32, width: u32) StripBuffers {
        const m = maxStripFloats(width);
        const w: usize = width;
        var rest = buf;
        var out: StripBuffers = undefined;
        out.prod = take(&rest, m + 2 * RADIUS * w);
        for (&out.blurred) |*b| b.* = take(&rest, m);
        for (&out.win) |*img| for (img) |*plane| {
            plane.* = take(&rest, m + WIN_EXTRA_ROWS * w);
        };
        for (&out.lin) |*img| for (img) |*plane| {
            plane.* = take(&rest, m + LIN_EXTRA_ROWS * w);
        };
        return out;
    }

    fn take(rest: *[]f32, n: usize) []f32 {
        const out = rest.*[0..n];
        rest.* = rest.*[n..];
        return out;
    }
};

pub const Workspace = struct {
    allocator: std.mem.Allocator,
    width: u32,
    height: u32,
    /// linear RGB of both images from scale 1 down: six half-size planes
    pyramid: []f32,
    strip: []f32,
    scratch: []f32,
    /// two full-size planes, allocated the first time an error map is requested
    err: []f32,

    pub fn init(allocator: std.mem.Allocator, width: u32, height: u32) !Workspace {
        var ws: Workspace = .{
            .allocator = allocator,
            .width = 0,
            .height = 0,
            .pyramid = &[_]f32{},
            .strip = &[_]f32{},
            .scratch = &[_]f32{},
            .err = &[_]f32{},
        };
        try ws.ensureCapacity(width, height);
        return ws;
    }

    pub fn deinit(self: *Workspace) void {
        self.free();
        self.* = undefined;
    }

    fn free(self: *Workspace) void {
        inline for (.{ "pyramid", "strip", "scratch", "err" }) |name| {
            if (@field(self, name).len > 0) self.allocator.free(@field(self, name));
            @field(self, name) = &[_]f32{};
        }
        self.width = 0;
        self.height = 0;
    }

    fn pyramidPlaneLen(width: u32, height: u32) usize {
        return @as(usize, (width + 1) / 2) * @as(usize, (height + 1) / 2);
    }

    pub fn ensureCapacity(self: *Workspace, width: u32, height: u32) !void {
        if (self.width == width and self.height == height and self.strip.len > 0) return;
        self.free();
        errdefer self.free();

        self.pyramid = try self.allocator.alignedAlloc(f32, .of(f32), 6 * pyramidPlaneLen(width, height));
        self.strip = try self.allocator.alignedAlloc(f32, .of(f32), StripBuffers.floats(width));
        self.scratch = try self.allocator.alignedAlloc(f32, .of(f32), width);

        self.width = width;
        self.height = height;
    }

    fn ensureErrorPlanes(self: *Workspace) !void {
        if (self.err.len > 0) return;
        self.err = try self.allocator.alignedAlloc(f32, .of(f32), 2 * @as(usize, self.width) * self.height);
    }
};

pub fn computeSsimu2WithWorkspace(
    workspace: *Workspace,
    reference: []const u8,
    distorted: []const u8,
    width: u32,
    height: u32,
    channels: u32,
    error_map: ?[]u32,
) Ssimu2Error!f64 {
    if (channels != 3 and channels != 4) return Ssimu2Error.InvalidChannelCount;

    const pixels = @as(usize, width) * @as(usize, height);
    const expected_len = pixels * @as(usize, channels);

    std.debug.assert(reference.len >= expected_len);
    std.debug.assert(distorted.len >= expected_len);

    try workspace.ensureCapacity(width, height);
    if (error_map != null) try workspace.ensureErrorPlanes();

    return process(workspace, reference, distorted, width, height, channels, error_map);
}

pub fn computeSsimu2(
    allocator: std.mem.Allocator,
    reference: []const u8,
    distorted: []const u8,
    width: u32,
    height: u32,
    channels: u32,
    error_map: ?[]u32,
) Ssimu2Error!f64 {
    var workspace = try Workspace.init(allocator, width, height);
    defer workspace.deinit();
    return computeSsimu2WithWorkspace(&workspace, reference, distorted, width, height, channels, error_map);
}

/// Images smaller than this are scored on one thread: starting a thread costs more than it saves.
const PARALLEL_MIN_PIXELS = 256 * 256;

/// Same result as `computeSsimu2`, using two threads: scale 0 is scored on the
/// calling thread and scales 1-5 on a second one. No error map.
pub fn computeSsimu2Parallel(
    allocator: std.mem.Allocator,
    reference: []const u8,
    distorted: []const u8,
    width: u32,
    height: u32,
    channels: u32,
) Ssimu2Error!f64 {
    const pixels = @as(usize, width) * @as(usize, height);
    if (pixels < PARALLEL_MIN_PIXELS)
        return computeSsimu2(allocator, reference, distorted, width, height, channels, null);
    if (channels != 3 and channels != 4) return Ssimu2Error.InvalidChannelCount;
    std.debug.assert(reference.len >= pixels * channels);
    std.debug.assert(distorted.len >= pixels * channels);

    var ws0 = try Workspace.init(allocator, width, height);
    defer ws0.deinit();
    var ws1 = try Workspace.init(allocator, width, height);
    defer ws1.deinit();

    var plane_avg_ssim: [6][6]f64 = std.mem.zeroes([6][6]f64);
    var plane_avg_edge: [6][12]f64 = std.mem.zeroes([6][12]f64);

    const lower_scales = std.Thread.spawn(.{}, processScales, .{
        &ws1, reference, distorted, width, height, channels, 1, 6, false, &plane_avg_ssim, &plane_avg_edge,
    }) catch {
        // no thread available: do everything here
        processScales(&ws0, reference, distorted, width, height, channels, 0, 6, false, &plane_avg_ssim, &plane_avg_edge);
        return score(plane_avg_ssim, plane_avg_edge);
    };
    processScales(&ws0, reference, distorted, width, height, channels, 0, 1, false, &plane_avg_ssim, &plane_avg_edge);
    lower_scales.join();

    return score(plane_avg_ssim, plane_avg_edge);
}

inline fn loadF32x8(src: []const f32, index: usize) F32x8 {
    return @as(*align(1) const F32x8, @ptrCast(src.ptr + index)).*;
}

inline fn storeF32x8(dst: []f32, index: usize, value: F32x8) void {
    @as(*align(1) F32x8, @ptrCast(dst.ptr + index)).* = value;
}

inline fn loadF32x4(src: []const f32, index: usize) F32x4 {
    return @as(*align(1) const F32x4, @ptrCast(src.ptr + index)).*;
}

inline fn multiply(src1: []const f32, src2: []const f32, dst: []f32, stride: u32, w: u32, h: u32) void {
    var y: u32 = 0;
    while (y < h) : (y += 1) {
        const row: usize = @as(usize, y) * stride;
        var x: usize = 0;
        while (x + VEC_LEN <= w) : (x += VEC_LEN) {
            storeF32x8(dst, row + x, loadF32x8(src1, row + x) * loadF32x8(src2, row + x));
        }
        while (x < w) : (x += 1) {
            dst[row + x] = src1[row + x] * src2[row + x];
        }
    }
}

const KERNEL = [K_SIZE]f32{
    0.0076144188642501831054687500,
    0.0360749699175357818603515625,
    0.1095860823988914489746093750,
    0.2134445458650588989257812500,
    0.2665599882602691650390625000,
    0.2134445458650588989257812500,
    0.1095860823988914489746093750,
    0.0360749699175357818603515625,
    0.0076144188642501831054687500,
};

/// One output sample of the 9-tap blur, for f32 or a vector of f32.
/// The kernel is symmetric, so mirrored taps are added first and share a
/// multiply: 5 fused multiply-adds instead of 9 multiplies and 8 adds.
inline fn convolve(comptime T: type, taps: [K_SIZE]T) T {
    const coeff = struct {
        inline fn of(comptime k: usize) T {
            return if (@typeInfo(T) == .vector) @splat(KERNEL[k]) else KERNEL[k];
        }
    }.of;
    comptime for (0..RADIUS) |k| std.debug.assert(KERNEL[k] == KERNEL[K_SIZE - 1 - k]);

    var acc: T = coeff(RADIUS) * taps[RADIUS];
    inline for (0..RADIUS) |k|
        acc = @mulAdd(T, coeff(k), taps[k] + taps[K_SIZE - 1 - k], acc);
    return acc;
}

fn blurH(srcp: []const f32, dstp: []f32, w: i32) void {
    // left edge, and the right edge below: taps past the border are mirrored
    var j: i32 = 0;
    while (j < @min(w, RADIUS)) : (j += 1)
        dstp[@intCast(j)] = convolve(f32, mirroredTaps(srcp, j, w));

    const interior_end: usize = @intCast(w - @min(w, RADIUS));
    var ju: usize = RADIUS;
    while (ju + VEC_LEN <= interior_end) : (ju += VEC_LEN) {
        var taps: [K_SIZE]F32x8 = undefined;
        inline for (0..K_SIZE) |k| taps[k] = loadF32x8(srcp, ju + k - RADIUS);
        storeF32x8(dstp, ju, convolve(F32x8, taps));
    }

    j = @intCast(ju);
    while (j < w - @min(w, RADIUS)) : (j += 1) {
        const first: usize = @intCast(j - RADIUS);
        var taps: [K_SIZE]f32 = undefined;
        inline for (0..K_SIZE) |k| taps[k] = srcp[first + k];
        dstp[@intCast(j)] = convolve(f32, taps);
    }

    j = @max(RADIUS, w - @min(w, RADIUS));
    while (j < w) : (j += 1)
        dstp[@intCast(j)] = convolve(f32, mirroredTaps(srcp, j, w));
}

inline fn mirroredTaps(srcp: []const f32, j: i32, w: i32) [K_SIZE]f32 {
    const dist_from_right: i32 = w - 1 - j;
    var taps: [K_SIZE]f32 = undefined;
    inline for (0..K_SIZE) |ku| {
        const k: i32 = ku;
        const idx: i32 = if (k < RADIUS)
            (if (j < RADIUS - k) @min(RADIUS - k - j, w - 1) else (j - RADIUS + k))
        else
            (if (dist_from_right < k - RADIUS) (j - @min(k - RADIUS - dist_from_right, j)) else (j - RADIUS + k));
        taps[ku] = srcp[@intCast(idx)];
    }
    return taps;
}

inline fn blurV(src: [K_SIZE][]const f32, dstp: []f32, w: u32) void {
    var j: usize = 0;
    while (j + VEC_LEN <= w) : (j += VEC_LEN) {
        var taps: [K_SIZE]F32x8 = undefined;
        inline for (0..K_SIZE) |k| taps[k] = loadF32x8(src[k], j);
        storeF32x8(dstp, j, convolve(F32x8, taps));
    }
    while (j < w) : (j += 1) {
        var taps: [K_SIZE]f32 = undefined;
        inline for (0..K_SIZE) |k| taps[k] = src[k][j];
        dstp[j] = convolve(f32, taps);
    }
}

test convolve {
    // a flat signal stays flat, and the vector and scalar paths agree
    const flat: [K_SIZE]f32 = @splat(0.75);
    try std.testing.expectApproxEqAbs(@as(f32, 0.75), convolve(f32, flat), 1e-6);
    var taps: [K_SIZE]f32 = undefined;
    var vtaps: [K_SIZE]F32x8 = undefined;
    for (&taps, &vtaps, 0..) |*t, *v, k| {
        t.* = @floatFromInt(k * k + 1);
        v.* = @splat(t.*);
    }
    const lanes: [VEC_LEN]f32 = convolve(F32x8, vtaps);
    try std.testing.expectEqual(convolve(f32, taps), lanes[0]);
}

/// Where the rows of one plane live: contiguous from image row `row0`, or in a
/// ring of `ring_rows` rows where image row r sits in slot `r % ring_rows`.
const RowSource = struct {
    data: []const f32,
    stride: u32,
    row0: u32 = 0,
    ring_rows: u32 = 0,

    inline fn row(self: RowSource, r: u32) []const f32 {
        const index = if (self.ring_rows != 0) r % self.ring_rows else r - self.row0;
        return self.data[@as(usize, index) * self.stride ..];
    }
};

/// Blurs output rows y0..y1 of an image that is `h` rows tall.
/// `src` must hold rows y0-RADIUS..y1+RADIUS (clipped to the image).
/// `dst` receives the rows starting at index 0.
inline fn blurRows(src: RowSource, dst: []f32, stride: u32, w: u32, h: u32, y0: u32, y1: u32, tmp_row: []f32) void {
    var i: i32 = @bitCast(y0);
    const ih: i32 = @bitCast(h);
    while (i < @as(i32, @bitCast(y1))) : (i += 1) {
        const ui: u32 = @bitCast(i);
        var srcp_rows: [K_SIZE][]const f32 = undefined;
        const dstp_row: []f32 = dst[((ui - y0) * stride)..];
        const dist_from_bottom: i32 = ih - 1 - i;

        var k: i32 = 0;
        while (k < RADIUS) : (k += 1) {
            const row: i32 = if (i < RADIUS - k) (@min(RADIUS - k - i, ih - 1)) else (i - RADIUS + k);
            const urow: u32 = @bitCast(row);
            srcp_rows[@intCast(k)] = src.row(urow);
        }
        k = RADIUS;
        while (k < K_SIZE) : (k += 1) {
            const row: i32 = if (dist_from_bottom < k - RADIUS)
                (i - @min(k - RADIUS - dist_from_bottom, i))
            else
                (i - RADIUS + k);
            const urow: u32 = @bitCast(row);
            srcp_rows[@intCast(k)] = src.row(urow);
        }

        blurV(srcp_rows, tmp_row, w);
        blurH(tmp_row, dstp_row, @intCast(w));
    }
}

const K_D0: f32 = 0.0037930734;
const K_D1: f32 = std.math.lossyCast(f32, math.cbrt(K_D0));

const V00: f32 = 0.0;
const V05: f32 = 0.5;
const V10: f32 = 1.0;
const V001: f32 = 0.01;
const V055: f32 = 0.55;
const V042: f32 = 0.42;
const V140: f32 = 14.0;

const weight = [108]f64{
    0.0,
    0.0007376606707406586,
    0.0,
    0.0,
    0.0007793481682867309,
    0.0,
    0.0,
    0.0004371155730107379,
    0.0,
    1.1041726426657346,
    0.00066284834129271,
    0.00015231632783718752,
    0.0,
    0.0016406437456599754,
    0.0,
    1.8422455520539298,
    11.441172603757666,
    0.0,
    0.0007989109436015163,
    0.000176816438078653,
    0.0,
    1.8787594979546387,
    10.94906990605142,
    0.0,
    0.0007289346991508072,
    0.9677937080626833,
    0.0,
    0.00014003424285435884,
    0.9981766977854967,
    0.00031949755934435053,
    0.0004550992113792063,
    0.0,
    0.0,
    0.0013648766163243398,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    7.466890328078848,
    0.0,
    17.445833984131262,
    0.0006235601634041466,
    0.0,
    0.0,
    6.683678146179332,
    0.00037724407979611296,
    1.027889937768264,
    225.20515300849274,
    0.0,
    0.0,
    19.213238186143016,
    0.0011401524586618361,
    0.001237755635509985,
    176.39317598450694,
    0.0,
    0.0,
    24.43300999870476,
    0.28520802612117757,
    0.0004485436923833408,
    0.0,
    0.0,
    0.0,
    34.77906344483772,
    44.835625328877896,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0008680556573291698,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0005313191874358747,
    0.0,
    0.00016533814161379112,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0004179171803251336,
    0.0017290828234722833,
    0.0,
    0.0020827005846636437,
    0.0,
    0.0,
    8.826982764996862,
    23.19243343998926,
    0.0,
    95.1080498811086,
    0.9863978034400682,
    0.9834382792465353,
    0.0012286405048278493,
    171.2667255897307,
    0.9807858872435379,
    0.0,
    0.0,
    0.0,
    0.0005130064588990679,
    0.0,
    0.00010854057858411537,
};

inline fn getWeight(c: i32, scale: i32, map: i32, norm: i32) f64 {
    std.debug.assert(c >= 0 and c < 3);
    std.debug.assert(scale >= 0 and scale < 6);
    std.debug.assert(map >= 0 and map < 3);
    std.debug.assert(norm >= 0 and norm < 2);
    const idx = 36 * c + 6 * scale + 3 * norm + map;
    std.debug.assert(idx >= 0 and idx < 108);
    return weight[@intCast(idx)];
}

inline fn activeWeight(plane: i32, scale: i32, map: i32) bool {
    const w0 = @abs(getWeight(plane, scale, map, 0));
    const w1 = @abs(getWeight(plane, scale, map, 1));
    return @max(w0, w1) > 0.01;
}

const K_M02 = 0.078;
const K_M00 = 0.30;
const K_M01 = V10 - K_M02 - K_M00;
const K_M12 = 0.078;
const K_M10 = 0.23;
const K_M11 = V10 - K_M12 - K_M10;
const K_M20 = 0.24342269;
const K_M21 = 0.20476745;
const K_M22 = V10 - K_M20 - K_M21;

const OPSIN_ABSORBANCE_MATRIX = [_]f32{
    K_M00, K_M01, K_M02,
    K_M10, K_M11, K_M12,
    K_M20, K_M21, K_M22,
};
const OPSIN_ABSORBANCE_BIAS: f32 = K_D0;
const ABSORBANCE_BIAS: f32 = -K_D1;

/// Cube root in f32, within 1 ulp of std.math.cbrt: the same bit-trick seed,
/// then one Halley and one Newton step.
/// Only valid for positive normal inputs: xybVec always passes at least OPSIN_ABSORBANCE_BIAS.
inline fn cbrtVec(x: F32x8) F32x8 {
    const bits: U32x8 = @bitCast(x);
    var t: F32x8 = @bitCast(bits / @as(U32x8, @splat(3)) + @as(U32x8, @splat(709958130)));
    const r = t * t * t;
    t = t * (x + x + r) / (x + r + r);
    const t2 = t * t;
    return t - (t2 * t - x) / (splat(3.0) * t2);
}

test cbrtVec {
    var x: f32 = OPSIN_ABSORBANCE_BIAS;
    while (x < 1.01) : (x += 0.000137) {
        const got: [VEC_LEN]f32 = cbrtVec(@splat(x));
        const want_bits: i64 = @as(u32, @bitCast(math.cbrt(x)));
        const got_bits: i64 = @as(u32, @bitCast(got[0]));
        try std.testing.expect(@abs(want_bits - got_bits) <= 1);
    }
}

inline fn splat(v: f32) F32x8 {
    return @splat(v);
}

/// Linear RGB to the positive XYB that the metric works in.
inline fn xybVec(rgb: [3]F32x8) [3]F32x8 {
    var mixed: [3]F32x8 = undefined;
    inline for (0..3) |i| {
        const m = OPSIN_ABSORBANCE_MATRIX[i * 3 ..][0..3];
        const absorbed = @mulAdd(F32x8, splat(m[0]), rgb[0], @mulAdd(F32x8, splat(m[1]), rgb[1], @mulAdd(F32x8, splat(m[2]), rgb[2], splat(OPSIN_ABSORBANCE_BIAS))));
        mixed[i] = cbrtVec(@max(absorbed, splat(V00))) + splat(ABSORBANCE_BIAS);
    }
    const x = splat(V05) * (mixed[0] - mixed[1]);
    const y = splat(V05) * (mixed[0] + mixed[1]);
    return .{
        x * splat(V140) + splat(V042),
        y + splat(V001),
        (mixed[2] - y) + splat(V055),
    };
}

inline fn toXYB(srcp: [3][]const f32, dstp: [3][]f32, stride: u32, w: u32, h: u32) void {
    var y: usize = 0;
    while (y < h) : (y += 1) {
        const row = y * stride;
        var x: usize = 0;
        while (x + VEC_LEN <= w) : (x += VEC_LEN) {
            const out = xybVec(.{ loadF32x8(srcp[0], row + x), loadF32x8(srcp[1], row + x), loadF32x8(srcp[2], row + x) });
            inline for (0..3) |i| storeF32x8(dstp[i], row + x, out[i]);
        }
        if (x < w) {
            // row tail: pad with black so it goes through the same vector code
            const n = w - x;
            var in: [3][VEC_LEN]f32 = @splat(@splat(0.0));
            inline for (0..3) |i| @memcpy(in[i][0..n], srcp[i][row + x ..][0..n]);
            const out = xybVec(.{ in[0], in[1], in[2] });
            inline for (0..3) |i| {
                const lanes: [VEC_LEN]f32 = out[i];
                @memcpy(dstp[i][row + x ..][0..n], lanes[0..n]);
            }
        }
    }
}

inline fn tothe4th(y: f64) f64 {
    const x = y * y;
    return x * x;
}

inline fn ssimMap(
    s11: []f32,
    s22: []f32,
    s12: []f32,
    mu1: []f32,
    mu2: []f32,
    stride: u32,
    w: u32,
    h: u32,
    plane: u32,
    sums: *[2]f64,
    error_map: ?[]f32,
    scale: u32,
) void {
    var sum1 = sums.*;
    var y: u32 = 0;
    while (y < h) : (y += 1) {
        const row = y * stride;
        var x: usize = 0;
        if (error_map == null) {
            var sum_d: F64x4 = @splat(0.0);
            var sum_d4: F64x4 = @splat(0.0);
            while (x + 4 <= w) : (x += 4) {
                const m1: F64x4 = @floatCast(loadF32x4(mu1, row + x));
                const m2: F64x4 = @floatCast(loadF32x4(mu2, row + x));
                const s11v: F64x4 = @floatCast(loadF32x4(s11, row + x));
                const s22v: F64x4 = @floatCast(loadF32x4(s22, row + x));
                const s12v: F64x4 = @floatCast(loadF32x4(s12, row + x));

                const m11 = m1 * m1;
                const m22 = m2 * m2;
                const m12 = m1 * m2;
                const m_diff = m1 - m2;
                const num_m = @as(F64x4, @splat(1.0)) - m_diff * m_diff;
                const num_s = (s12v - m12) * @as(F64x4, @splat(2.0)) + @as(F64x4, @splat(0.0009));
                const denom_s = (s11v - m11) + (s22v - m22) + @as(F64x4, @splat(0.0009));
                const d = @max(@as(F64x4, @splat(1.0)) - ((num_m * num_s) / denom_s), @as(F64x4, @splat(0.0)));
                const d2 = d * d;
                sum_d += d;
                sum_d4 += d2 * d2;
            }
            sum1[0] += @reduce(.Add, sum_d);
            sum1[1] += @reduce(.Add, sum_d4);
        }
        while (x < w) : (x += 1) {
            const m1: f32 = @floatCast(mu1[row + x]);
            const m2: f32 = @floatCast(mu2[row + x]);
            const m11 = m1 * m1;
            const m22 = m2 * m2;
            const m12 = m1 * m2;
            const m_diff = m1 - m2;
            const num_m: f64 = @mulAdd(f32, m_diff, -m_diff, 1.0);
            const num_s: f64 = @mulAdd(f32, (@as(f32, @floatCast(s12[row + x])) - m12), 2.0, 0.0009);
            const denom_s: f64 = (@as(f32, @floatCast(s11[row + x])) - m11) + (@as(f32, @floatCast(s22[row + x])) - m22) + 0.0009;
            const d1: f64 = @max(1.0 - ((num_m * num_s) / denom_s), 0.0);
            sum1[0] += d1;
            sum1[1] += tothe4th(d1);

            if (error_map) |emap| {
                const d: f32 = @floatCast(d1);
                const weight1: f32 = @floatCast(getWeight(@intCast(plane), @intCast(scale), 0, 0));
                const weight2: f32 = @floatCast(getWeight(@intCast(plane), @intCast(scale), 0, 1));
                emap[row + x] += weight1 * d;
                emap[row + x] += weight2 * d;
            }
        }
    }
    sums.* = sum1;
}

inline fn edgeMap(
    im1: []f32,
    im2: []f32,
    mu1: []f32,
    mu2: []f32,
    stride: u32,
    w: u32,
    h: u32,
    plane: u32,
    sums: *[4]f64,
    error_map: ?[]f32,
    scale: u32,
) void {
    var sum2 = sums.*;
    var y: u32 = 0;
    while (y < h) : (y += 1) {
        const row = y * stride;
        var x: usize = 0;
        if (error_map == null) {
            var sum_artifact: F64x4 = @splat(0.0);
            var sum_artifact4: F64x4 = @splat(0.0);
            var sum_lost: F64x4 = @splat(0.0);
            var sum_lost4: F64x4 = @splat(0.0);
            while (x + 4 <= w) : (x += 4) {
                const im1v: F64x4 = @floatCast(loadF32x4(im1, row + x));
                const im2v: F64x4 = @floatCast(loadF32x4(im2, row + x));
                const mu1v: F64x4 = @floatCast(loadF32x4(mu1, row + x));
                const mu2v: F64x4 = @floatCast(loadF32x4(mu2, row + x));

                const d = (@as(F64x4, @splat(1.0)) + @abs(im2v - mu2v)) /
                    (@as(F64x4, @splat(1.0)) + @abs(im1v - mu1v)) - @as(F64x4, @splat(1.0));
                const artifact = @max(d, @as(F64x4, @splat(0.0)));
                const detail_lost = @max(-d, @as(F64x4, @splat(0.0)));
                const artifact2 = artifact * artifact;
                const lost2 = detail_lost * detail_lost;
                sum_artifact += artifact;
                sum_artifact4 += artifact2 * artifact2;
                sum_lost += detail_lost;
                sum_lost4 += lost2 * lost2;
            }
            sum2[0] += @reduce(.Add, sum_artifact);
            sum2[1] += @reduce(.Add, sum_artifact4);
            sum2[2] += @reduce(.Add, sum_lost);
            sum2[3] += @reduce(.Add, sum_lost4);
        }
        while (x < w) : (x += 1) {
            const d1: f64 = (1.0 + @as(f64, @abs(@as(f32, @floatCast(im2[row + x])) - @as(f32, @floatCast(mu2[row + x]))))) /
                (1.0 + @as(f64, @abs(@as(f32, @floatCast(im1[row + x])) - @as(f32, @floatCast(mu1[row + x]))))) - 1.0;
            const artifact: f64 = @max(d1, 0.0);
            sum2[0] += artifact;
            sum2[1] += tothe4th(artifact);
            const detail_lost: f64 = @max(-d1, 0.0);
            sum2[2] += detail_lost;
            sum2[3] += tothe4th(detail_lost);

            if (error_map) |emap| {
                const artifact_f: f32 = @floatCast(artifact);
                const detail_lost_f: f32 = @floatCast(detail_lost);
                const weight1: f32 = @floatCast(getWeight(@intCast(plane), @intCast(scale), 1, 0));
                const weight2: f32 = @floatCast(getWeight(@intCast(plane), @intCast(scale), 1, 1));
                const weight3: f32 = @floatCast(getWeight(@intCast(plane), @intCast(scale), 2, 0));
                const weight4: f32 = @floatCast(getWeight(@intCast(plane), @intCast(scale), 2, 1));
                emap[row + x] += weight1 * @abs(artifact_f);
                emap[row + x] += weight2 * @abs(artifact_f);
                emap[row + x] += weight3 * @abs(detail_lost_f);
                emap[row + x] += weight4 * @abs(detail_lost_f);
            }
        }
    }
    sums.* = sum2;
}

inline fn score(plane_avg_ssim: [6][6]f64, plane_avg_edge: [6][12]f64) f64 {
    var ssim_accum: f64 = 0.0;
    var idx: usize = 0;

    for (0..3) |plane| {
        for (0..6) |scale| {
            for (0..2) |n| {
                ssim_accum = @mulAdd(f64, weight[idx], @abs(plane_avg_ssim[scale][plane * 2 + n]), ssim_accum);
                idx += 1;
                ssim_accum = @mulAdd(f64, weight[idx], @abs(plane_avg_edge[scale][plane * 4 + n]), ssim_accum);
                idx += 1;
                ssim_accum = @mulAdd(f64, weight[idx], @abs(plane_avg_edge[scale][plane * 4 + n + 2]), ssim_accum);
                idx += 1;
            }
        }
    }

    ssim_accum *= 0.9562382616834844;
    ssim_accum = (6.248496625763138e-5 * ssim_accum * ssim_accum) * ssim_accum +
        2.326765642916932 * ssim_accum -
        0.020884521182843837 * ssim_accum * ssim_accum;

    if (ssim_accum > 0.0) {
        ssim_accum = math.pow(f64, ssim_accum, 0.6276336467831387) * -10.0 + 100.0;
    } else {
        ssim_accum = 100.0;
    }
    return ssim_accum;
}

/// Splits 16 consecutive samples into the 8 even-indexed and the 8 odd-indexed ones.
inline fn deinterleave(lo: F32x8, hi: F32x8) [2]F32x8 {
    const even = [VEC_LEN]i32{ 0, 2, 4, 6, ~@as(i32, 0), ~@as(i32, 2), ~@as(i32, 4), ~@as(i32, 6) };
    const odd = [VEC_LEN]i32{ 1, 3, 5, 7, ~@as(i32, 1), ~@as(i32, 3), ~@as(i32, 5), ~@as(i32, 7) };
    return .{ @shuffle(f32, lo, hi, even), @shuffle(f32, lo, hi, odd) };
}

test deinterleave {
    const lo: F32x8 = .{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const hi: F32x8 = .{ 8, 9, 10, 11, 12, 13, 14, 15 };
    const parts = deinterleave(lo, hi);
    try std.testing.expectEqual([VEC_LEN]f32{ 0, 2, 4, 6, 8, 10, 12, 14 }, @as([VEC_LEN]f32, parts[0]));
    try std.testing.expectEqual([VEC_LEN]f32{ 1, 3, 5, 7, 9, 11, 13, 15 }, @as([VEC_LEN]f32, parts[1]));
}

/// Writes output rows oy0..oy1 of the 2x box downscale of an `in_w` x `in_h` image.
/// `src` starts at image row `src_row0`. `dst` may be the same planes as `src`
/// when `src_row0` is 0: every output row lands behind the rows it is read from.
inline fn downscaleRows(src: [3][]const f32, src_row0: u32, src_stride: u32, in_w: u32, in_h: u32, dst: [3][]f32, dst_stride: u32, oy0: u32, oy1: u32) void {
    const out_w = (in_w + 1) / 2;
    const normalize: f32 = 0.25;

    for (0..3) |plane| {
        const srcp = src[plane];
        var oy = oy0;
        while (oy < oy1) : (oy += 1) {
            const dstp = dst[plane][@as(usize, oy) * dst_stride ..];
            var ox: u32 = 0;

            // 8 outputs at a time while all 16 source columns exist; same
            // addition order as the scalar loop below. Each block is read in
            // full before it is written, which keeps the in-place case valid.
            const row0 = srcp[@as(usize, @min(oy * 2, in_h - 1) - src_row0) * src_stride ..];
            const row1 = srcp[@as(usize, @min(oy * 2 + 1, in_h - 1) - src_row0) * src_stride ..];
            while (@as(usize, ox) * 2 + 2 * VEC_LEN <= in_w) : (ox += VEC_LEN) {
                const x: usize = @as(usize, ox) * 2;
                const top = deinterleave(loadF32x8(row0, x), loadF32x8(row0, x + VEC_LEN));
                const bottom = deinterleave(loadF32x8(row1, x), loadF32x8(row1, x + VEC_LEN));
                storeF32x8(dstp, ox, (((top[0] + top[1]) + bottom[0]) + bottom[1]) * splat(normalize));
            }

            while (ox < out_w) : (ox += 1) {
                var sum: f32 = 0.0;
                inline for (0..2) |iy| {
                    const y: usize = @min(oy * 2 + iy, in_h - 1) - src_row0;
                    inline for (0..2) |ix| {
                        const x: usize = @min(ox * 2 + ix, in_w - 1);
                        sum += srcp[y * src_stride + x];
                    }
                }
                dstp[ox] = sum * normalize;
            }
        }
    }
}

/// Splits image rows `first..end` into runs that are contiguous in a ring of `ring_rows` rows.
const RingRuns = struct {
    row: u32,
    end: u32,
    ring_rows: u32,

    const Run = struct { row: u32, slot: u32, len: u32 };

    inline fn next(self: *RingRuns) ?Run {
        if (self.row >= self.end) return null;
        const slot = self.row % self.ring_rows;
        const run: Run = .{ .row = self.row, .slot = slot, .len = @min(self.end - self.row, self.ring_rows - slot) };
        self.row += run.len;
        return run;
    }
};

inline fn ringRuns(first: u32, end: u32, ring_rows: u32) RingRuns {
    return .{ .row = first, .end = end, .ring_rows = ring_rows };
}

test RingRuns {
    var runs = ringRuns(6, 13, 5);
    try std.testing.expectEqual(RingRuns.Run{ .row = 6, .slot = 1, .len = 4 }, runs.next().?);
    try std.testing.expectEqual(RingRuns.Run{ .row = 10, .slot = 0, .len = 3 }, runs.next().?);
    try std.testing.expectEqual(null, runs.next());
}

inline fn rowsFrom(comptime T: type, planes: [3]T, offset: usize) [3]T {
    return .{ planes[0][offset..], planes[1][offset..], planes[2][offset..] };
}

/// Scores `distorted` against `reference` (interleaved 8-bit sRGB).
///
/// Each scale is walked top to bottom in strips of rows. For every strip the
/// rows it needs are produced on demand: linear RGB (from the bytes at scale 0,
/// from the pyramid below that), then XYB into a ring of recent rows, then the
/// next scale's rows by downscaling. Products, blurs and the maps live in
/// strip-sized buffers. Nothing full-size is touched at scale 0, which keeps
/// the work in cache and lets threads scale.
///
/// Only scales `first_scale..end_scale` are scored; their averages are written
/// to the matching rows of `plane_avg_ssim` and `plane_avg_edge`. Scales are
/// independent once their input rows exist, so two calls with disjoint ranges
/// can run on two threads, each with its own workspace. `first_scale` must be
/// 0 or 1. The error map needs every scale: `with_error_map` requires 0..6.
fn processScales(
    ws: *Workspace,
    reference: []const u8,
    distorted: []const u8,
    w: u32,
    h: u32,
    channels: u32,
    first_scale: u32,
    end_scale: u32,
    with_error_map: bool,
    plane_avg_ssim: *[6][6]f64,
    plane_avg_edge: *[6][12]f64,
) void {
    std.debug.assert(first_scale <= 1 and first_scale < end_scale and end_scale <= 6);
    std.debug.assert(!with_error_map or (first_scale == 0 and end_scale == 6));
    const stride = w;
    const wh: usize = @as(usize, stride) * h;
    const scratch = ws.scratch;
    const bufs = StripBuffers.carve(ws.strip, w);
    const inputs = [2][]const u8{ reference, distorted };

    const pyr_len = Workspace.pyramidPlaneLen(w, h);
    var pyr: [2][3][]f32 = undefined;
    for (0..2) |img| {
        for (0..3) |p| pyr[img][p] = ws.pyramid[(img * 3 + p) * pyr_len ..][0..pyr_len];
    }

    var error_accum: []f32 = undefined;
    var error_scale: []f32 = undefined;
    if (with_error_map) {
        error_accum = ws.err[0..wh];
        error_scale = ws.err[wh..][0..wh];
    }

    if (first_scale == 1) {
        // scale 0 is scored elsewhere: build scale 1 straight from the bytes
        const rows_per_pass = @max(2, stripRows(stride, h) & ~@as(u32, 1));
        var row: u32 = 0;
        while (row < h) : (row += rows_per_pass) {
            const end = @min(h, row + rows_per_pass);
            for (0..2) |img| {
                const byte_off = @as(usize, row) * w * channels;
                scl.sRGBInterleavedToPlanarLinear(inputs[img][byte_off..], bufs.lin[img], w, end - row, channels);
                downscaleRows(bufs.lin[img], row, stride, w, h, pyr[img], @divTrunc((stride + 1), 2), row / 2, (end + 1) / 2);
            }
        }
    }

    var stride2 = stride;
    var w2 = w;
    var h2 = h;

    var scale: u32 = 0;
    while (scale < end_scale) : (scale += 1) {
        if (scale > 0) {
            // these rows were produced while the previous scale was processed
            stride2 = @divTrunc((stride2 + 1), 2);
            w2 = @divTrunc((w2 + 1), 2);
            h2 = @divTrunc((h2 + 1), 2);
        }
        if (scale < first_scale) continue;
        const next_stride = @divTrunc((stride2 + 1), 2);

        if (with_error_map) {
            const current_wh = stride2 * h2;
            @memset(error_scale[0..current_wh], 0.0);
        }

        const strip_rows = stripRows(stride2, h2);
        const strip_len: usize = @as(usize, strip_rows) * stride2;
        const tmpp3 = bufs.prod[0 .. strip_len + 2 * RADIUS * @as(usize, stride2)];
        const tmpps11 = bufs.blurred[0][0..strip_len];
        const tmpps22 = bufs.blurred[1][0..strip_len];
        const tmpps12 = bufs.blurred[2][0..strip_len];
        const tmppmu1 = bufs.blurred[3][0..strip_len];
        const tmppmu2 = bufs.blurred[4][0..strip_len];

        // sums run over the whole plane, in row order, across strips
        var ssim_sums: [3][2]f64 = std.mem.zeroes([3][2]f64);
        var edge_sums: [3][4]f64 = std.mem.zeroes([3][4]f64);

        // XYB rows live in a ring: image row r is in slot r % ring_rows.
        // Rows 0..xyb_rows have been produced; a strip needs at most ring_rows of them.
        const ring_rows = strip_rows + WIN_EXTRA_ROWS;
        var xyb_rows: u32 = 0;

        var y0: u32 = 0;
        while (y0 < h2) : (y0 += strip_rows) {
            const y1 = @min(h2, y0 + strip_rows);
            // rows the blur reads for this strip
            const halo0 = y0 -| RADIUS;
            const halo1 = @min(h2, y1 + RADIUS);

            // produce rows up to the lower halo, rounded up to an even row so the
            // downscale always has both of its source rows
            const ready = if (halo1 == h2) h2 else @min(h2, (halo1 + 1) & ~@as(u32, 1));
            if (ready > xyb_rows) {
                for (0..2) |img| {
                    var lin: [3][]const f32 = undefined;
                    var lin_row0: u32 = 0;
                    if (scale == 0) {
                        const byte_off = @as(usize, xyb_rows) * w * channels;
                        scl.sRGBInterleavedToPlanarLinear(inputs[img][byte_off..], bufs.lin[img], w, ready - xyb_rows, channels);
                        lin = bufs.lin[img];
                        lin_row0 = xyb_rows;
                    } else {
                        lin = pyr[img];
                    }
                    var runs = ringRuns(xyb_rows, ready, ring_rows);
                    while (runs.next()) |run| {
                        const lin_off: usize = @as(usize, run.row - lin_row0) * stride2;
                        const ring_off: usize = @as(usize, run.slot) * stride2;
                        toXYB(rowsFrom([]const f32, lin, lin_off), rowsFrom([]f32, bufs.win[img], ring_off), stride2, w2, run.len);
                    }
                    // at scale 0 this fills the pyramid; below that it shrinks it in place
                    if (scale + 1 < end_scale)
                        downscaleRows(lin, lin_row0, stride2, w2, h2, pyr[img], next_stride, xyb_rows / 2, (ready + 1) / 2);
                }
                xyb_rows = ready;
            }

            const prod: RowSource = .{ .data = tmpp3, .stride = stride2, .row0 = halo0 };

            for (0..3) |plane| {
                const ssim_on = activeWeight(@intCast(plane), @intCast(scale), 0);
                const edge_on = activeWeight(@intCast(plane), @intCast(scale), 1) or
                    activeWeight(@intCast(plane), @intCast(scale), 2);
                const im1 = bufs.win[0][plane];
                const im2 = bufs.win[1][plane];
                const ring1: RowSource = .{ .data = im1, .stride = stride2, .ring_rows = ring_rows };
                const ring2: RowSource = .{ .data = im2, .stride = stride2, .ring_rows = ring_rows };

                if (ssim_on) {
                    inline for (.{ .{ im1, im1, tmpps11 }, .{ im2, im2, tmpps22 }, .{ im1, im2, tmpps12 } }) |job| {
                        var runs = ringRuns(halo0, halo1, ring_rows);
                        while (runs.next()) |run| {
                            const ring_off: usize = @as(usize, run.slot) * stride2;
                            const prod_off: usize = @as(usize, run.row - halo0) * stride2;
                            multiply(job[0][ring_off..], job[1][ring_off..], tmpp3[prod_off..], stride2, w2, run.len);
                        }
                        blurRows(prod, job[2], stride2, w2, h2, y0, y1, scratch);
                    }
                }

                if (ssim_on or edge_on) {
                    blurRows(ring1, tmppmu1, stride2, w2, h2, y0, y1, scratch);
                    blurRows(ring2, tmppmu2, stride2, w2, h2, y0, y1, scratch);
                }

                if (ssim_on)
                    ssimMap(
                        tmpps11,
                        tmpps22,
                        tmpps12,
                        tmppmu1,
                        tmppmu2,
                        stride2,
                        w2,
                        y1 - y0,
                        @intCast(plane),
                        &ssim_sums[plane],
                        if (with_error_map) error_scale[@as(usize, y0) * stride2 ..] else null,
                        scale,
                    );

                if (edge_on) {
                    var runs = ringRuns(y0, y1, ring_rows);
                    while (runs.next()) |run| {
                        const ring_off: usize = @as(usize, run.slot) * stride2;
                        const strip_off: usize = @as(usize, run.row - y0) * stride2;
                        edgeMap(
                            im1[ring_off..],
                            im2[ring_off..],
                            tmppmu1[strip_off..],
                            tmppmu2[strip_off..],
                            stride2,
                            w2,
                            run.len,
                            @intCast(plane),
                            &edge_sums[plane],
                            if (with_error_map) error_scale[@as(usize, run.row) * stride2 ..] else null,
                            @intCast(scale),
                        );
                    }
                }
            }
        }

        const one_per_pixels: f64 = 1.0 / @as(f64, @floatFromInt(w2 * h2));
        for (0..3) |plane| {
            plane_avg_ssim[scale][plane * 2] = one_per_pixels * ssim_sums[plane][0];
            plane_avg_ssim[scale][plane * 2 + 1] = @sqrt(@sqrt(one_per_pixels * ssim_sums[plane][1]));
            inline for (0..2) |n| {
                plane_avg_edge[scale][plane * 4 + n * 2] = one_per_pixels * edge_sums[plane][n * 2];
                plane_avg_edge[scale][plane * 4 + n * 2 + 1] = @sqrt(@sqrt(one_per_pixels * edge_sums[plane][n * 2 + 1]));
            }
        }

        if (with_error_map) {
            if (scale == 0)
                @memcpy(error_accum, error_scale)
            else if (scale < 3)
                err_map.upscaleAndAccumulate(error_scale, error_accum, stride2, w2, h2, stride, w, h);
        }
    }

}

fn process(
    ws: *Workspace,
    reference: []const u8,
    distorted: []const u8,
    w: u32,
    h: u32,
    channels: u32,
    error_map: ?[]u32,
) f64 {
    var plane_avg_ssim: [6][6]f64 = std.mem.zeroes([6][6]f64);
    var plane_avg_edge: [6][12]f64 = std.mem.zeroes([6][12]f64);
    processScales(ws, reference, distorted, w, h, channels, 0, 6, error_map != null, &plane_avg_ssim, &plane_avg_edge);

    if (error_map) |emap|
        err_map.generateErrorMap(ws.err[0 .. @as(usize, w) * h], emap, w, w, h);

    return score(plane_avg_ssim, plane_avg_edge);
}
