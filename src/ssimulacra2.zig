const std = @import("std");
const builtin = @import("builtin");
const math = std.math;
const scl = @import("linearlight.zig");
const err_map = @import("err_map.zig");

// SSIMULACRA2 Metric Implementation

pub const Ssimu2Error = error{
    InvalidChannelCount,
    OutOfMemory,
};

pub const Yuv420Frame = struct {
    y: []const u8,
    u: []const u8,
    v: []const u8,
    full_range: bool,
};

const K_SIZE = 9;
const RADIUS = 4;
const ACTIVE_SCALES = 5; // scale 5 has no active weights (> 0.01)
const VEC_LEN = 8;
const F32x8 = @Vector(VEC_LEN, f32);
const F16x8 = @Vector(VEC_LEN, f16);
const U32x8 = @Vector(VEC_LEN, u32);
const U8x32 = @Vector(32, u8);
const U8x8 = @Vector(8, u8);
const U8x4 = @Vector(4, u8);

/// Store the scale 1..4 linear-RGB pyramid in f16 whenever hardware f16<->f32
/// conversion is available (x86_64 F16C or AArch64 FP16). SRGB_LUT is already
/// f16-rounded, so this halves pyramid memory, L3 traffic, and page faults.
const has_fast_f16 = (builtin.target.cpu.arch == .x86_64 and std.Target.x86.featureSetHas(builtin.target.cpu.features, .f16c)) or
    (builtin.target.cpu.arch == .aarch64 and std.Target.aarch64.featureSetHas(builtin.target.cpu.features, .fp_armv8));
const PyrT = if (has_fast_f16) f16 else f32;

/// Width of each horizontal cache tile. Must be even and a multiple of 16.
/// `4 * K_SIZE * TILE_W * 4 = 18 KiB`, keeping all of `TileState` (~29 KiB) inside a 32 KiB L1d cache.
const TILE_W = 128;
const PAD_STRIDE = 144; // >= TILE_W + 2 * RADIUS, padded to multiple of 16
const BAND_H = 64;
const BAND_ROWS_MAX = BAND_H + 2 * RADIUS;
const MAX_THREADS = 64;

/// L1d-resident per-tile working state (~27.8 KiB, fits cleanly inside 32 KiB L1d).
const TileState = struct {
    /// Horizontally blurred 9-row ring: [0]=im1, [1]=im2, [2]=0.5*(im1^2+im2^2), [3]=im1*im2
    hblur: [4][K_SIZE][TILE_W]f32 align(32),
    /// Padded scale-0 Y rows (RADIUS + 1 rows deep): serves as both blurH input and edgeMap raw ring with zero memcpy
    raw_ring: [2][RADIUS + 1][PAD_STRIDE]f32 align(32),
    /// Single padded row for blurH of quadratic terms: [0]=0.5*(im1^2+im2^2), [1]=im1*im2
    quad_pad: [2][PAD_STRIDE]f32 align(32),
    /// Temporary single-row linear RGB for spill-free scale-0 Y + 2x2 downscale
    lin: [3][TILE_W]f32 align(32),
    /// Horizontal pair sums of even rows at scale 0 for fused 2x2 downscaling into pyramid
    even_half: [2][3][TILE_W / 2]f32 align(32),
};

pub const Workspace = struct {
    allocator: std.mem.Allocator,
    width: u32,
    height: u32,
    /// linear RGB of both images from scale 1 down: six half-size planes (f16 when fast)
    pyramid: []align(32) PyrT,
    /// XYB tile band buffer for scales 1..4: 6 * BAND_ROWS_MAX * PAD_STRIDE
    xyb_band: []align(32) f32,
    /// L1d-resident tile working state (32-byte aligned)
    tile: []align(32) TileState,
    /// error_scale ((W/2)*(H/2)), allocated lazily when error_map != null; error_accum aliases error_map in-place
    err: []align(32) f32,

    pub fn init(allocator: std.mem.Allocator, width: u32, height: u32) !Workspace {
        var ws: Workspace = .{
            .allocator = allocator,
            .width = 0,
            .height = 0,
            .pyramid = &.{},
            .xyb_band = &.{},
            .tile = &.{},
            .err = &.{},
        };
        try ws.ensureCapacity(width, height);
        return ws;
    }

    pub fn deinit(self: *Workspace) void {
        self.free();
        self.* = undefined;
    }

    fn free(self: *Workspace) void {
        if (self.pyramid.len > 0) self.allocator.free(self.pyramid);
        if (self.xyb_band.len > 0) self.allocator.free(self.xyb_band);
        if (self.tile.len > 0) self.allocator.free(self.tile);
        if (self.err.len > 0) self.allocator.free(self.err);
        self.pyramid = &.{};
        self.xyb_band = &.{};
        self.tile = &.{};
        self.err = &.{};
        self.width = 0;
        self.height = 0;
    }

    fn pyramidPlaneLen(width: u32, height: u32) usize {
        return @as(usize, (width + 1) / 2) * @as(usize, (height + 1) / 2);
    }

    pub fn ensureCapacity(self: *Workspace, width: u32, height: u32) !void {
        if (self.width == width and self.height == height and self.tile.len > 0) return;
        self.free();
        errdefer self.free();

        self.pyramid = try self.allocator.alignedAlloc(PyrT, .fromByteUnits(32), 6 * pyramidPlaneLen(width, height));
        self.xyb_band = try self.allocator.alignedAlloc(f32, .fromByteUnits(32), 6 * BAND_ROWS_MAX * PAD_STRIDE);
        self.tile = try self.allocator.alignedAlloc(TileState, .fromByteUnits(32), 1);

        self.width = width;
        self.height = height;
    }

    fn ensureErrorPlanes(self: *Workspace) !void {
        if (self.err.len > 0) return;
        self.err = try self.allocator.alignedAlloc(f32, .fromByteUnits(32), pyramidPlaneLen(self.width, self.height));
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

    return process(workspace, .{ .rgb = .{ reference, distorted } }, width, height, channels, error_map);
}

/// Scores two 8-bit YUV420 BT.709 frames directly without materializing full RGB buffers.
pub fn computeSsimu2Yuv420WithWorkspace(
    workspace: *Workspace,
    reference: Yuv420Frame,
    distorted: Yuv420Frame,
    width: u32,
    height: u32,
) Ssimu2Error!f64 {
    const pixels = @as(usize, width) * @as(usize, height);
    const cw = @as(usize, (width + 1) / 2);
    const ch = @as(usize, (height + 1) / 2);
    const c_pixels = cw * ch;

    std.debug.assert(reference.y.len >= pixels and distorted.y.len >= pixels);
    std.debug.assert(reference.u.len >= c_pixels and reference.v.len >= c_pixels);
    std.debug.assert(distorted.u.len >= c_pixels and distorted.v.len >= c_pixels);

    try workspace.ensureCapacity(width, height);
    return process(workspace, .{ .yuv420 = .{ reference, distorted } }, width, height, 3, null);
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

/// Images smaller than this are scored on one thread: starting threads costs more than it saves.
const PARALLEL_MIN_PIXELS = 256 * 256;

/// Scores `distorted` against `reference` using up to `max_threads` worker threads
/// split across horizontal row bands of scales 0, 1, and 2 (and error-map generation).
pub fn computeSsimu2Threaded(
    allocator: std.mem.Allocator,
    reference: []const u8,
    distorted: []const u8,
    width: u32,
    height: u32,
    channels: u32,
    error_map: ?[]u32,
    max_threads: usize,
) Ssimu2Error!f64 {
    if (channels != 3 and channels != 4) return Ssimu2Error.InvalidChannelCount;
    const pixels = @as(usize, width) * @as(usize, height);
    std.debug.assert(reference.len >= pixels * channels);
    std.debug.assert(distorted.len >= pixels * channels);

    const min_rows_per_thread: usize = 64;
    const max_by_height = @max(@as(usize, 1), @as(usize, height) / min_rows_per_thread);
    const req_threads = if (pixels < PARALLEL_MIN_PIXELS or max_threads <= 1)
        1
    else
        @min(@min(max_threads, max_by_height), MAX_THREADS);

    if (req_threads <= 1) {
        return computeSsimu2(allocator, reference, distorted, width, height, channels, error_map);
    }

    const with_err = error_map != null;
    const pyr1_len = Workspace.pyramidPlaneLen(width, height);
    const w1 = (width + 1) / 2;
    const h1 = (height + 1) / 2;
    const pyr2_len = Workspace.pyramidPlaneLen(w1, h1);

    const pyr1_buf = try allocator.alignedAlloc(PyrT, .fromByteUnits(32), 6 * pyr1_len);
    defer allocator.free(pyr1_buf);
    const pyr2_buf = try allocator.alignedAlloc(PyrT, .fromByteUnits(32), 6 * pyr2_len);
    defer allocator.free(pyr2_buf);

    // Scales 1-2 only use X and Y (4 planes); thread 0 also runs scales 3-4 (6 planes).
    const band_plane_len: usize = BAND_ROWS_MAX * PAD_STRIDE;
    const xyb_t0_len: usize = 6 * band_plane_len;
    const xyb_worker_len: usize = 4 * band_plane_len;
    const xyb_total = xyb_t0_len + (req_threads - 1) * xyb_worker_len;
    const xyb_all = try allocator.alignedAlloc(f32, .fromByteUnits(32), xyb_total);
    defer allocator.free(xyb_all);

    const tiles = try allocator.alignedAlloc(TileState, .fromByteUnits(32), req_threads);
    defer allocator.free(tiles);

    var err_buf: []align(32) f32 = &.{};
    defer if (err_buf.len > 0) allocator.free(err_buf);
    if (with_err) {
        err_buf = try allocator.alignedAlloc(f32, .fromByteUnits(32), pyr1_len);
    }

    var pyr1: [2][3][]PyrT = undefined;
    var pyr2: [2][3][]PyrT = undefined;
    for (0..2) |img| {
        for (0..3) |p| {
            pyr1[img][p] = pyr1_buf[(img * 3 + p) * pyr1_len ..][0..pyr1_len];
            pyr2[img][p] = pyr2_buf[(img * 3 + p) * pyr2_len ..][0..pyr2_len];
        }
    }

    // Alias caller's error_map (W*H u32s) in-place as error_accum (W*H f32s) to save 33 MB + page faults at 4K.
    const error_accum: []f32 = if (error_map) |emap|
        std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(emap[0..pixels]))
    else
        &[_]f32{};
    const error_scale: []f32 = if (with_err) err_buf[0..pyr1_len] else &[_]f32{};

    const ThreadSums = struct {
        ssim: [3][3][2]f64 = std.mem.zeroes([3][3][2]f64), // [scale 0..2][plane 0..2][norm 0..1]
        edge: [3][3][4]f64 = std.mem.zeroes([3][3][4]f64),
    };

    const Shared = struct {
        inputs: [2][]const u8,
        w: u32,
        h: u32,
        channels: u32,
        with_err: bool,
        pyr1: [2][3][]PyrT,
        pyr2: [2][3][]PyrT,
        xyb_all: []f32,
        xyb_t0_len: usize,
        xyb_worker_len: usize,
        tiles: []align(32) TileState,
        error_accum: []f32,
        error_scale: []f32,
        error_map: ?[]u32,
        sums: [MAX_THREADS]ThreadSums = @splat(.{}),
        actual_threads: std.atomic.Value(u32) = .init(0),
        next_s0: std.atomic.Value(u32) = .init(0),
        next_s1: std.atomic.Value(u32) = .init(0),
        next_err1: std.atomic.Value(u32) = .init(0),
        next_s2: std.atomic.Value(u32) = .init(0),
        next_err2: std.atomic.Value(u32) = .init(0),
        barrier: Barrier = .{ .total = 1 },

        fn runWorker(self: *@This(), tid: usize) void {
            // Wait until main finishes spawning and publishes actual_threads
            while (self.actual_threads.load(.acquire) == 0) {
                std.atomic.spinLoopHint();
            }

            const tile = &self.tiles[tid];
            const xyb_slice = if (tid == 0)
                self.xyb_all[0..self.xyb_t0_len]
            else
                self.xyb_all[self.xyb_t0_len + (tid - 1) * self.xyb_worker_len ..][0..self.xyb_worker_len];
            const src_in: Scale0Input = .{ .rgb = self.inputs };

            // --- Phase 1: Scale 0 + build Scale 1 pyr (dynamic even-aligned 64-row bands) ---
            const S0_CHUNK: u32 = 64;
            while (true) {
                const y0 = self.next_s0.fetchAdd(S0_CHUNK, .monotonic);
                if (y0 >= self.h) break;
                const y1 = @min(self.h, y0 + S0_CHUNK);
                if (self.with_err) {
                    if (self.channels == 3) {
                        processScale0Band(3, true, true, tile, src_in, self.pyr1, self.w, self.h, y0, y1, &self.sums[tid].ssim[0][1], &self.sums[tid].edge[0][1], self.error_accum);
                    } else {
                        processScale0Band(4, true, true, tile, src_in, self.pyr1, self.w, self.h, y0, y1, &self.sums[tid].ssim[0][1], &self.sums[tid].edge[0][1], self.error_accum);
                    }
                } else {
                    if (self.channels == 3) {
                        processScale0Band(3, true, false, tile, src_in, self.pyr1, self.w, self.h, y0, y1, &self.sums[tid].ssim[0][1], &self.sums[tid].edge[0][1], self.error_accum);
                    } else {
                        processScale0Band(4, true, false, tile, src_in, self.pyr1, self.w, self.h, y0, y1, &self.sums[tid].ssim[0][1], &self.sums[tid].edge[0][1], self.error_accum);
                    }
                }
            }
            self.barrier.wait();

            // --- Phase 2: Scale 1 + fused L2-warm build of Scale 2 pyr2 ---
            const sw1 = (self.w + 1) / 2;
            const sh1 = (self.h + 1) / 2;
            const sw2 = (sw1 + 1) / 2;
            const sh2 = (sh1 + 1) / 2;
            const S1_CHUNK: u32 = 64;
            while (true) {
                const y0 = self.next_s1.fetchAdd(S1_CHUNK, .monotonic);
                if (y0 >= sh1) break;
                const y1 = @min(sh1, y0 + S1_CHUNK);
                if (self.with_err) {
                    processScaleFromPyrBand(1, true, tile, xyb_slice, self.pyr1, sw1, sw1, sh1, y0, y1, &self.sums[tid].ssim[1], &self.sums[tid].edge[1], self.error_scale);
                } else {
                    processScaleFromPyrBand(1, false, tile, xyb_slice, self.pyr1, sw1, sw1, sh1, y0, y1, &self.sums[tid].ssim[1], &self.sums[tid].edge[1], self.error_scale);
                }
                const oy0 = y0 / 2;
                const oy1 = (y1 + 1) / 2;
                downscaleRowsRange(self.pyr1[0], sw1, sw1, sh1, self.pyr2[0], sw2, oy0, oy1);
                downscaleRowsRange(self.pyr1[1], sw1, sw1, sh1, self.pyr2[1], sw2, oy0, oy1);
            }
            self.barrier.wait();

            // --- Phase 2b (if error map): upscale scale 1 error into error_accum ---
            const ERR_CHUNK: u32 = 32; // 32 rows @ 4K = 480 KiB (< 512 KiB L2)
            if (self.with_err) {
                while (true) {
                    const y0 = self.next_err1.fetchAdd(ERR_CHUNK, .monotonic);
                    if (y0 >= self.h) break;
                    const y1 = @min(self.h, y0 + ERR_CHUNK);
                    err_map.upscaleAndAccumulateRows(self.error_scale, self.error_accum, sw1, sw1, sh1, self.w, self.w, self.h, y0, y1);
                }
                self.barrier.wait();
            }

            // --- Phase 3: Scale 2 in parallel ---
            const S2_CHUNK: u32 = 32;
            while (true) {
                const y0 = self.next_s2.fetchAdd(S2_CHUNK, .monotonic);
                if (y0 >= sh2) break;
                const y1 = @min(sh2, y0 + S2_CHUNK);
                if (self.with_err) {
                    processScaleFromPyrBand(2, true, tile, xyb_slice, self.pyr2, sw2, sw2, sh2, y0, y1, &self.sums[tid].ssim[2], &self.sums[tid].edge[2], self.error_scale);
                } else {
                    processScaleFromPyrBand(2, false, tile, xyb_slice, self.pyr2, sw2, sw2, sh2, y0, y1, &self.sums[tid].ssim[2], &self.sums[tid].edge[2], self.error_scale);
                }
            }
            if (self.with_err) {
                self.barrier.wait();
                // --- Phase 4: upscale scale 2 error + in-place Turbo RGBA error map in L2-resident bands ---
                while (true) {
                    const y0 = self.next_err2.fetchAdd(ERR_CHUNK, .monotonic);
                    if (y0 >= self.h) break;
                    const y1 = @min(self.h, y0 + ERR_CHUNK);
                    err_map.upscaleAndAccumulateRows(self.error_scale, self.error_accum, sw2, sw2, sh2, self.w, self.w, self.h, y0, y1);
                    err_map.generateErrorMapRowsInPlace(self.error_map.?, self.w, y0, y1);
                }
            }
        }
    };

    var shared: Shared = .{
        .inputs = .{ reference, distorted },
        .w = width,
        .h = height,
        .channels = channels,
        .with_err = with_err,
        .pyr1 = pyr1,
        .pyr2 = pyr2,
        .xyb_all = xyb_all,
        .xyb_t0_len = xyb_t0_len,
        .xyb_worker_len = xyb_worker_len,
        .tiles = tiles,
        .error_accum = error_accum,
        .error_scale = error_scale,
        .error_map = error_map,
    };

    var spawned_threads: [MAX_THREADS]std.Thread = undefined;
    var spawned: usize = 0;
    for (1..req_threads) |tid| {
        spawned_threads[spawned] = std.Thread.spawn(.{}, Shared.runWorker, .{ &shared, tid }) catch break;
        spawned += 1;
    }
    const actual: usize = spawned + 1;
    shared.barrier.total = @intCast(actual);
    shared.actual_threads.store(@intCast(actual), .release);

    // Main thread acts as worker 0
    shared.runWorker(0);

    // Join all workers before finishing tiny scales 3 & 4
    for (spawned_threads[0..spawned]) |t| t.join();

    var plane_avg_ssim: [6][6]f64 = std.mem.zeroes([6][6]f64);
    var plane_avg_edge: [6][12]f64 = std.mem.zeroes([6][12]f64);

    // Deterministically reduce thread sums for scales 0, 1, 2
    const dims = [3][2]u32{
        .{ width, height },
        .{ w1, h1 },
        .{ (w1 + 1) / 2, (h1 + 1) / 2 },
    };
    inline for (0..3) |s| {
        var ssim_tot: [3][2]f64 = std.mem.zeroes([3][2]f64);
        var edge_tot: [3][4]f64 = std.mem.zeroes([3][4]f64);
        for (0..actual) |tid| {
            for (0..3) |p| {
                inline for (0..2) |n| ssim_tot[p][n] += shared.sums[tid].ssim[s][p][n];
                inline for (0..4) |n| edge_tot[p][n] += shared.sums[tid].edge[s][p][n];
            }
        }
        finalizeScaleAverages(s, dims[s][0], dims[s][1], ssim_tot, edge_tot, &plane_avg_ssim, &plane_avg_edge);
    }

    // Finish tiny scales 3 and 4 on main thread (only 1.95% of pixels)
    var w2 = dims[2][0];
    var h2 = dims[2][1];
    var stride2 = w2;
    const xyb0 = xyb_all[0..xyb_t0_len];
    inline for (3..ACTIVE_SCALES) |scale| {
        const next_w = (w2 + 1) / 2;
        const next_h = (h2 + 1) / 2;
        downscaleRowsInPlace(pyr2[0], stride2, w2, h2, next_w);
        downscaleRowsInPlace(pyr2[1], stride2, w2, h2, next_w);
        w2 = next_w;
        h2 = next_h;
        stride2 = next_w;

        var ssim_sums: [3][2]f64 = std.mem.zeroes([3][2]f64);
        var edge_sums: [3][4]f64 = std.mem.zeroes([3][4]f64);
        processScaleFromPyrBand(scale, false, &tiles[0], xyb0, pyr2, stride2, w2, h2, 0, h2, &ssim_sums, &edge_sums, error_scale);
        finalizeScaleAverages(scale, w2, h2, ssim_sums, edge_sums, &plane_avg_ssim, &plane_avg_edge);
    }

    return score(plane_avg_ssim, plane_avg_edge);
}

/// Same result as `computeSsimu2`, using all available CPU threads across row bands. No error map.
pub fn computeSsimu2Parallel(
    allocator: std.mem.Allocator,
    reference: []const u8,
    distorted: []const u8,
    width: u32,
    height: u32,
    channels: u32,
) Ssimu2Error!f64 {
    const cpu_threads = std.Thread.getCpuCount() catch 2;
    return computeSsimu2Threaded(allocator, reference, distorted, width, height, channels, null, cpu_threads);
}

const Barrier = struct {
    total: u32,
    arrived: std.atomic.Value(u32) = .init(0),
    generation: std.atomic.Value(u32) = .init(0),

    fn wait(self: *Barrier) void {
        if (self.total <= 1) return;
        const gen = self.generation.load(.acquire);
        if (self.arrived.fetchAdd(1, .acq_rel) + 1 == self.total) {
            self.arrived.store(0, .monotonic);
            self.generation.store(gen +% 1, .release);
            if (comptime builtin.target.os.tag == .linux) {
                _ = std.os.linux.futex_3arg(
                    &self.generation.raw,
                    .{ .cmd = .WAKE, .private = true },
                    std.math.maxInt(i32),
                );
            }
        } else {
            var spins: u32 = 0;
            while (self.generation.load(.acquire) == gen) {
                if (spins < 256) {
                    std.atomic.spinLoopHint();
                    spins += 1;
                } else if (comptime builtin.target.os.tag == .linux) {
                    _ = std.os.linux.futex_4arg(
                        &self.generation.raw,
                        .{ .cmd = .WAIT, .private = true },
                        gen,
                        null,
                    );
                } else {
                    std.Thread.yield() catch {};
                }
            }
        }
    }
};

const Scale0Input = union(enum) {
    rgb: [2][]const u8,
    yuv420: [2]Yuv420Frame,
};

inline fn splat(v: f32) F32x8 {
    return @splat(v);
}

inline fn loadPtr8(ptr: [*]const f32) F32x8 {
    return @as(*align(1) const F32x8, @ptrCast(ptr)).*;
}

inline fn storePtr8(ptr: [*]f32, value: F32x8) void {
    @as(*align(1) F32x8, @ptrCast(ptr)).* = value;
}

inline fn loadPyr8(src: []const PyrT, index: usize) F32x8 {
    if (PyrT == f16) {
        const v16: F16x8 = @as(*align(1) const F16x8, @ptrCast(src.ptr + index)).*;
        return @floatCast(v16);
    } else {
        return @as(*align(1) const F32x8, @ptrCast(src.ptr + index)).*;
    }
}

inline fn storePyr8(dst: []PyrT, index: usize, value: F32x8) void {
    if (PyrT == f16) {
        @as(*align(1) F16x8, @ptrCast(dst.ptr + index)).* = @floatCast(value);
    } else {
        @as(*align(1) F32x8, @ptrCast(dst.ptr + index)).* = value;
    }
}

inline fn storeF32x8(dst: []f32, index: usize, value: F32x8) void {
    @as(*align(1) F32x8, @ptrCast(dst.ptr + index)).* = value;
}

/// Fast division in F32x8: uses hardware reciprocal + 1 Newton-Raphson step (~23-bit
/// precision) on AVX x86_64, falling back to exact `/` on other targets.
inline fn fastDiv(num: F32x8, den: F32x8) F32x8 {
    if (comptime builtin.zig_backend == .stage2_llvm and builtin.target.cpu.arch == .x86_64 and std.Target.x86.featureSetHas(builtin.target.cpu.features, .avx)) {
        const r = asm ("vrcpps %[x], %[r]"
            : [r] "=x" (-> F32x8),
            : [x] "x" (den),
        );
        const r_nr = r * @mulAdd(F32x8, -den, r, splat(2.0));
        return num * r_nr;
    } else {
        return num / den;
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

test convolve {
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

inline fn mirrorIdx(idx: i32, len: i32) u32 {
    if (len <= 1) return 0;
    var i = idx;
    while (i < 0 or i >= len) {
        if (i < 0) i = -i;
        if (i >= len) i = 2 * (len - 1) - i;
    }
    return @intCast(i);
}

inline fn blurHRow(src_center: [*]const f32, dst: [*]f32, tile_w: usize) void {
    var x: usize = 0;
    while (x < tile_w) : (x += VEC_LEN) {
        const p = src_center + x;
        var acc = splat(KERNEL[RADIUS]) * loadPtr8(p);
        inline for (0..RADIUS) |k| {
            const d = RADIUS - k;
            acc = @mulAdd(F32x8, splat(KERNEL[k]), loadPtr8(p - d) + loadPtr8(p + d), acc);
        }
        storePtr8(dst + x, acc);
    }
}

inline fn blurVChunk(rows: [K_SIZE][*]const f32, x: usize) F32x8 {
    var acc = splat(KERNEL[RADIUS]) * loadPtr8(rows[RADIUS] + x);
    inline for (0..RADIUS) |k| {
        acc = @mulAdd(F32x8, splat(KERNEL[k]), loadPtr8(rows[k] + x) + loadPtr8(rows[K_SIZE - 1 - k] + x), acc);
    }
    return acc;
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
    const idx = 36 * c + 6 * scale + 3 * norm + map;
    return weight[@intCast(idx)];
}

inline fn activeWeight(plane: i32, scale: i32, map: i32) bool {
    const w0 = @abs(getWeight(plane, scale, map, 0));
    const w1 = @abs(getWeight(plane, scale, map, 1));
    return @max(w0, w1) > 0.01;
}

const PlaneCfg = struct {
    ssim_on: bool,
    edge_on: bool,
    ssim_n0: bool,
    ssim_n1: bool,
    art_n0: bool,
    art_n1: bool,
    lost_n0: bool,
    lost_n1: bool,
    w_ssim: f32,
    w_art: f32,
    w_lost: f32,

    fn forScalePlane(comptime scale: u32, comptime plane: u32) PlaneCfg {
        const ssim_on = activeWeight(@intCast(plane), @intCast(scale), 0);
        const edge_on = activeWeight(@intCast(plane), @intCast(scale), 1) or
            activeWeight(@intCast(plane), @intCast(scale), 2);
        const ws0 = getWeight(@intCast(plane), @intCast(scale), 0, 0);
        const ws1 = getWeight(@intCast(plane), @intCast(scale), 0, 1);
        const wa0 = getWeight(@intCast(plane), @intCast(scale), 1, 0);
        const wa1 = getWeight(@intCast(plane), @intCast(scale), 1, 1);
        const wl0 = getWeight(@intCast(plane), @intCast(scale), 2, 0);
        const wl1 = getWeight(@intCast(plane), @intCast(scale), 2, 1);
        return .{
            .ssim_on = ssim_on,
            .edge_on = edge_on,
            .ssim_n0 = ssim_on and @abs(ws0) > 0.01,
            .ssim_n1 = ssim_on and @abs(ws1) > 0.01,
            .art_n0 = edge_on and @abs(wa0) > 0.01,
            .art_n1 = edge_on and @abs(wa1) > 0.01,
            .lost_n0 = edge_on and @abs(wl0) > 0.01,
            .lost_n1 = edge_on and @abs(wl1) > 0.01,
            .w_ssim = @floatCast(ws0 + ws1),
            .w_art = @floatCast(wa0 + wa1),
            .w_lost = @floatCast(wl0 + wl1),
        };
    }
};

const K_M02 = 0.078;
const K_M00 = 0.30;
const K_M01 = V10 - K_M02 - K_M00;
const K_M12 = 0.078;
const K_M10 = 0.23;
const K_M11 = V10 - K_M12 - K_M10;
const K_M20 = 0.24342269;
const K_M21 = 0.20476745;
const K_M22 = V10 - K_M20 - K_M21;

const OPSIN_ABSORBANCE_BIAS: f32 = K_D0;
const ABSORBANCE_BIAS: f32 = -K_D1;

const has_avx2_asm = builtin.zig_backend == .stage2_llvm and builtin.target.cpu.arch == .x86_64 and std.Target.x86.featureSetHas(builtin.target.cpu.features, .avx2);

const CBRT_EXP_LO: F32x8 = .{
    math.pow(f32, 2.0, -15.0 / 3.0),
    math.pow(f32, 2.0, -14.0 / 3.0),
    math.pow(f32, 2.0, -13.0 / 3.0),
    math.pow(f32, 2.0, -12.0 / 3.0),
    math.pow(f32, 2.0, -11.0 / 3.0),
    math.pow(f32, 2.0, -10.0 / 3.0),
    math.pow(f32, 2.0, -9.0 / 3.0),
    math.pow(f32, 2.0, -8.0 / 3.0),
};
const CBRT_EXP_HI: F32x8 = .{
    math.pow(f32, 2.0, -7.0 / 3.0),
    math.pow(f32, 2.0, -6.0 / 3.0),
    math.pow(f32, 2.0, -5.0 / 3.0),
    math.pow(f32, 2.0, -4.0 / 3.0),
    math.pow(f32, 2.0, -3.0 / 3.0),
    math.pow(f32, 2.0, -2.0 / 3.0),
    math.pow(f32, 2.0, -1.0 / 3.0),
    1.0,
};

inline fn vpermps(idx: U32x8, tbl: F32x8) F32x8 {
    return asm ("vpermps %[tbl], %[idx], %[res]"
        : [res] "=x" (-> F32x8),
        : [idx] "x" (idx),
          [tbl] "x" (tbl),
    );
}

/// Division-free SIMD cube root in f32 (max relative error 9.4e-6 on [2^-15, 2.0)):
/// uses 2-table AVX2 vpermps exponent reduction when AVX2 is available (falling back
/// to exact integer div-by-3 otherwise), plus a degree-4 minimax polynomial in m in [1, 2).
inline fn cbrtVec(x: F32x8) F32x8 {
    const bits: U32x8 = @bitCast(x);

    const scale: F32x8 = if (comptime has_avx2_asm) blk: {
        const eb = bits >> @splat(23);
        const lo = vpermps(eb, CBRT_EXP_LO);
        const hi = vpermps(eb, CBRT_EXP_HI);
        const is_hi = (eb & @as(U32x8, @splat(8))) != @as(U32x8, @splat(0));
        break :blk @select(f32, is_hi, hi, lo);
    } else blk: {
        const eb = (bits >> @splat(23)) +% @as(U32x8, @splat(2));
        const q = (eb *% @as(U32x8, @splat(21846))) >> @splat(16);
        const r = eb -% (q +% (q << @splat(1)));
        const s1 = @select(f32, r == @as(U32x8, @splat(1)), splat(1.2599210498948732), splat(1.0));
        const scale_rem = @select(f32, r == @as(U32x8, @splat(2)), splat(1.5874010519681994), s1);
        break :blk @bitCast(@as(U32x8, @bitCast(scale_rem)) +% ((q -% @as(U32x8, @splat(43))) << @splat(23)));
    };

    const m: F32x8 = @bitCast((bits & @as(U32x8, @splat(0x007FFFFF))) | @as(U32x8, @splat(0x3F800000)));
    const m2 = m * m;
    const p01 = @mulAdd(F32x8, splat(7.181113085e-01), m, splat(5.069964336e-01));
    const p23 = @mulAdd(F32x8, splat(8.607649709e-02), m, splat(-3.005730404e-01));
    const p24 = @mulAdd(F32x8, splat(-1.060184869e-02), m2, p23);
    return scale * @mulAdd(F32x8, p24, m2, p01);
}

test cbrtVec {
    var x: f32 = OPSIN_ABSORBANCE_BIAS;
    while (x < 1.01) : (x += 0.000137) {
        const got: [VEC_LEN]f32 = cbrtVec(@splat(x));
        const want = math.cbrt(x);
        try std.testing.expectApproxEqRel(want, got[0], 1.5e-5);
    }
}

/// Piecewise degree-4 Estrin minimax polynomial for sRGB in [0.0, 255.0] -> linear f32
/// (exact linear toe on [0..10], max error 9.5e-5 on [11..255]).
inline fn srgbFloat255ToLinear(xf: F32x8) F32x8 {
    const x2 = xf * xf;
    const p01 = @mulAdd(F32x8, splat(8.727693104e-05), xf, splat(1.326134685e-03));
    const p23 = @mulAdd(F32x8, splat(2.854371503e-08), xf, splat(9.101379173e-06));
    const p = @mulAdd(F32x8, @mulAdd(F32x8, splat(-2.099873158e-11), x2, p23), x2, p01);
    const lin_lo = xf * splat(1.0 / (255.0 * 12.92));
    return @select(f32, xf <= splat(10.31475), lin_lo, p);
}

inline fn loadRgbPoly8(comptime channels: u32, ptr: [*]const u8) [3]F32x8 {
    const raw: U8x32 = @as(*align(1) const U8x32, @ptrCast(ptr)).*;
    if (channels == 3) {
        const rb: U32x8 = @shuffle(u8, raw, undefined, [8]i32{ 0, 3, 6, 9, 12, 15, 18, 21 });
        const gb: U32x8 = @shuffle(u8, raw, undefined, [8]i32{ 1, 4, 7, 10, 13, 16, 19, 22 });
        const bb: U32x8 = @shuffle(u8, raw, undefined, [8]i32{ 2, 5, 8, 11, 14, 17, 20, 23 });
        return .{
            srgbFloat255ToLinear(@floatFromInt(rb)),
            srgbFloat255ToLinear(@floatFromInt(gb)),
            srgbFloat255ToLinear(@floatFromInt(bb)),
        };
    } else {
        const rb: U32x8 = @shuffle(u8, raw, undefined, [8]i32{ 0, 4, 8, 12, 16, 20, 24, 28 });
        const gb: U32x8 = @shuffle(u8, raw, undefined, [8]i32{ 1, 5, 9, 13, 17, 21, 25, 29 });
        const bb: U32x8 = @shuffle(u8, raw, undefined, [8]i32{ 2, 6, 10, 14, 18, 22, 26, 30 });
        return .{
            srgbFloat255ToLinear(@floatFromInt(rb)),
            srgbFloat255ToLinear(@floatFromInt(gb)),
            srgbFloat255ToLinear(@floatFromInt(bb)),
        };
    }
}

/// Linear RGB -> Y plane only (single cbrt of the average opsin luminance). Used at scale 0.
/// Since a0 = a_avg + d and a1 = a_avg - d with |d| <= 0.035, the first-order term cancels:
/// 0.5*(cbrt(a+d) + cbrt(a-d)) = cbrt(a) + O((d/a)^2).
inline fn yOnlyVec(r: F32x8, g: F32x8, b: F32x8) F32x8 {
    const b_term = @mulAdd(F32x8, splat(K_M02), b, splat(OPSIN_ABSORBANCE_BIAS));
    const a_avg = @mulAdd(F32x8, splat(0.265), r, @mulAdd(F32x8, splat(0.657), g, b_term));
    return cbrtVec(@max(a_avg, splat(OPSIN_ABSORBANCE_BIAS))) + splat(V001 + ABSORBANCE_BIAS);
}

/// Linear RGB -> X and Y planes only (2 cbrts, skips B). Used at scales 1 and 2.
inline fn xyVec(r: F32x8, g: F32x8, b: F32x8) [2]F32x8 {
    const b_term = @mulAdd(F32x8, splat(K_M02), b, splat(OPSIN_ABSORBANCE_BIAS));
    const a0 = @mulAdd(F32x8, splat(K_M00), r, @mulAdd(F32x8, splat(K_M01), g, b_term));
    const a1 = @mulAdd(F32x8, splat(K_M10), r, @mulAdd(F32x8, splat(K_M11), g, b_term));
    const m0 = cbrtVec(@max(a0, splat(OPSIN_ABSORBANCE_BIAS)));
    const m1 = cbrtVec(@max(a1, splat(OPSIN_ABSORBANCE_BIAS)));
    const x_out = @mulAdd(F32x8, splat(V05 * V140), m0 - m1, splat(V042));
    const y_out = @mulAdd(F32x8, splat(V05), m0 + m1, splat(V001 + ABSORBANCE_BIAS));
    return .{ x_out, y_out };
}

/// Linear RGB -> full X, Y, B planes (3 cbrts). Used at scales 3 and 4 only.
inline fn xybVec(r: F32x8, g: F32x8, b: F32x8) [3]F32x8 {
    const b_term = @mulAdd(F32x8, splat(K_M02), b, splat(OPSIN_ABSORBANCE_BIAS));
    const a0 = @mulAdd(F32x8, splat(K_M00), r, @mulAdd(F32x8, splat(K_M01), g, b_term));
    const a1 = @mulAdd(F32x8, splat(K_M10), r, @mulAdd(F32x8, splat(K_M11), g, b_term));
    const a2 = @mulAdd(F32x8, splat(K_M20), r, @mulAdd(F32x8, splat(K_M21), g, @mulAdd(F32x8, splat(K_M22), b, splat(OPSIN_ABSORBANCE_BIAS))));
    const m0 = cbrtVec(@max(a0, splat(OPSIN_ABSORBANCE_BIAS)));
    const m1 = cbrtVec(@max(a1, splat(OPSIN_ABSORBANCE_BIAS)));
    const m2 = cbrtVec(@max(a2, splat(OPSIN_ABSORBANCE_BIAS)));
    const x_out = @mulAdd(F32x8, splat(V05 * V140), m0 - m1, splat(V042));
    const y_half = splat(V05) * (m0 + m1);
    const y_out = y_half + splat(V001 + ABSORBANCE_BIAS);
    const b_out = (m2 - y_half) + splat(V055);
    return .{ x_out, y_out, b_out };
}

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

inline fn downscaleRowsRange(src: [3][]const PyrT, src_stride: u32, in_w: u32, in_h: u32, dst: [3][]PyrT, dst_stride: u32, oy0: u32, oy1: u32) void {
    const out_w = (in_w + 1) / 2;
    const normalize: f32 = 0.25;

    for (0..3) |plane| {
        const srcp = src[plane];
        var oy = oy0;
        while (oy < oy1) : (oy += 1) {
            const dstp = dst[plane][@as(usize, oy) * dst_stride ..];
            const row0 = srcp[@as(usize, @min(oy * 2, in_h - 1)) * src_stride ..];
            const row1 = srcp[@as(usize, @min(oy * 2 + 1, in_h - 1)) * src_stride ..];
            var ox: u32 = 0;

            while (@as(usize, ox) * 2 + 2 * VEC_LEN <= in_w) : (ox += VEC_LEN) {
                const x: usize = @as(usize, ox) * 2;
                const top = deinterleave(loadPyr8(row0, x), loadPyr8(row0, x + VEC_LEN));
                const bottom = deinterleave(loadPyr8(row1, x), loadPyr8(row1, x + VEC_LEN));
                storePyr8(dstp, ox, ((top[0] + top[1]) + (bottom[0] + bottom[1])) * splat(normalize));
            }

            while (ox < out_w) : (ox += 1) {
                const x0: usize = @min(ox * 2, in_w - 1);
                const x1: usize = @min(ox * 2 + 1, in_w - 1);
                const s: f32 = ((@as(f32, @floatCast(row0[x0])) + @as(f32, @floatCast(row0[x1]))) +
                    (@as(f32, @floatCast(row1[x0])) + @as(f32, @floatCast(row1[x1])))) * normalize;
                dstp[ox] = @floatCast(s);
            }
        }
    }
}

inline fn downscaleRowsInPlace(planes: [3][]PyrT, src_stride: u32, in_w: u32, in_h: u32, dst_stride: u32) void {
    const out_h = (in_h + 1) / 2;
    downscaleRowsRange(.{ planes[0], planes[1], planes[2] }, src_stride, in_w, in_h, planes, dst_stride, 0, out_h);
}

/// Downscales `tile.lin[0..2]` for one scale-0 row into `tile.even_half` (even row) or `pyr` (odd/last row).
inline fn downscaleTileLinRow(
    tile: *TileState,
    pyr_img: [3][]PyrT,
    img_idx: usize,
    pyr_row_off: usize,
    tile_w: u32,
    is_odd_row: bool,
    is_last_even: bool,
) void {
    if (is_odd_row) {
        var dx: usize = 0;
        while (dx + 2 * VEC_LEN <= tile_w) : (dx += 2 * VEC_LEN) {
            const hx = dx / 2;
            inline for (0..3) |c| {
                const pair = deinterleave(loadPtr8(tile.lin[c][dx..].ptr), loadPtr8(tile.lin[c][dx + VEC_LEN ..].ptr));
                const prev = loadPtr8(tile.even_half[img_idx][c][hx..].ptr);
                storePyr8(pyr_img[c], pyr_row_off + hx, (prev + (pair[0] + pair[1])) * splat(0.25));
            }
        }
        if (dx < tile_w) {
            const out_pairs = (tile_w - dx + 1) / 2;
            const hx = dx / 2;
            for (0..out_pairs) |p| {
                const k0 = dx + p * 2;
                const k1 = @min(k0 + 1, tile_w - 1);
                inline for (0..3) |c| {
                    pyr_img[c][pyr_row_off + hx + p] = @floatCast((tile.even_half[img_idx][c][hx + p] + (tile.lin[c][k0] + tile.lin[c][k1])) * 0.25);
                }
            }
        }
    } else if (is_last_even) {
        var dx: usize = 0;
        while (dx + 2 * VEC_LEN <= tile_w) : (dx += 2 * VEC_LEN) {
            const hx = dx / 2;
            inline for (0..3) |c| {
                const pair = deinterleave(loadPtr8(tile.lin[c][dx..].ptr), loadPtr8(tile.lin[c][dx + VEC_LEN ..].ptr));
                storePyr8(pyr_img[c], pyr_row_off + hx, (pair[0] + pair[1]) * splat(0.5));
            }
        }
        if (dx < tile_w) {
            const out_pairs = (tile_w - dx + 1) / 2;
            const hx = dx / 2;
            for (0..out_pairs) |p| {
                const k0 = dx + p * 2;
                const k1 = @min(k0 + 1, tile_w - 1);
                inline for (0..3) |c| {
                    pyr_img[c][pyr_row_off + hx + p] = @floatCast((tile.lin[c][k0] + tile.lin[c][k1]) * 0.5);
                }
            }
        }
    } else {
        var dx: usize = 0;
        while (dx + 2 * VEC_LEN <= tile_w) : (dx += 2 * VEC_LEN) {
            const hx = dx / 2;
            inline for (0..3) |c| {
                const pair = deinterleave(loadPtr8(tile.lin[c][dx..].ptr), loadPtr8(tile.lin[c][dx + VEC_LEN ..].ptr));
                storePtr8(tile.even_half[img_idx][c][hx..].ptr, pair[0] + pair[1]);
            }
        }
        if (dx < tile_w) {
            const out_pairs = (tile_w - dx + 1) / 2;
            const hx = dx / 2;
            for (0..out_pairs) |p| {
                const k0 = dx + p * 2;
                const k1 = @min(k0 + 1, tile_w - 1);
                inline for (0..3) |c| {
                    tile.even_half[img_idx][c][hx + p] = tile.lin[c][k0] + tile.lin[c][k1];
                }
            }
        }
    }
}

fn produceScale0TileRowRgb(
    comptime channels: u32,
    comptime produce_pyr: bool,
    tile: *TileState,
    inputs: [2][]const u8,
    pyr: [2][3][]PyrT,
    pyr_stride: u32,
    w: u32,
    h: u32,
    r: u32,
    x0: u32,
    tile_w: u32,
    write_pyr: bool,
) void {
    const row_byte_off = @as(usize, r) * w * channels;
    const full_interior_halo = (x0 >= RADIUS) and (x0 + tile_w + RADIUS <= w);
    const iw: i32 = @intCast(w);
    const ix0: i32 = @intCast(x0);
    const is_odd_row = (r & 1) == 1;
    const is_last_even = (!is_odd_row) and (r + 1 == h);
    const pyr_row_off = @as(usize, r / 2) * pyr_stride + (x0 / 2);
    const need_lin = produce_pyr and write_pyr;
    const raw_slot = r % (RADIUS + 1);

    for (0..2) |img| {
        const row_ptr = inputs[img].ptr + row_byte_off;
        const dst_pad = &tile.raw_ring[img][raw_slot];
        const dst_center: [*]f32 = dst_pad[RADIUS..].ptr;
        const base_ptr = row_ptr + @as(usize, x0) * channels;
        const total_len = inputs[img].len;
        const base_off = row_byte_off + @as(usize, x0) * channels;

        if (need_lin) {
            var tx: usize = 0;
            while (tx + VEC_LEN <= tile_w and base_off + tx * channels + 32 <= total_len) : (tx += VEC_LEN) {
                const rgb = loadRgbPoly8(channels, base_ptr + tx * channels);
                storePtr8(tile.lin[0][tx..].ptr, rgb[0]);
                storePtr8(tile.lin[1][tx..].ptr, rgb[1]);
                storePtr8(tile.lin[2][tx..].ptr, rgb[2]);
            }
            while (tx < tile_w) : (tx += 1) {
                const off = tx * channels;
                tile.lin[0][tx] = scl.SRGB_LUT[base_ptr[off + 0]];
                tile.lin[1][tx] = scl.SRGB_LUT[base_ptr[off + 1]];
                tile.lin[2][tx] = scl.SRGB_LUT[base_ptr[off + 2]];
            }
            const vec_end = (tile_w + VEC_LEN - 1) & ~@as(usize, VEC_LEN - 1);
            for (tile_w..vec_end) |k| {
                tile.lin[0][k] = 0.0;
                tile.lin[1][k] = 0.0;
                tile.lin[2][k] = 0.0;
            }
            tx = 0;
            while (tx < tile_w) : (tx += VEC_LEN) {
                storePtr8(dst_center + tx, yOnlyVec(loadPtr8(tile.lin[0][tx..].ptr), loadPtr8(tile.lin[1][tx..].ptr), loadPtr8(tile.lin[2][tx..].ptr)));
            }
            downscaleTileLinRow(tile, pyr[img], img, pyr_row_off, tile_w, is_odd_row, is_last_even);
        } else {
            // Halo row or scale-0-only: compute Y directly without storing tile.lin
            var tx: usize = 0;
            while (tx + VEC_LEN <= tile_w and base_off + tx * channels + 32 <= total_len) : (tx += VEC_LEN) {
                const rgb = loadRgbPoly8(channels, base_ptr + tx * channels);
                storePtr8(dst_center + tx, yOnlyVec(rgb[0], rgb[1], rgb[2]));
            }
            if (tx < tile_w) {
                const rem = tile_w - tx;
                var rr: [VEC_LEN]f32 = @splat(0.0);
                var gg: [VEC_LEN]f32 = @splat(0.0);
                var bb: [VEC_LEN]f32 = @splat(0.0);
                var k: usize = 0;
                while (k < rem) : (k += 1) {
                    const off = (tx + k) * channels;
                    rr[k % VEC_LEN] = scl.SRGB_LUT[base_ptr[off + 0]];
                    gg[k % VEC_LEN] = scl.SRGB_LUT[base_ptr[off + 1]];
                    bb[k % VEC_LEN] = scl.SRGB_LUT[base_ptr[off + 2]];
                    if ((k % VEC_LEN) == VEC_LEN - 1 or k + 1 == rem) {
                        const yv: [VEC_LEN]f32 = yOnlyVec(rr, gg, bb);
                        const chunk_start = tx + (k & ~@as(usize, VEC_LEN - 1));
                        const chunk_len = (k % VEC_LEN) + 1;
                        @memcpy(dst_center[chunk_start .. chunk_start + chunk_len], yv[0..chunk_len]);
                    }
                }
            }
        }

        // Left & right RADIUS halos (4 + 4 = 8 pixels in 1 yOnlyVec)
        var hr: [VEC_LEN]f32 = @splat(0.0);
        var hg: [VEC_LEN]f32 = @splat(0.0);
        var hb: [VEC_LEN]f32 = @splat(0.0);
        if (full_interior_halo) {
            inline for (0..RADIUS) |k| {
                const lo_off = (x0 - RADIUS + k) * channels;
                hr[k] = scl.SRGB_LUT[row_ptr[lo_off + 0]];
                hg[k] = scl.SRGB_LUT[row_ptr[lo_off + 1]];
                hb[k] = scl.SRGB_LUT[row_ptr[lo_off + 2]];
                const hi_off = (x0 + tile_w + k) * channels;
                hr[RADIUS + k] = scl.SRGB_LUT[row_ptr[hi_off + 0]];
                hg[RADIUS + k] = scl.SRGB_LUT[row_ptr[hi_off + 1]];
                hb[RADIUS + k] = scl.SRGB_LUT[row_ptr[hi_off + 2]];
            }
        } else {
            inline for (0..RADIUS) |k| {
                const lx = mirrorIdx(ix0 - @as(i32, RADIUS) + @as(i32, @intCast(k)), iw);
                const lo_off = @as(usize, lx) * channels;
                hr[k] = scl.SRGB_LUT[row_ptr[lo_off + 0]];
                hg[k] = scl.SRGB_LUT[row_ptr[lo_off + 1]];
                hb[k] = scl.SRGB_LUT[row_ptr[lo_off + 2]];

                const rx = mirrorIdx(ix0 + @as(i32, @intCast(tile_w + k)), iw);
                const hi_off = @as(usize, rx) * channels;
                hr[RADIUS + k] = scl.SRGB_LUT[row_ptr[hi_off + 0]];
                hg[RADIUS + k] = scl.SRGB_LUT[row_ptr[hi_off + 1]];
                hb[RADIUS + k] = scl.SRGB_LUT[row_ptr[hi_off + 2]];
            }
        }
        const hy: [VEC_LEN]f32 = yOnlyVec(hr, hg, hb);
        inline for (0..RADIUS) |k| {
            dst_pad[k] = hy[k];
            dst_pad[RADIUS + tile_w + k] = hy[RADIUS + k];
        }
    }
}

/// Precomputed per-frame BT.709 YUV420 -> [0, 255] RGB affine coefficients.
const YuvCoeffs = struct {
    y_scale: F32x8,
    cr_r: F32x8,
    cb_g: F32x8,
    cr_g: F32x8,
    cb_b: F32x8,
    r_bias: F32x8,
    g_bias: F32x8,
    b_bias: F32x8,

    inline fn init(full_range: bool) YuvCoeffs {
        const y_off: f32 = if (full_range) 0.0 else 16.0;
        const y_s: f32 = if (full_range) 1.0 else (255.0 / 219.0);
        const c_s: f32 = if (full_range) 1.0 else (255.0 / 224.0);
        const cr_r_s: f32 = 1.5748 * c_s;
        const cb_g_s: f32 = -0.1873 * c_s;
        const cr_g_s: f32 = -0.4681 * c_s;
        const cb_b_s: f32 = 1.8556 * c_s;
        const y_b: f32 = -y_off * y_s;
        return .{
            .y_scale = splat(y_s),
            .cr_r = splat(cr_r_s),
            .cb_g = splat(cb_g_s),
            .cr_g = splat(cr_g_s),
            .cb_b = splat(cb_b_s),
            .r_bias = splat(y_b - 128.0 * cr_r_s),
            .g_bias = splat(y_b - 128.0 * (cb_g_s + cr_g_s)),
            .b_bias = splat(y_b - 128.0 * cb_b_s),
        };
    }
};

/// Converts 8 consecutive BT.709 YUV420 pixels (even-aligned `x`) directly to linear RGB F32x8.
inline fn yuv420ToLinear8(
    y_ptr: [*]const u8,
    u_ptr: [*]const u8,
    v_ptr: [*]const u8,
    c: YuvCoeffs,
) [3]F32x8 {
    const y_eight: U8x8 = @as(*align(1) const U8x8, @ptrCast(y_ptr)).*;
    const u_four: U8x4 = @as(*align(1) const U8x4, @ptrCast(u_ptr)).*;
    const v_four: U8x4 = @as(*align(1) const U8x4, @ptrCast(v_ptr)).*;
    const dup_mask = [8]i32{ 0, 0, 1, 1, 2, 2, 3, 3 };
    const u_dup: U8x8 = @shuffle(u8, u_four, undefined, dup_mask);
    const v_dup: U8x8 = @shuffle(u8, v_four, undefined, dup_mask);

    const yf: F32x8 = @floatFromInt(@as(U32x8, y_eight));
    const uf: F32x8 = @floatFromInt(@as(U32x8, u_dup));
    const vf: F32x8 = @floatFromInt(@as(U32x8, v_dup));

    const zero = splat(0.0);
    const v255 = splat(255.0);
    const ys = yf * c.y_scale;
    const r_f = @min(@max(@mulAdd(F32x8, c.cr_r, vf, ys + c.r_bias), zero), v255);
    const g_f = @min(@max(@mulAdd(F32x8, c.cr_g, vf, @mulAdd(F32x8, c.cb_g, uf, ys + c.g_bias)), zero), v255);
    const b_f = @min(@max(@mulAdd(F32x8, c.cb_b, uf, ys + c.b_bias), zero), v255);
    return .{
        srgbFloat255ToLinear(r_f),
        srgbFloat255ToLinear(g_f),
        srgbFloat255ToLinear(b_f),
    };
}

inline fn yuv420ScalarToLinear(y_b: u8, u_b: u8, v_b: u8, y_off: f32, y_scale: f32, c_scale: f32) [3]f32 {
    const yf = (@as(f32, @floatFromInt(y_b)) - y_off) * y_scale;
    const uf = (@as(f32, @floatFromInt(u_b)) - 128.0) * c_scale;
    const vf = (@as(f32, @floatFromInt(v_b)) - 128.0) * c_scale;
    const ri: usize = @intFromFloat(@round(@min(@max(yf + 1.5748 * vf, 0.0), 255.0)));
    const gi: usize = @intFromFloat(@round(@min(@max(yf - 0.1873 * uf - 0.4681 * vf, 0.0), 255.0)));
    const bi: usize = @intFromFloat(@round(@min(@max(yf + 1.8556 * uf, 0.0), 255.0)));
    return .{ scl.SRGB_LUT[ri], scl.SRGB_LUT[gi], scl.SRGB_LUT[bi] };
}

fn produceScale0TileRowYuv420(
    comptime produce_pyr: bool,
    tile: *TileState,
    frames: [2]Yuv420Frame,
    pyr: [2][3][]PyrT,
    pyr_stride: u32,
    w: u32,
    h: u32,
    r: u32,
    x0: u32,
    tile_w: u32,
    write_pyr: bool,
) void {
    const cw: usize = (w + 1) / 2;
    const y_row_off = @as(usize, r) * w;
    const c_row_off = @as(usize, r / 2) * cw;
    const full_interior_halo = (x0 >= RADIUS) and (x0 + tile_w + RADIUS <= w);
    const iw: i32 = @intCast(w);
    const ix0: i32 = @intCast(x0);
    const is_odd_row = (r & 1) == 1;
    const is_last_even = (!is_odd_row) and (r + 1 == h);
    const pyr_row_off = @as(usize, r / 2) * pyr_stride + (x0 / 2);
    const need_lin = produce_pyr and write_pyr;
    const raw_slot = r % (RADIUS + 1);

    for (0..2) |img| {
        const f = frames[img];
        const y_off_s: f32 = if (f.full_range) 0.0 else 16.0;
        const y_scale_s: f32 = if (f.full_range) 1.0 else (255.0 / 219.0);
        const c_scale_s: f32 = if (f.full_range) 1.0 else (255.0 / 224.0);
        const coeffs = YuvCoeffs.init(f.full_range);

        const y_row = f.y.ptr + y_row_off;
        const u_row = f.u.ptr + c_row_off;
        const v_row = f.v.ptr + c_row_off;
        const dst_pad = &tile.raw_ring[img][raw_slot];
        const dst_center: [*]f32 = dst_pad[RADIUS..].ptr;

        // Pass 1: BT.709 YUV420 -> linear RGB into L1d tile.lin (spill-free)
        var tx: usize = 0;
        while (tx + VEC_LEN <= tile_w) : (tx += VEC_LEN) {
            const cx = x0 + tx;
            const rgb = yuv420ToLinear8(y_row + cx, u_row + (cx / 2), v_row + (cx / 2), coeffs);
            storePtr8(tile.lin[0][tx..].ptr, rgb[0]);
            storePtr8(tile.lin[1][tx..].ptr, rgb[1]);
            storePtr8(tile.lin[2][tx..].ptr, rgb[2]);
        }
        while (tx < tile_w) : (tx += 1) {
            const cx = x0 + tx;
            const rgb_s = yuv420ScalarToLinear(y_row[cx], u_row[cx / 2], v_row[cx / 2], y_off_s, y_scale_s, c_scale_s);
            tile.lin[0][tx] = rgb_s[0];
            tile.lin[1][tx] = rgb_s[1];
            tile.lin[2][tx] = rgb_s[2];
        }
        const vec_end = (tile_w + VEC_LEN - 1) & ~@as(usize, VEC_LEN - 1);
        for (tile_w..vec_end) |k| {
            tile.lin[0][k] = 0.0;
            tile.lin[1][k] = 0.0;
            tile.lin[2][k] = 0.0;
        }

        // Pass 2: linear RGB -> Y plane (spill-free)
        tx = 0;
        while (tx < tile_w) : (tx += VEC_LEN) {
            storePtr8(dst_center + tx, yOnlyVec(loadPtr8(tile.lin[0][tx..].ptr), loadPtr8(tile.lin[1][tx..].ptr), loadPtr8(tile.lin[2][tx..].ptr)));
        }

        if (need_lin) {
            downscaleTileLinRow(tile, pyr[img], img, pyr_row_off, tile_w, is_odd_row, is_last_even);
        }

        // Left & right RADIUS halos (4 + 4 = 8 pixels in 1 yOnlyVec)
        var hr: [VEC_LEN]f32 = @splat(0.0);
        var hg: [VEC_LEN]f32 = @splat(0.0);
        var hb: [VEC_LEN]f32 = @splat(0.0);
        if (full_interior_halo) {
            inline for (0..RADIUS) |k| {
                const lx = x0 - RADIUS + k;
                const lrgb = yuv420ScalarToLinear(y_row[lx], u_row[lx / 2], v_row[lx / 2], y_off_s, y_scale_s, c_scale_s);
                hr[k] = lrgb[0];
                hg[k] = lrgb[1];
                hb[k] = lrgb[2];
                const rx = x0 + tile_w + k;
                const rrgb = yuv420ScalarToLinear(y_row[rx], u_row[rx / 2], v_row[rx / 2], y_off_s, y_scale_s, c_scale_s);
                hr[RADIUS + k] = rrgb[0];
                hg[RADIUS + k] = rrgb[1];
                hb[RADIUS + k] = rrgb[2];
            }
        } else {
            inline for (0..RADIUS) |k| {
                const lx = mirrorIdx(ix0 - @as(i32, RADIUS) + @as(i32, @intCast(k)), iw);
                const lrgb = yuv420ScalarToLinear(y_row[lx], u_row[lx / 2], v_row[lx / 2], y_off_s, y_scale_s, c_scale_s);
                hr[k] = lrgb[0];
                hg[k] = lrgb[1];
                hb[k] = lrgb[2];
                const rx = mirrorIdx(ix0 + @as(i32, @intCast(tile_w + k)), iw);
                const rrgb = yuv420ScalarToLinear(y_row[rx], u_row[rx / 2], v_row[rx / 2], y_off_s, y_scale_s, c_scale_s);
                hr[RADIUS + k] = rrgb[0];
                hg[RADIUS + k] = rrgb[1];
                hb[RADIUS + k] = rrgb[2];
            }
        }
        const hy: [VEC_LEN]f32 = yOnlyVec(hr, hg, hb);
        inline for (0..RADIUS) |k| {
            dst_pad[k] = hy[k];
            dst_pad[RADIUS + tile_w + k] = hy[RADIUS + k];
        }
    }
}

fn commitTileHBlurSrc(comptime cfg: PlaneCfg, tile: *TileState, src0: [*]const f32, src1: [*]const f32, r: u32, tile_w: usize) void {
    const slot_h = r % K_SIZE;

    if (cfg.ssim_on) {
        // Algebraic collapse: 0.5*(blur(a^2) + blur(b^2)) == blur(0.5*(a^2 + b^2)), cutting 5 blur channels to 4.
        // Using plain (a*a + b*b)*0.5 (no FMA) guarantees bit-identity with a*b when a == b -> exact 100.0 score.
        const pad_len = tile_w + 2 * RADIUS;
        const half = splat(0.5);
        var x: usize = 0;
        while (x < pad_len) : (x += VEC_LEN) {
            const a = loadPtr8(src0 + x);
            const b = loadPtr8(src1 + x);
            storePtr8(tile.quad_pad[0][x..].ptr, (a * a + b * b) * half);
            storePtr8(tile.quad_pad[1][x..].ptr, a * b);
        }
        blurHRow(src0 + RADIUS, &tile.hblur[0][slot_h], tile_w);
        blurHRow(src1 + RADIUS, &tile.hblur[1][slot_h], tile_w);
        blurHRow(tile.quad_pad[0][RADIUS..].ptr, &tile.hblur[2][slot_h], tile_w);
        blurHRow(tile.quad_pad[1][RADIUS..].ptr, &tile.hblur[3][slot_h], tile_w);
    } else if (cfg.edge_on) {
        blurHRow(src0 + RADIUS, &tile.hblur[0][slot_h], tile_w);
        blurHRow(src1 + RADIUS, &tile.hblur[1][slot_h], tile_w);
    }
}

fn commitTileHBlur(comptime cfg: PlaneCfg, tile: *TileState, r: u32, tile_w: usize) void {
    const raw_slot = r % (RADIUS + 1);
    commitTileHBlurSrc(cfg, tile, &tile.raw_ring[0][raw_slot], &tile.raw_ring[1][raw_slot], r, tile_w);
}

fn blurVAndAccumRow(
    comptime cfg: PlaneCfg,
    comptime with_err: bool,
    comptime err_overwrite: bool,
    tile: *const TileState,
    raw1: [*]const f32,
    raw2: [*]const f32,
    y: u32,
    h: u32,
    tile_w: usize,
    ssim_sums: *[2]f64,
    edge_sums: *[4]f64,
    err_row: ?[*]f32,
) void {
    var slots: [K_SIZE]usize = undefined;
    if (y >= RADIUS and y + RADIUS < h) {
        var s: usize = (y - RADIUS) % K_SIZE;
        inline for (0..K_SIZE) |k| {
            slots[k] = s;
            s = if (s + 1 == K_SIZE) 0 else s + 1;
        }
    } else {
        const iy: i32 = @intCast(y);
        const ih: i32 = @intCast(h);
        inline for (0..K_SIZE) |k| {
            slots[k] = mirrorIdx(iy - @as(i32, RADIUS) + @as(i32, @intCast(k)), ih) % K_SIZE;
        }
    }

    var h0: [K_SIZE][*]const f32 = undefined;
    var h1: [K_SIZE][*]const f32 = undefined;
    var h2: [K_SIZE][*]const f32 = undefined;
    var h3: [K_SIZE][*]const f32 = undefined;
    inline for (0..K_SIZE) |k| {
        const s = slots[k];
        h0[k] = &tile.hblur[0][s];
        h1[k] = &tile.hblur[1][s];
        if (cfg.ssim_on) {
            h2[k] = &tile.hblur[2][s];
            h3[k] = &tile.hblur[3][s];
        }
    }

    var row_d: F32x8 = @splat(0.0);
    var row_d4: F32x8 = @splat(0.0);
    var row_art: F32x8 = @splat(0.0);
    var row_art4: F32x8 = @splat(0.0);
    var row_lost: F32x8 = @splat(0.0);
    var row_lost4: F32x8 = @splat(0.0);

    const zero = splat(0.0);
    const half = splat(0.5);
    const one = splat(1.0);
    const c_half = splat(0.00045); // C2 / 2, matching 0.5*(var1 + var2) and cov

    var x: usize = 0;
    while (x + VEC_LEN <= tile_w) : (x += VEC_LEN) {
        const m1 = blurVChunk(h0, x);
        const m2 = blurVChunk(h1, x);
        var emap_add = zero;

        if (cfg.ssim_on) {
            const s_half_sq = blurVChunk(h2, x);
            const s12 = blurVChunk(h3, x);

            const m_diff = m1 - m2;
            const num_m = @mulAdd(F32x8, -m_diff, m_diff, one);
            const avg_var = s_half_sq - (m1 * m1 + m2 * m2) * half;
            const cov = s12 - m1 * m2;
            const num_s = cov + c_half;
            const denom_s = avg_var + c_half;
            const d = fastDiv(@max(@mulAdd(F32x8, -num_m, num_s, denom_s), zero), denom_s);

            if (cfg.ssim_n0) row_d += d;
            if (cfg.ssim_n1) {
                const d2 = d * d;
                row_d4 += d2 * d2;
            }
            if (with_err) emap_add = @mulAdd(F32x8, splat(cfg.w_ssim), d, emap_add);
        }

        if (cfg.edge_on) {
            const im1v = loadPtr8(raw1 + x);
            const im2v = loadPtr8(raw2 + x);
            const e1 = @abs(im1v - m1);
            const e2 = @abs(im2v - m2);
            const d_edge = fastDiv(e2 - e1, one + e1);

            if (cfg.art_n0 or cfg.art_n1 or (with_err and cfg.w_art != 0.0)) {
                const art = @max(d_edge, zero);
                if (cfg.art_n0) row_art += art;
                if (cfg.art_n1) {
                    const a2 = art * art;
                    row_art4 += a2 * a2;
                }
                if (with_err and cfg.w_art != 0.0) emap_add = @mulAdd(F32x8, splat(cfg.w_art), art, emap_add);
            }
            if (cfg.lost_n0 or cfg.lost_n1 or (with_err and cfg.w_lost != 0.0)) {
                const lost = @max(-d_edge, zero);
                if (cfg.lost_n0) row_lost += lost;
                if (cfg.lost_n1) {
                    const l2 = lost * lost;
                    row_lost4 += l2 * l2;
                }
                if (with_err and cfg.w_lost != 0.0) emap_add = @mulAdd(F32x8, splat(cfg.w_lost), lost, emap_add);
            }
        }

        if (with_err) {
            const ep = err_row.? + x;
            if (err_overwrite) {
                storePtr8(ep, emap_add);
            } else {
                storePtr8(ep, loadPtr8(ep) + emap_add);
            }
        }
    }

    if (x < tile_w) {
        const rem: u32 = @intCast(tile_w - x);
        const lane_ids: U32x8 = .{ 0, 1, 2, 3, 4, 5, 6, 7 };
        const valid = lane_ids < @as(U32x8, @splat(rem));

        const m1 = blurVChunk(h0, x);
        const m2 = blurVChunk(h1, x);
        var emap_add = zero;

        if (cfg.ssim_on) {
            const s_half_sq = blurVChunk(h2, x);
            const s12 = blurVChunk(h3, x);

            const m_diff = m1 - m2;
            const num_m = @mulAdd(F32x8, -m_diff, m_diff, one);
            const avg_var = s_half_sq - (m1 * m1 + m2 * m2) * half;
            const cov = s12 - m1 * m2;
            const num_s = cov + c_half;
            const denom_s = avg_var + c_half;
            const d_raw = fastDiv(@max(@mulAdd(F32x8, -num_m, num_s, denom_s), zero), denom_s);
            const d = @select(f32, valid, d_raw, zero);

            if (cfg.ssim_n0) row_d += d;
            if (cfg.ssim_n1) {
                const d2 = d * d;
                row_d4 += d2 * d2;
            }
            if (with_err) emap_add = @mulAdd(F32x8, splat(cfg.w_ssim), d, emap_add);
        }

        if (cfg.edge_on) {
            const im1v = loadPtr8(raw1 + x);
            const im2v = loadPtr8(raw2 + x);
            const e1 = @abs(im1v - m1);
            const e2 = @abs(im2v - m2);
            const d_edge = fastDiv(e2 - e1, one + e1);

            if (cfg.art_n0 or cfg.art_n1 or (with_err and cfg.w_art != 0.0)) {
                const art = @select(f32, valid, @max(d_edge, zero), zero);
                if (cfg.art_n0) row_art += art;
                if (cfg.art_n1) {
                    const a2 = art * art;
                    row_art4 += a2 * a2;
                }
                if (with_err and cfg.w_art != 0.0) emap_add = @mulAdd(F32x8, splat(cfg.w_art), art, emap_add);
            }
            if (cfg.lost_n0 or cfg.lost_n1 or (with_err and cfg.w_lost != 0.0)) {
                const lost = @select(f32, valid, @max(-d_edge, zero), zero);
                if (cfg.lost_n0) row_lost += lost;
                if (cfg.lost_n1) {
                    const l2 = lost * lost;
                    row_lost4 += l2 * l2;
                }
                if (with_err and cfg.w_lost != 0.0) emap_add = @mulAdd(F32x8, splat(cfg.w_lost), lost, emap_add);
            }
        }

        if (with_err) {
            const add_arr: [VEC_LEN]f32 = emap_add;
            const ep = err_row.? + x;
            if (err_overwrite) {
                for (0..rem) |k| ep[k] = add_arr[k];
            } else {
                for (0..rem) |k| ep[k] += add_arr[k];
            }
        }
    }

    if (cfg.ssim_n0) ssim_sums[0] += @as(f64, @reduce(.Add, row_d));
    if (cfg.ssim_n1) ssim_sums[1] += @as(f64, @reduce(.Add, row_d4));
    if (cfg.art_n0) edge_sums[0] += @as(f64, @reduce(.Add, row_art));
    if (cfg.art_n1) edge_sums[1] += @as(f64, @reduce(.Add, row_art4));
    if (cfg.lost_n0) edge_sums[2] += @as(f64, @reduce(.Add, row_lost));
    if (cfg.lost_n1) edge_sums[3] += @as(f64, @reduce(.Add, row_lost4));
}

fn processScale0Band(
    comptime channels: u32,
    comptime produce_pyr: bool,
    comptime with_err: bool,
    tile: *TileState,
    src_in: Scale0Input,
    pyr: [2][3][]PyrT,
    w: u32,
    h: u32,
    band_y0: u32,
    band_y1: u32,
    ssim_sums: *[2]f64,
    edge_sums: *[4]f64,
    error_out: []f32,
) void {
    const cfg = comptime PlaneCfg.forScalePlane(0, 1);
    const pyr_stride = (w + 1) / 2;
    const S0_BAND_H: u32 = 256;

    var by0: u32 = band_y0;
    while (by0 < band_y1) : (by0 += S0_BAND_H) {
        const by1 = @min(band_y1, by0 + S0_BAND_H);

        var x0: u32 = 0;
        while (x0 < w) : (x0 += TILE_W) {
            const tile_w: u32 = @min(TILE_W, w - x0);
            const hy0 = by0 -| RADIUS;
            const pre_end = @min(h, by0 + RADIUS);

            var r: u32 = hy0;
            while (r < pre_end) : (r += 1) {
                const write_pyr = produce_pyr and (r >= by0) and (r < by1);
                switch (src_in) {
                    .rgb => |inputs| produceScale0TileRowRgb(channels, produce_pyr, tile, inputs, pyr, pyr_stride, w, h, r, x0, tile_w, write_pyr),
                    .yuv420 => |frames| produceScale0TileRowYuv420(produce_pyr, tile, frames, pyr, pyr_stride, w, h, r, x0, tile_w, write_pyr),
                }
                commitTileHBlur(cfg, tile, r, tile_w);
            }

            var y: u32 = by0;
            while (y < by1) : (y += 1) {
                const next_r = y + RADIUS;
                if (next_r < h) {
                    const write_pyr = produce_pyr and (next_r >= by0) and (next_r < by1);
                    switch (src_in) {
                        .rgb => |inputs| produceScale0TileRowRgb(channels, produce_pyr, tile, inputs, pyr, pyr_stride, w, h, next_r, x0, tile_w, write_pyr),
                        .yuv420 => |frames| produceScale0TileRowYuv420(produce_pyr, tile, frames, pyr, pyr_stride, w, h, next_r, x0, tile_w, write_pyr),
                    }
                    commitTileHBlur(cfg, tile, next_r, tile_w);
                }
                const raw_slot = y % (RADIUS + 1);
                const err_ptr: ?[*]f32 = if (with_err) error_out[@as(usize, y) * w + x0 ..].ptr else null;
                blurVAndAccumRow(cfg, with_err, true, tile, tile.raw_ring[0][raw_slot][RADIUS..].ptr, tile.raw_ring[1][raw_slot][RADIUS..].ptr, y, h, tile_w, ssim_sums, edge_sums, err_ptr);
            }
        }
    }
}

fn fillXybTileBand(
    comptime need_b: bool,
    pyr: [2][3][]PyrT,
    xyb_planes: [2][3][]f32,
    stride: u32,
    w: u32,
    x0: u32,
    tile_w: u32,
    hy0: u32,
    hy1: u32,
) void {
    const pad_w = tile_w + 2 * RADIUS;
    const full_interior_halo = (x0 >= RADIUS) and (x0 + tile_w + RADIUS <= w);
    const iw: i32 = @intCast(w);
    const ix0: i32 = @intCast(x0);

    inline for (0..2) |img| {
        var r: u32 = hy0;
        while (r < hy1) : (r += 1) {
            const src_row = @as(usize, r) * stride;
            const dst_row = @as(usize, r - hy0) * PAD_STRIDE;

            if (full_interior_halo) {
                const start_x = x0 - RADIUS;
                var px: usize = 0;
                while (px + VEC_LEN <= pad_w) : (px += VEC_LEN) {
                    const rv = loadPyr8(pyr[img][0], src_row + start_x + px);
                    const gv = loadPyr8(pyr[img][1], src_row + start_x + px);
                    const bv = loadPyr8(pyr[img][2], src_row + start_x + px);
                    if (need_b) {
                        const out = xybVec(rv, gv, bv);
                        inline for (0..3) |c| storeF32x8(xyb_planes[img][c], dst_row + px, out[c]);
                    } else {
                        const out = xyVec(rv, gv, bv);
                        inline for (0..2) |c| storeF32x8(xyb_planes[img][c], dst_row + px, out[c]);
                    }
                }
                if (px < pad_w) {
                    const rem = pad_w - px;
                    var in_r: [VEC_LEN]f32 = @splat(0.0);
                    var in_g: [VEC_LEN]f32 = @splat(0.0);
                    var in_b: [VEC_LEN]f32 = @splat(0.0);
                    for (0..rem) |k| {
                        in_r[k] = @floatCast(pyr[img][0][src_row + start_x + px + k]);
                        in_g[k] = @floatCast(pyr[img][1][src_row + start_x + px + k]);
                        in_b[k] = @floatCast(pyr[img][2][src_row + start_x + px + k]);
                    }
                    if (need_b) {
                        const out = xybVec(in_r, in_g, in_b);
                        inline for (0..3) |c| {
                            const lanes: [VEC_LEN]f32 = out[c];
                            @memcpy(xyb_planes[img][c][dst_row + px ..][0..rem], lanes[0..rem]);
                        }
                    } else {
                        const out = xyVec(in_r, in_g, in_b);
                        inline for (0..2) |c| {
                            const lanes: [VEC_LEN]f32 = out[c];
                            @memcpy(xyb_planes[img][c][dst_row + px ..][0..rem], lanes[0..rem]);
                        }
                    }
                }
            } else {
                var tx: usize = 0;
                while (tx + VEC_LEN <= tile_w) : (tx += VEC_LEN) {
                    const rv = loadPyr8(pyr[img][0], src_row + x0 + tx);
                    const gv = loadPyr8(pyr[img][1], src_row + x0 + tx);
                    const bv = loadPyr8(pyr[img][2], src_row + x0 + tx);
                    if (need_b) {
                        const out = xybVec(rv, gv, bv);
                        inline for (0..3) |c| storeF32x8(xyb_planes[img][c], dst_row + RADIUS + tx, out[c]);
                    } else {
                        const out = xyVec(rv, gv, bv);
                        inline for (0..2) |c| storeF32x8(xyb_planes[img][c], dst_row + RADIUS + tx, out[c]);
                    }
                }
                if (tx < tile_w) {
                    const rem = tile_w - tx;
                    var in_r: [VEC_LEN]f32 = @splat(0.0);
                    var in_g: [VEC_LEN]f32 = @splat(0.0);
                    var in_b: [VEC_LEN]f32 = @splat(0.0);
                    for (0..rem) |k| {
                        in_r[k] = @floatCast(pyr[img][0][src_row + x0 + tx + k]);
                        in_g[k] = @floatCast(pyr[img][1][src_row + x0 + tx + k]);
                        in_b[k] = @floatCast(pyr[img][2][src_row + x0 + tx + k]);
                    }
                    if (need_b) {
                        const out = xybVec(in_r, in_g, in_b);
                        inline for (0..3) |c| {
                            const lanes: [VEC_LEN]f32 = out[c];
                            @memcpy(xyb_planes[img][c][dst_row + RADIUS + tx ..][0..rem], lanes[0..rem]);
                        }
                    } else {
                        const out = xyVec(in_r, in_g, in_b);
                        inline for (0..2) |c| {
                            const lanes: [VEC_LEN]f32 = out[c];
                            @memcpy(xyb_planes[img][c][dst_row + RADIUS + tx ..][0..rem], lanes[0..rem]);
                        }
                    }
                }
                var hr: [VEC_LEN]f32 = @splat(0.0);
                var hg: [VEC_LEN]f32 = @splat(0.0);
                var hb: [VEC_LEN]f32 = @splat(0.0);
                inline for (0..RADIUS) |k| {
                    const lx = mirrorIdx(ix0 - @as(i32, RADIUS) + @as(i32, @intCast(k)), iw);
                    hr[k] = @floatCast(pyr[img][0][src_row + lx]);
                    hg[k] = @floatCast(pyr[img][1][src_row + lx]);
                    hb[k] = @floatCast(pyr[img][2][src_row + lx]);
                    const rx = mirrorIdx(ix0 + @as(i32, @intCast(tile_w + k)), iw);
                    hr[RADIUS + k] = @floatCast(pyr[img][0][src_row + rx]);
                    hg[RADIUS + k] = @floatCast(pyr[img][1][src_row + rx]);
                    hb[RADIUS + k] = @floatCast(pyr[img][2][src_row + rx]);
                }
                if (need_b) {
                    const out = xybVec(hr, hg, hb);
                    inline for (0..3) |c| {
                        const lanes: [VEC_LEN]f32 = out[c];
                        inline for (0..RADIUS) |k| {
                            xyb_planes[img][c][dst_row + k] = lanes[k];
                            xyb_planes[img][c][dst_row + RADIUS + tile_w + k] = lanes[RADIUS + k];
                        }
                    }
                } else {
                    const out = xyVec(hr, hg, hb);
                    inline for (0..2) |c| {
                        const lanes: [VEC_LEN]f32 = out[c];
                        inline for (0..RADIUS) |k| {
                            xyb_planes[img][c][dst_row + k] = lanes[k];
                            xyb_planes[img][c][dst_row + RADIUS + tile_w + k] = lanes[RADIUS + k];
                        }
                    }
                }
            }
        }
    }
}

fn processBandPlane(
    comptime cfg: PlaneCfg,
    comptime with_err: bool,
    comptime err_overwrite: bool,
    tile: *TileState,
    xyb0: []const f32,
    xyb1: []const f32,
    w: u32,
    h: u32,
    x0: u32,
    tile_w: u32,
    by0: u32,
    by1: u32,
    hy0: u32,
    ssim_sums: *[2]f64,
    edge_sums: *[4]f64,
    error_scale: []f32,
) void {
    const pre_end = @min(h, by0 + RADIUS);

    var r: u32 = hy0;
    while (r < pre_end) : (r += 1) {
        const off = @as(usize, r - hy0) * PAD_STRIDE;
        commitTileHBlurSrc(cfg, tile, xyb0[off..].ptr, xyb1[off..].ptr, r, tile_w);
    }

    var y: u32 = by0;
    while (y < by1) : (y += 1) {
        const next_r = y + RADIUS;
        if (next_r < h) {
            const off = @as(usize, next_r - hy0) * PAD_STRIDE;
            commitTileHBlurSrc(cfg, tile, xyb0[off..].ptr, xyb1[off..].ptr, next_r, tile_w);
        }
        const raw_off = @as(usize, y - hy0) * PAD_STRIDE + RADIUS;
        const err_ptr: ?[*]f32 = if (with_err) error_scale[@as(usize, y) * w + x0 ..].ptr else null;
        blurVAndAccumRow(cfg, with_err, err_overwrite, tile, xyb0[raw_off..].ptr, xyb1[raw_off..].ptr, y, h, tile_w, ssim_sums, edge_sums, err_ptr);
    }
}

fn processScaleFromPyrBand(
    comptime scale: u32,
    comptime with_err: bool,
    tile: *TileState,
    xyb_band: []f32,
    pyr: [2][3][]PyrT,
    stride2: u32,
    w2: u32,
    h2: u32,
    row_start: u32,
    row_end: u32,
    ssim_sums: *[3][2]f64,
    edge_sums: *[3][4]f64,
    error_scale: []f32,
) void {
    const cfg0 = comptime PlaneCfg.forScalePlane(scale, 0);
    const cfg1 = comptime PlaneCfg.forScalePlane(scale, 1);
    const cfg2 = comptime PlaneCfg.forScalePlane(scale, 2);
    const need_b = comptime (cfg2.ssim_on or cfg2.edge_on);
    const p0_active = comptime (cfg0.ssim_on or cfg0.edge_on);
    const p1_active = comptime (cfg1.ssim_on or cfg1.edge_on);
    comptime if (with_err) std.debug.assert(p0_active);
    const planes_per_img: usize = if (need_b) 3 else 2;

    const band_plane_len = BAND_ROWS_MAX * PAD_STRIDE;
    var xyb_planes: [2][3][]f32 = undefined;
    for (0..2) |img| {
        for (0..planes_per_img) |p| {
            xyb_planes[img][p] = xyb_band[(img * planes_per_img + p) * band_plane_len ..][0..band_plane_len];
        }
        if (!need_b) xyb_planes[img][2] = &[_]f32{};
    }

    var by0: u32 = row_start;
    while (by0 < row_end) : (by0 += BAND_H) {
        const by1 = @min(row_end, by0 + BAND_H);
        const hy0 = by0 -| RADIUS;
        const hy1 = @min(h2, by1 + RADIUS);

        var x0: u32 = 0;
        while (x0 < w2) : (x0 += TILE_W) {
            const tile_w = @min(TILE_W, w2 - x0);
            fillXybTileBand(need_b, pyr, xyb_planes, stride2, w2, x0, tile_w, hy0, hy1);

            if (comptime p0_active)
                processBandPlane(cfg0, with_err, true, tile, xyb_planes[0][0], xyb_planes[1][0], w2, h2, x0, tile_w, by0, by1, hy0, &ssim_sums[0], &edge_sums[0], error_scale);
            if (comptime p1_active)
                processBandPlane(cfg1, with_err, false, tile, xyb_planes[0][1], xyb_planes[1][1], w2, h2, x0, tile_w, by0, by1, hy0, &ssim_sums[1], &edge_sums[1], error_scale);
            if (comptime need_b)
                processBandPlane(cfg2, with_err, false, tile, xyb_planes[0][2], xyb_planes[1][2], w2, h2, x0, tile_w, by0, by1, hy0, &ssim_sums[2], &edge_sums[2], error_scale);
        }
    }
}

inline fn finalizeScaleAverages(
    scale: u32,
    w2: u32,
    h2: u32,
    ssim_sums: [3][2]f64,
    edge_sums: [3][4]f64,
    plane_avg_ssim: *[6][6]f64,
    plane_avg_edge: *[6][12]f64,
) void {
    const one_per_pixels: f64 = 1.0 / @as(f64, @floatFromInt(@as(u64, w2) * @as(u64, h2)));
    for (0..3) |plane| {
        plane_avg_ssim[scale][plane * 2] = one_per_pixels * ssim_sums[plane][0];
        plane_avg_ssim[scale][plane * 2 + 1] = @sqrt(@sqrt(one_per_pixels * ssim_sums[plane][1]));
        inline for (0..2) |n| {
            plane_avg_edge[scale][plane * 4 + n * 2] = one_per_pixels * edge_sums[plane][n * 2];
            plane_avg_edge[scale][plane * 4 + n * 2 + 1] = @sqrt(@sqrt(one_per_pixels * edge_sums[plane][n * 2 + 1]));
        }
    }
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

fn process(
    ws: *Workspace,
    src_in: Scale0Input,
    w: u32,
    h: u32,
    channels: u32,
    error_map: ?[]u32,
) f64 {
    var plane_avg_ssim: [6][6]f64 = std.mem.zeroes([6][6]f64);
    var plane_avg_edge: [6][12]f64 = std.mem.zeroes([6][12]f64);

    const with_error_map = error_map != null;
    const wh: usize = @as(usize, w) * h;

    const pyr_len = Workspace.pyramidPlaneLen(w, h);
    var pyr: [2][3][]PyrT = undefined;
    for (0..2) |img| {
        for (0..3) |p| pyr[img][p] = ws.pyramid[(img * 3 + p) * pyr_len ..][0..pyr_len];
    }

    const error_accum: []f32 = if (error_map) |emap|
        std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(emap[0..wh]))
    else
        &[_]f32{};
    const error_scale: []f32 = if (with_error_map) ws.err[0..pyr_len] else &[_]f32{};

    // Scale 0 (overwrites error_accum in-place inside error_map when error_map != null)
    {
        var ssim_sums: [3][2]f64 = std.mem.zeroes([3][2]f64);
        var edge_sums: [3][4]f64 = std.mem.zeroes([3][4]f64);
        if (with_error_map) {
            if (channels == 3) {
                processScale0Band(3, true, true, &ws.tile[0], src_in, pyr, w, h, 0, h, &ssim_sums[1], &edge_sums[1], error_accum);
            } else {
                processScale0Band(4, true, true, &ws.tile[0], src_in, pyr, w, h, 0, h, &ssim_sums[1], &edge_sums[1], error_accum);
            }
        } else {
            if (channels == 3) {
                processScale0Band(3, true, false, &ws.tile[0], src_in, pyr, w, h, 0, h, &ssim_sums[1], &edge_sums[1], error_accum);
            } else {
                processScale0Band(4, true, false, &ws.tile[0], src_in, pyr, w, h, 0, h, &ssim_sums[1], &edge_sums[1], error_accum);
            }
        }
        finalizeScaleAverages(0, w, h, ssim_sums, edge_sums, &plane_avg_ssim, &plane_avg_edge);
    }

    // Scales 1..4
    var w2 = (w + 1) / 2;
    var h2 = (h + 1) / 2;
    var stride2 = w2;

    inline for (1..ACTIVE_SCALES) |scale| {
        var ssim_sums: [3][2]f64 = std.mem.zeroes([3][2]f64);
        var edge_sums: [3][4]f64 = std.mem.zeroes([3][4]f64);
        const use_err = with_error_map and (scale < 3);
        if (use_err) {
            processScaleFromPyrBand(scale, true, &ws.tile[0], ws.xyb_band, pyr, stride2, w2, h2, 0, h2, &ssim_sums, &edge_sums, error_scale);
            if (scale == 2) {
                // Fuse scale-2 upscale + in-place Turbo map in L2-resident bands
                const ERR_CHUNK: u32 = 32;
                var y0: u32 = 0;
                while (y0 < h) : (y0 += ERR_CHUNK) {
                    const y1 = @min(h, y0 + ERR_CHUNK);
                    err_map.upscaleAndAccumulateRows(error_scale, error_accum, w2, w2, h2, w, w, h, y0, y1);
                    err_map.generateErrorMapRowsInPlace(error_map.?, w, y0, y1);
                }
            } else {
                err_map.upscaleAndAccumulate(error_scale, error_accum, w2, w2, h2, w, w, h);
            }
        } else {
            processScaleFromPyrBand(scale, false, &ws.tile[0], ws.xyb_band, pyr, stride2, w2, h2, 0, h2, &ssim_sums, &edge_sums, error_scale);
        }
        finalizeScaleAverages(scale, w2, h2, ssim_sums, edge_sums, &plane_avg_ssim, &plane_avg_edge);

        if (scale + 1 < ACTIVE_SCALES) {
            const next_w = (w2 + 1) / 2;
            const next_h = (h2 + 1) / 2;
            downscaleRowsInPlace(pyr[0], stride2, w2, h2, next_w);
            downscaleRowsInPlace(pyr[1], stride2, w2, h2, next_w);
            w2 = next_w;
            h2 = next_h;
            stride2 = next_w;
        }
    }

    return score(plane_avg_ssim, plane_avg_edge);
}

test "identical images score exact 100.0" {
    const w: u32 = 160;
    const h: u32 = 96;
    const buf = try std.testing.allocator.alloc(u8, w * h * 3);
    defer std.testing.allocator.free(buf);
    for (buf, 0..) |*b, i| b.* = @truncate((i * 73 + 19) & 255);
    const s = try computeSsimu2(std.testing.allocator, buf, buf, w, h, 3, null);
    try std.testing.expectEqual(@as(f64, 100.0), s);
}
