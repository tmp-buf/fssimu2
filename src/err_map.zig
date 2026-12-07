const std = @import("std");
const math = std.math;

const F32x8 = @Vector(8, f32);
const U32x8 = @Vector(8, u32);

const Color = extern union {
    vals: extern struct {
        r: u8,
        g: u8,
        b: u8,
        a: u8 = 0xFF,
    },
    concat: u32,
};

fn turboColor(x: f32) Color {
    const kRedVec4: @Vector(4, f32) = .{ 0.13572138, 4.61539260, -42.66032258, 132.13108234 };
    const kGreenVec4: @Vector(4, f32) = .{ 0.09140261, 2.19418839, 4.84296658, -14.18503333 };
    const kBlueVec4: @Vector(4, f32) = .{ 0.10667330, 12.64194608, -60.58204836, 110.36276771 };
    const kRedVec2: @Vector(2, f32) = .{ -152.94239396, 59.28637943 };
    const kGreenVec2: @Vector(2, f32) = .{ 4.27729857, 2.82956604 };
    const kBlueVec2: @Vector(2, f32) = .{ -89.90310912, 27.34824973 };

    const clamped_x = @max(0.0, @min(1.0, x));
    const v4: @Vector(4, f32) = .{
        1.0,
        clamped_x,
        clamped_x * clamped_x,
        clamped_x * clamped_x * clamped_x,
    };
    const v2 = [2]f32{
        v4[2] * v4[2],
        v4[3] * v4[2],
    };
    const r: f32 = @max(0.0, @min(1.0, @reduce(.Add, kRedVec4 * v4) + @reduce(.Add, kRedVec2 * v2)));
    const g: f32 = @max(0.0, @min(1.0, @reduce(.Add, kGreenVec4 * v4) + @reduce(.Add, kGreenVec2 * v2)));
    const b: f32 = @max(0.0, @min(1.0, @reduce(.Add, kBlueVec4 * v4) + @reduce(.Add, kBlueVec2 * v2)));

    return Color{
        .vals = .{
            .r = @round(r * 255.0),
            .g = @round(g * 255.0),
            .b = @round(b * 255.0),
            .a = 0xFF,
        },
    };
}

pub const TURBO_MAP = blk: {
    @setEvalBranchQuota(2000);
    var map: [256]u32 = undefined;
    for (0..256) |i| {
        const x = @as(f32, @floatFromInt(i)) / 255.0;
        map[i] = turboColor(x).concat;
    }
    break :blk map;
};

fn errToFloatIdx(x: f64) f64 {
    var s = x * 0.9562382616834844;
    s = 2.326765642916932 * s - 0.020884521182843837 * s * s + 6.248496625763138e-05 * s * s * s;
    if (s <= 0.0) return 0.0;
    const score = 100.0 - 10.0 * math.pow(f64, s, 0.6276336467831387);
    const norm = 1.0 - score / 100.0;
    return 255.0 * @max(0.0, @min(norm, 1.0));
}

const ERR_LUT_LEN = 4096;

const ErrMapTables = struct {
    thresh: [257]f32,
    lut: [ERR_LUT_LEN]u8,
    u_scale: f32,
};

/// Precomputes the exact monotone step thresholds of the SSIMULACRA2 score transfer
/// function and a 4096-entry sqrt-indexed lookup table so generateErrorMap needs
/// zero runtime pow() calls while matching the exact transfer function.
const ERR_TABLES: ErrMapTables = blk: {
    @setEvalBranchQuota(2_000_000);
    var thresh: [257]f32 = undefined;
    thresh[0] = -1e30;
    thresh[256] = 1e30;
    for (1..256) |k| {
        const target: f64 = @floatFromInt(k);
        var lo: f64 = 0.0;
        var hi: f64 = 25.0;
        for (0..64) |_| {
            const mid = 0.5 * (lo + hi);
            if (errToFloatIdx(mid) < target) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        thresh[k] = @floatCast(hi);
    }

    const u_max: f64 = @sqrt(@as(f64, thresh[255])) * 1.001;
    const u_scale_f64: f64 = @as(f64, ERR_LUT_LEN - 1) / u_max;
    var lut: [ERR_LUT_LEN]u8 = undefined;
    for (0..ERR_LUT_LEN) |j| {
        const u = (@as(f64, @floatFromInt(j)) + 0.5) / u_scale_f64;
        const idx_f = @trunc(errToFloatIdx(u * u));
        const idx_u: usize = @intFromFloat(@max(0.0, @min(idx_f, 255.0)));
        lut[j] = @intCast(idx_u);
    }

    break :blk .{
        .thresh = thresh,
        .lut = lut,
        .u_scale = @floatCast(u_scale_f64),
    };
};

inline fn loadPtr8(ptr: [*]const f32) F32x8 {
    return @as(*align(1) const F32x8, @ptrCast(ptr)).*;
}

inline fn storePtr8(ptr: [*]f32, value: F32x8) void {
    @as(*align(1) F32x8, @ptrCast(ptr)).* = value;
}

inline fn errValueToTurbo(x: f32) u32 {
    const u = @sqrt(@max(x, 0.0)) * ERR_TABLES.u_scale;
    const li: usize = @intFromFloat(@min(u, @as(f32, ERR_LUT_LEN - 1)));
    var idx: usize = ERR_TABLES.lut[li];
    idx += @intFromBool(x >= ERR_TABLES.thresh[idx + 1]);
    idx -= @intFromBool(x < ERR_TABLES.thresh[idx]);
    return TURBO_MAP[idx];
}

pub fn generateErrorMapRows(error_accum: []const f32, error_map: []u32, stride: u32, w: u32, y0: u32, y1: u32) void {
    const zero: F32x8 = @splat(0.0);
    const scale_v: F32x8 = @splat(ERR_TABLES.u_scale);
    const max_i: F32x8 = @splat(@as(f32, ERR_LUT_LEN - 1));

    var y: usize = y0;
    while (y < y1) : (y += 1) {
        const src_row = error_accum[y * stride ..].ptr;
        const dst_row = error_map[y * w ..].ptr;
        var x: usize = 0;
        while (x + 8 <= w) : (x += 8) {
            const v = loadPtr8(src_row + x);
            const li: [8]u32 = @as(U32x8, @intFromFloat(@min(@sqrt(@max(v, zero)) * scale_v, max_i)));
            const xv: [8]f32 = v;
            inline for (0..8) |k| {
                var idx: usize = ERR_TABLES.lut[li[k]];
                const xk = xv[k];
                idx += @intFromBool(xk >= ERR_TABLES.thresh[idx + 1]);
                idx -= @intFromBool(xk < ERR_TABLES.thresh[idx]);
                dst_row[x + k] = TURBO_MAP[idx];
            }
        }
        while (x < w) : (x += 1) {
            dst_row[x] = errValueToTurbo(src_row[x]);
        }
    }
}

pub fn generateErrorMapRowsInPlace(error_map: []u32, w: u32, y0: u32, y1: u32) void {
    const zero: F32x8 = @splat(0.0);
    const scale_v: F32x8 = @splat(ERR_TABLES.u_scale);
    const max_i: F32x8 = @splat(@as(f32, ERR_LUT_LEN - 1));

    var y: usize = y0;
    while (y < y1) : (y += 1) {
        const dst_row = error_map[y * w ..].ptr;
        var x: usize = 0;
        while (x + 8 <= w) : (x += 8) {
            const raw: U32x8 = @as(*align(1) const U32x8, @ptrCast(dst_row + x)).*;
            const v: F32x8 = @bitCast(raw);
            const li: [8]u32 = @as(U32x8, @intFromFloat(@min(@sqrt(@max(v, zero)) * scale_v, max_i)));
            const xv: [8]f32 = v;
            inline for (0..8) |k| {
                var idx: usize = ERR_TABLES.lut[li[k]];
                const xk = xv[k];
                idx += @intFromBool(xk >= ERR_TABLES.thresh[idx + 1]);
                idx -= @intFromBool(xk < ERR_TABLES.thresh[idx]);
                dst_row[x + k] = TURBO_MAP[idx];
            }
        }
        while (x < w) : (x += 1) {
            dst_row[x] = errValueToTurbo(@bitCast(dst_row[x]));
        }
    }
}

pub fn generateErrorMapInPlace(error_map: []u32, w: u32, h: u32) void {
    generateErrorMapRowsInPlace(error_map, w, 0, h);
}

pub fn generateErrorMap(error_accum: []const f32, error_map: []u32, stride: u32, w: u32, h: u32) void {
    generateErrorMapRows(error_accum, error_map, stride, w, 0, h);
}

inline fn interleaveLoHi(a: F32x8, b: F32x8) [2]F32x8 {
    const lo_mask = [8]i32{ 0, ~@as(i32, 0), 1, ~@as(i32, 1), 2, ~@as(i32, 2), 3, ~@as(i32, 3) };
    const hi_mask = [8]i32{ 4, ~@as(i32, 4), 5, ~@as(i32, 5), 6, ~@as(i32, 6), 7, ~@as(i32, 7) };
    return .{ @shuffle(f32, a, b, lo_mask), @shuffle(f32, a, b, hi_mask) };
}

pub fn upscaleAndAccumulateRows(
    src: []const f32,
    dst: []f32,
    src_stride: u32,
    src_w: u32,
    src_h: u32,
    dst_stride: u32,
    dst_w: u32,
    dst_h: u32,
    y0: u32,
    y1: u32,
) void {
    const h_scale: f32 = @as(f32, @floatFromInt(src_h)) / @as(f32, @floatFromInt(dst_h));
    const w_scale: f32 = @as(f32, @floatFromInt(src_w)) / @as(f32, @floatFromInt(dst_w));
    const max_sx: f32 = @floatFromInt(src_w - 1);
    const max_sy: f32 = @floatFromInt(src_h - 1);
    const half: F32x8 = @splat(0.5);
    const q25: F32x8 = @splat(0.25);
    const q75: F32x8 = @splat(0.75);

    const exact_2x = (dst_w == src_w * 2);
    const exact_4x = (dst_w == src_w * 4);

    var y: usize = y0;
    while (y < y1) : (y += 1) {
        const y_scaled = @as(f32, @floatFromInt(y)) * h_scale;
        const y_floor = @floor(y_scaled);
        const fy_frac = y_scaled - y_floor;
        const wy0: f32 = 1.0 - fy_frac;
        const wy1: f32 = fy_frac;
        const iy0: usize = @intFromFloat(@max(0.0, @min(y_floor, max_sy)));
        const iy1: usize = @intFromFloat(@max(0.0, @min(y_floor + 1.0, max_sy)));

        const r0 = src[iy0 * src_stride ..].ptr;
        const r1 = src[iy1 * src_stride ..].ptr;
        const d_row = dst[y * dst_stride ..].ptr;
        const wy0v: F32x8 = @splat(wy0);
        const wy1v: F32x8 = @splat(wy1);

        if (exact_2x) {
            var sx: usize = 0;
            while (sx + 8 < src_w) : (sx += 8) {
                const a0 = @mulAdd(F32x8, loadPtr8(r0 + sx), wy0v, loadPtr8(r1 + sx) * wy1v);
                const a1 = @mulAdd(F32x8, loadPtr8(r0 + sx + 1), wy0v, loadPtr8(r1 + sx + 1) * wy1v);
                const mid = (a0 + a1) * half;
                const pairs = interleaveLoHi(a0, mid);
                const dx = sx * 2;
                storePtr8(d_row + dx, loadPtr8(d_row + dx) + pairs[0]);
                storePtr8(d_row + dx + 8, loadPtr8(d_row + dx + 8) + pairs[1]);
            }
            while (sx < src_w) : (sx += 1) {
                const sx1 = @min(sx + 1, src_w - 1);
                const v0 = r0[sx] * wy0 + r1[sx] * wy1;
                const v1 = r0[sx1] * wy0 + r1[sx1] * wy1;
                d_row[sx * 2] += v0;
                d_row[sx * 2 + 1] += 0.5 * (v0 + v1);
            }
        } else if (exact_4x) {
            var sx: usize = 0;
            while (sx + 8 < src_w) : (sx += 8) {
                const a0 = @mulAdd(F32x8, loadPtr8(r0 + sx), wy0v, loadPtr8(r1 + sx) * wy1v);
                const a1 = @mulAdd(F32x8, loadPtr8(r0 + sx + 1), wy0v, loadPtr8(r1 + sx + 1) * wy1v);
                const p1 = @mulAdd(F32x8, a0, q75, a1 * q25);
                const p2 = (a0 + a1) * half;
                const p3 = @mulAdd(F32x8, a0, q25, a1 * q75);
                const e02 = interleaveLoHi(a0, p2);
                const o13 = interleaveLoHi(p1, p3);
                const g0 = interleaveLoHi(e02[0], o13[0]);
                const g1 = interleaveLoHi(e02[1], o13[1]);
                const dx = sx * 4;
                storePtr8(d_row + dx + 0, loadPtr8(d_row + dx + 0) + g0[0]);
                storePtr8(d_row + dx + 8, loadPtr8(d_row + dx + 8) + g0[1]);
                storePtr8(d_row + dx + 16, loadPtr8(d_row + dx + 16) + g1[0]);
                storePtr8(d_row + dx + 24, loadPtr8(d_row + dx + 24) + g1[1]);
            }
            while (sx < src_w) : (sx += 1) {
                const sx1 = @min(sx + 1, src_w - 1);
                const v0 = r0[sx] * wy0 + r1[sx] * wy1;
                const v1 = r0[sx1] * wy0 + r1[sx1] * wy1;
                d_row[sx * 4 + 0] += v0;
                d_row[sx * 4 + 1] += v0 * 0.75 + v1 * 0.25;
                d_row[sx * 4 + 2] += (v0 + v1) * 0.5;
                d_row[sx * 4 + 3] += v0 * 0.25 + v1 * 0.75;
            }
        } else {
            for (0..dst_w) |x| {
                const x_scaled = @as(f32, @floatFromInt(x)) * w_scale;
                const x_floor = @floor(x_scaled);
                const fx_frac = x_scaled - x_floor;
                const ix0: usize = @intFromFloat(@max(0.0, @min(x_floor, max_sx)));
                const ix1: usize = @intFromFloat(@max(0.0, @min(x_floor + 1.0, max_sx)));
                const v0 = r0[ix0] * wy0 + r1[ix0] * wy1;
                const v1 = r0[ix1] * wy0 + r1[ix1] * wy1;
                d_row[x] += v0 * (1.0 - fx_frac) + v1 * fx_frac;
            }
        }
    }
}

pub fn upscaleAndAccumulate(
    src: []const f32,
    dst: []f32,
    src_stride: u32,
    src_w: u32,
    src_h: u32,
    dst_stride: u32,
    dst_w: u32,
    dst_h: u32,
) void {
    upscaleAndAccumulateRows(src, dst, src_stride, src_w, src_h, dst_stride, dst_w, dst_h, 0, dst_h);
}

test "generateErrorMap matches reference pow transfer" {
    const N = 2048;
    var src: [N]f32 = undefined;
    var dst: [N]u32 = undefined;
    for (0..N) |i| {
        src[i] = @as(f32, @floatFromInt(i)) * (25.0 / @as(f32, N));
    }
    generateErrorMap(&src, &dst, N, N, 1);
    var inplace: [N]u32 = undefined;
    for (0..N) |i| inplace[i] = @bitCast(src[i]);
    generateErrorMapInPlace(&inplace, N, 1);
    try std.testing.expectEqualSlices(u32, &dst, &inplace);
    for (0..N) |i| {
        var ssim = src[i] * 0.9562382616834844;
        ssim = 2.326765642916932 * ssim - 0.020884521182843837 * ssim * ssim + 6.248496625763138e-05 * ssim * ssim * ssim;
        if (ssim > 0.0)
            ssim = 100.0 - 10.0 * math.pow(f32, ssim, 0.6276336467831387)
        else
            ssim = 100.0;
        ssim = 1.0 - ssim / 100.0;
        const ref_idx: usize = @intCast(@as(i32, @intFromFloat(@trunc(255.0 * @max(0.0, @min(ssim, 1.0))))));
        const ok = (dst[i] == TURBO_MAP[ref_idx]) or
            (ref_idx > 0 and dst[i] == TURBO_MAP[ref_idx - 1]) or
            (ref_idx < 255 and dst[i] == TURBO_MAP[ref_idx + 1]);
        try std.testing.expect(ok);
    }
}

test "upscaleAndAccumulate 2x and 4x match bilinear" {
    var src: [16 * 8]f32 = undefined;
    for (&src, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.125;

    var dst2: [32 * 16]f32 = @splat(0.0);
    upscaleAndAccumulate(&src, &dst2, 16, 16, 8, 32, 32, 16);
    try std.testing.expectApproxEqAbs(src[0], dst2[0], 1e-5);
    try std.testing.expectApproxEqAbs(0.5 * (src[0] + src[1]), dst2[1], 1e-5);

    var dst4: [64 * 32]f32 = @splat(0.0);
    upscaleAndAccumulate(&src, &dst4, 16, 16, 8, 64, 64, 32);
    try std.testing.expectApproxEqAbs(src[0], dst4[0], 1e-5);
    try std.testing.expectApproxEqAbs(0.75 * src[0] + 0.25 * src[1], dst4[1], 1e-5);
    try std.testing.expectApproxEqAbs(0.5 * src[0] + 0.5 * src[1], dst4[2], 1e-5);
    try std.testing.expectApproxEqAbs(0.25 * src[0] + 0.75 * src[1], dst4[3], 1e-5);
}
