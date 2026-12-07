const std = @import("std");
const math = std.math;

// sRGB to Linear Light scaling for proper metric computation

fn makeSRGBToLinearLUT() [256]f32 {
    @setEvalBranchQuota(std.math.maxInt(u32));
    var lut: [256]f32 = undefined;
    for (0..256) |i| {
        const c: f32 = @as(f32, @floatFromInt(i)) / 255.0;
        const linear = if (c <= 0.04045) c / 12.92 else math.pow(f32, (c + 0.055) / 1.055, 2.4);
        // rounded through f16 to keep scores identical to when the planes were stored as f16
        lut[i] = @as(f16, @floatCast(linear));
    }
    return lut;
}

pub const SRGB_LUT: [256]f32 = makeSRGBToLinearLUT();

pub fn sRGBInterleavedToPlanarLinear(
    src: []const u8,
    dst_planes: [3][]f32,
    width: u32,
    height: u32,
    channels: u32,
) void {
    const pixels = @as(usize, width) * @as(usize, height);
    const step: usize = channels;
    for (0..pixels) |i| {
        const px = src[i * step ..][0..3];
        dst_planes[0][i] = SRGB_LUT[px[0]];
        dst_planes[1][i] = SRGB_LUT[px[1]];
        dst_planes[2][i] = SRGB_LUT[px[2]];
    }
}
