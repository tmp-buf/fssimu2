const std = @import("std");
const ssim = @import("ssimulacra2.zig");
const io = @import("io.zig");
const print = std.debug.print;
const c = @import("c");

const VERSION = @import("build_opts").version;

pub fn main(proc_init: std.process.Init) !void {
    const allocator = proc_init.gpa;

    var args_iter = try std.process.Args.Iterator.initAllocator(proc_init.minimal.args, allocator);
    defer args_iter.deinit();

    var args: std.ArrayList([]const u8) = .empty;
    defer args.deinit(allocator);
    while (args_iter.next()) |a| try args.append(allocator, a);

    const cpu_threads = std.Thread.getCpuCount() catch 1;
    var json_output = false;
    var error_map_path: ?[]const u8 = null;
    var thread_count_opt: ?usize = null;
    var positional: [2]?[]const u8 = .{ null, null };
    var pos_index: usize = 0;

    var show_help = false;
    var show_version = false;

    var i: usize = 1;
    while (i < args.items.len) : (i += 1) {
        const arg = args.items[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            show_help = true;
        } else if (std.mem.eql(u8, arg, "--version") or std.mem.eql(u8, arg, "-v")) {
            show_version = true;
        } else if (std.mem.eql(u8, arg, "--json")) {
            json_output = true;
        } else if (std.mem.eql(u8, arg, "--err-map")) {
            i += 1;
            if (i >= args.items.len) {
                return usageExtra("--err-map requires a path argument");
            }
            error_map_path = args.items[i];
        } else if (std.mem.eql(u8, arg, "--threads") or std.mem.eql(u8, arg, "-t")) {
            i += 1;
            if (i >= args.items.len) {
                return usageExtra("--threads requires a positive integer argument");
            }
            const n = std.fmt.parseInt(usize, args.items[i], 10) catch {
                return usageExtra("--threads must be a positive integer");
            };
            thread_count_opt = n;
            if (n == 0) thread_count_opt = cpu_threads;
        } else {
            if (pos_index >= 2)
                return usageExtra("Too many positional arguments provided.");
            positional[pos_index] = arg;
            pos_index += 1;
        }
    }

    if (show_help) return usage();
    if (show_version) return printVersion();

    if (pos_index != 2)
        return usageExtra("Two image paths required: reference distorted");

    const ref_path = positional[0].?;
    const dist_path = positional[1].?;

    if (io.hasExtension(ref_path, ".y4m") or io.hasExtension(dist_path, ".y4m")) {
        if (!io.hasExtension(ref_path, ".y4m") or !io.hasExtension(dist_path, ".y4m"))
            return fail("Both inputs must be .y4m for video mode", .{}, 2);

        const thread_count: usize = blk: {
            const t = thread_count_opt orelse cpu_threads;
            break :blk if (t == 0) 1 else t;
        };

        const ref_file = try std.Io.Dir.cwd().openFile(proc_init.io, ref_path, .{});
        defer ref_file.close(proc_init.io);
        const dist_file = try std.Io.Dir.cwd().openFile(proc_init.io, dist_path, .{});
        defer dist_file.close(proc_init.io);

        var ref_dec = try io.Y4mReader.init(allocator, proc_init.io, ref_file);
        defer ref_dec.deinit();
        var dist_dec = try io.Y4mReader.init(allocator, proc_init.io, dist_file);
        defer dist_dec.deinit();

        if (ref_dec.width != dist_dec.width or ref_dec.height != dist_dec.height)
            return fail("Input videos must have identical dimensions (got {d}x{d} vs {d}x{d})", .{ ref_dec.width, ref_dec.height, dist_dec.width, dist_dec.height }, 2);

        const w: u32 = @intCast(ref_dec.width);
        const h: u32 = @intCast(ref_dec.height);
        const y8_bytes: usize = @as(usize, w) * h;
        const c8_bytes: usize = @as(usize, (w + 1) / 2) * @as(usize, (h + 1) / 2);
        const frame8_bytes: usize = y8_bytes + 2 * c8_bytes;

        const FrameBufPair = struct {
            ref_raw: []u8,
            dist_raw: []u8,
        };

        const ReadyItem = struct {
            buf_idx: usize,
            frame_index: usize,
        };

        const VideoPool = struct {
            const Self = @This();

            allocator: std.mem.Allocator,
            io: std.Io,
            mutex: std.Io.Mutex = .init,
            has_free: std.Io.Condition = .init,
            has_ready: std.Io.Condition = .init,

            pairs: []FrameBufPair,
            free_stack: []usize,
            free_len: usize,

            ready_ring: []ReadyItem,
            ready_head: usize = 0,
            ready_tail: usize = 0,
            ready_count: usize = 0,
            done_producing: bool = false,

            scores: std.ArrayList(f64) = .empty,
            err: ?anyerror = null,

            pub fn init(alloc: std.mem.Allocator, sys_io: std.Io, capacity: usize, ref_bytes: usize, dist_bytes: usize) !Self {
                const pairs = try alloc.alloc(FrameBufPair, capacity);
                var initialized: usize = 0;
                errdefer {
                    for (pairs[0..initialized]) |p| {
                        alloc.free(p.ref_raw);
                        alloc.free(p.dist_raw);
                    }
                    alloc.free(pairs);
                }
                while (initialized < capacity) : (initialized += 1) {
                    const rb = try alloc.alloc(u8, ref_bytes);
                    errdefer alloc.free(rb);
                    const db = try alloc.alloc(u8, dist_bytes);
                    pairs[initialized] = .{ .ref_raw = rb, .dist_raw = db };
                }

                const free_stack = try alloc.alloc(usize, capacity);
                errdefer alloc.free(free_stack);
                for (0..capacity) |k| free_stack[k] = k;

                const ready_ring = try alloc.alloc(ReadyItem, capacity);
                return .{
                    .allocator = alloc,
                    .io = sys_io,
                    .pairs = pairs,
                    .free_stack = free_stack,
                    .free_len = capacity,
                    .ready_ring = ready_ring,
                };
            }

            pub fn deinit(self: *Self) void {
                for (self.pairs) |p| {
                    self.allocator.free(p.ref_raw);
                    self.allocator.free(p.dist_raw);
                }
                self.allocator.free(self.pairs);
                self.allocator.free(self.free_stack);
                self.allocator.free(self.ready_ring);
                self.scores.deinit(self.allocator);
                self.* = undefined;
            }

            pub fn acquireFree(self: *Self) usize {
                self.mutex.lockUncancelable(self.io);
                defer self.mutex.unlock(self.io);
                while (self.free_len == 0) {
                    self.has_free.waitUncancelable(self.io, &self.mutex);
                }
                self.free_len -= 1;
                return self.free_stack[self.free_len];
            }

            pub fn releaseFree(self: *Self, buf_idx: usize) void {
                self.mutex.lockUncancelable(self.io);
                defer self.mutex.unlock(self.io);
                self.free_stack[self.free_len] = buf_idx;
                self.free_len += 1;
                self.has_free.signal(self.io);
            }

            pub fn pushReady(self: *Self, buf_idx: usize, frame_index: usize) !void {
                self.mutex.lockUncancelable(self.io);
                defer self.mutex.unlock(self.io);
                if (frame_index >= self.scores.items.len)
                    try self.scores.resize(self.allocator, frame_index + 1);
                self.ready_ring[self.ready_tail] = .{ .buf_idx = buf_idx, .frame_index = frame_index };
                self.ready_tail = (self.ready_tail + 1) % self.ready_ring.len;
                self.ready_count += 1;
                self.has_ready.signal(self.io);
            }

            pub fn finishProducing(self: *Self) void {
                self.mutex.lockUncancelable(self.io);
                defer self.mutex.unlock(self.io);
                self.done_producing = true;
                self.has_ready.broadcast(self.io);
            }

            pub fn popReady(self: *Self) ?ReadyItem {
                self.mutex.lockUncancelable(self.io);
                defer self.mutex.unlock(self.io);
                while (self.ready_count == 0) {
                    if (self.done_producing) return null;
                    self.has_ready.waitUncancelable(self.io, &self.mutex);
                }
                const item = self.ready_ring[self.ready_head];
                self.ready_head = (self.ready_head + 1) % self.ready_ring.len;
                self.ready_count -= 1;
                return item;
            }

            pub fn storeScore(self: *Self, index: usize, score: f64) void {
                self.mutex.lockUncancelable(self.io);
                defer self.mutex.unlock(self.io);
                self.scores.items[index] = score;
            }

            pub fn setError(self: *Self, e: anyerror) void {
                self.mutex.lockUncancelable(self.io);
                defer self.mutex.unlock(self.io);
                if (self.err == null) self.err = e;
            }
        };

        const WorkerCtx = struct {
            allocator: std.mem.Allocator,
            pool: ?*VideoPool,
            ref_dec: *const io.Y4mReader,
            dist_dec: *const io.Y4mReader,
            width: u32,
            height: u32,
            y8_bytes: usize,
            c8_bytes: usize,
            progress: *std.atomic.Value(usize),
            ref_8bit: []u8,
            dist_8bit: []u8,
            workspace: ssim.Workspace,

            pub fn init(
                alloc: std.mem.Allocator,
                pool: ?*VideoPool,
                ref_d: *const io.Y4mReader,
                dist_d: *const io.Y4mReader,
                width: u32,
                height: u32,
                y8_b: usize,
                c8_b: usize,
                f8_b: usize,
                progress: *std.atomic.Value(usize),
            ) !@This() {
                const ref_8bit: []u8 = if (ref_d.bit_depth != .b8) try alloc.alloc(u8, f8_b) else &.{};
                errdefer if (ref_8bit.len > 0) alloc.free(ref_8bit);
                const dist_8bit: []u8 = if (dist_d.bit_depth != .b8) try alloc.alloc(u8, f8_b) else &.{};
                errdefer if (dist_8bit.len > 0) alloc.free(dist_8bit);
                return .{
                    .allocator = alloc,
                    .pool = pool,
                    .ref_dec = ref_d,
                    .dist_dec = dist_d,
                    .width = width,
                    .height = height,
                    .y8_bytes = y8_b,
                    .c8_bytes = c8_b,
                    .progress = progress,
                    .ref_8bit = ref_8bit,
                    .dist_8bit = dist_8bit,
                    .workspace = try ssim.Workspace.init(alloc, width, height),
                };
            }

            pub fn deinit(ctx: *@This()) void {
                if (ctx.ref_8bit.len > 0) ctx.allocator.free(ctx.ref_8bit);
                if (ctx.dist_8bit.len > 0) ctx.allocator.free(ctx.dist_8bit);
                ctx.workspace.deinit();
            }

            fn scorePair(ctx: *@This(), ref_raw: []const u8, dist_raw: []const u8) !f64 {
                const ref_b: []const u8 = if (ctx.ref_dec.bit_depth == .b8) ref_raw else blk: {
                    ctx.ref_dec.convertTo8Bit(ref_raw, ctx.ref_8bit);
                    break :blk ctx.ref_8bit;
                };
                const dist_b: []const u8 = if (ctx.dist_dec.bit_depth == .b8) dist_raw else blk: {
                    ctx.dist_dec.convertTo8Bit(dist_raw, ctx.dist_8bit);
                    break :blk ctx.dist_8bit;
                };

                const yb = ctx.y8_bytes;
                const cb = ctx.c8_bytes;
                const ref_yuv: ssim.Yuv420Frame = .{
                    .y = ref_b[0..yb],
                    .u = ref_b[yb .. yb + cb],
                    .v = ref_b[yb + cb .. yb + 2 * cb],
                    .full_range = ctx.ref_dec.full_range,
                };
                const dist_yuv: ssim.Yuv420Frame = .{
                    .y = dist_b[0..yb],
                    .u = dist_b[yb .. yb + cb],
                    .v = dist_b[yb + cb .. yb + 2 * cb],
                    .full_range = ctx.dist_dec.full_range,
                };

                const score = try ssim.computeSsimu2Yuv420WithWorkspace(
                    &ctx.workspace,
                    ref_yuv,
                    dist_yuv,
                    ctx.width,
                    ctx.height,
                );
                _ = ctx.progress.fetchAdd(1, .monotonic);
                return score;
            }

            pub fn worker(ctx: *@This()) void {
                const pool = ctx.pool.?;
                while (pool.popReady()) |item| {
                    const pair = pool.pairs[item.buf_idx];
                    const score = ctx.scorePair(pair.ref_raw, pair.dist_raw) catch |e| {
                        pool.releaseFree(item.buf_idx);
                        pool.setError(e);
                        continue;
                    };
                    pool.releaseFree(item.buf_idx);
                    pool.storeScore(item.frame_index, score);
                }
            }
        };

        if (thread_count == 1) {
            var scores_list: std.ArrayList(f64) = .empty;
            defer scores_list.deinit(allocator);

            const ref_raw = try allocator.alloc(u8, ref_dec.frame_bytes);
            defer allocator.free(ref_raw);
            const dist_raw = try allocator.alloc(u8, dist_dec.frame_bytes);
            defer allocator.free(dist_raw);

            var progress = std.atomic.Value(usize).init(0);
            var worker_ctx = try WorkerCtx.init(
                allocator,
                null,
                &ref_dec,
                &dist_dec,
                w,
                h,
                y8_bytes,
                c8_bytes,
                frame8_bytes,
                &progress,
            );
            defer worker_ctx.deinit();

            var produced: usize = 0;
            while (true) {
                const ref_ok = try ref_dec.readFrameInto(ref_raw);
                const dist_ok = try dist_dec.readFrameInto(dist_raw);

                if (!ref_ok and !dist_ok) break;
                if (!ref_ok or !dist_ok)
                    return fail("Input videos have different frame counts", .{}, 2);

                try scores_list.append(allocator, try worker_ctx.scorePair(ref_raw, dist_raw));
                produced += 1;

                if (!json_output) {
                    const done = progress.load(.monotonic);
                    print("\rFrames processed: {d} (queued/produced: {d})...", .{ done, produced });
                }
            }

            if (!json_output and produced > 0)
                print("\r" ++ @as([60]u8, @splat(' ')) ++ "\r", .{});

            if (scores_list.items.len == 0) return fail("No frames found in input videos", .{}, 2);

            const stats = computeStats(scores_list.items);

            if (json_output) {
                print(
                    \\{{"metric":"SSIMULACRA2","score":{d:.8},"frames":{d},"threads":{d},"stats":{{"stddev":{d:.8},"median":{d:.8},"p5":{d:.8},"p95":{d:.8},"min":{d:.8},"max":{d:.8}}}}}
                    \\
                , .{ stats.avg, stats.count, thread_count, stats.stddev, stats.median, stats.p5, stats.p95, stats.min, stats.max });
            } else {
                print("{d:.8}\n", .{stats.avg});
                print("frames:  {d}\n", .{stats.count});
                print("avg:     {d:.8}\n", .{stats.avg});
                print("stddev:  {d:.8}\n", .{stats.stddev});
                print("median:  {d:.8}\n", .{stats.median});
                print("p5:      {d:.8}\n", .{stats.p5});
                print("p95:     {d:.8}\n", .{stats.p95});
                print("min:     {d:.8}\n", .{stats.min});
                print("max:     {d:.8}\n", .{stats.max});
            }
            return;
        }

        const pool_capacity: usize = @max(8, thread_count + 2);
        var pool = try VideoPool.init(allocator, proc_init.io, pool_capacity, ref_dec.frame_bytes, dist_dec.frame_bytes);
        defer pool.deinit();

        var progress = std.atomic.Value(usize).init(0);

        var threads = try allocator.alloc(std.Thread, thread_count);
        defer allocator.free(threads);

        var worker_ctxs = try allocator.alloc(WorkerCtx, thread_count);
        var worker_ctxs_len: usize = 0;
        defer {
            for (worker_ctxs[0..worker_ctxs_len]) |*worker_ctx| worker_ctx.deinit();
            allocator.free(worker_ctxs);
        }

        while (worker_ctxs_len < worker_ctxs.len) : (worker_ctxs_len += 1) {
            worker_ctxs[worker_ctxs_len] = try WorkerCtx.init(
                allocator,
                &pool,
                &ref_dec,
                &dist_dec,
                w,
                h,
                y8_bytes,
                c8_bytes,
                frame8_bytes,
                &progress,
            );
        }

        for (0..thread_count) |ti| {
            threads[ti] = try std.Thread.spawn(.{}, WorkerCtx.worker, .{&worker_ctxs[ti]});
        }

        var produced: usize = 0;
        while (true) {
            const buf_idx = pool.acquireFree();
            const pair = pool.pairs[buf_idx];
            const ref_ok = try ref_dec.readFrameInto(pair.ref_raw);
            const dist_ok = try dist_dec.readFrameInto(pair.dist_raw);

            if (!ref_ok and !dist_ok) {
                pool.releaseFree(buf_idx);
                break;
            }
            if (!ref_ok or !dist_ok) {
                pool.releaseFree(buf_idx);
                pool.finishProducing();
                for (threads) |t| t.join();
                return fail("Input videos have different frame counts", .{}, 2);
            }

            try pool.pushReady(buf_idx, produced);
            produced += 1;

            if (!json_output) {
                const done = progress.load(.monotonic);
                print("\rFrames processed: {d} (queued/produced: {d})...", .{ done, produced });
            }
        }

        pool.finishProducing();
        for (threads) |t| t.join();

        if (pool.err) |e| return fail("SSIMULACRA2 computation failed: {s}", .{@errorName(e)}, 3);
        const scores_list = pool.scores;

        if (!json_output and produced > 0)
            print("\r" ++ @as([60]u8, @splat(' ')) ++ "\r", .{});

        if (scores_list.items.len == 0) return fail("No frames found in input videos", .{}, 2);

        const stats = computeStats(scores_list.items);

        if (json_output) {
            print(
                \\{{"metric":"SSIMULACRA2","score":{d:.8},"frames":{d},"threads":{d},"stats":{{"stddev":{d:.8},"median":{d:.8},"p5":{d:.8},"p95":{d:.8},"min":{d:.8},"max":{d:.8}}}}}
                \\
            , .{ stats.avg, stats.count, thread_count, stats.stddev, stats.median, stats.p5, stats.p95, stats.min, stats.max });
        } else {
            print("{d:.8}\n", .{stats.avg});
            print("frames:  {d}\n", .{stats.count});
            print("avg:     {d:.8}\n", .{stats.avg});
            print("stddev:  {d:.8}\n", .{stats.stddev});
            print("median:  {d:.8}\n", .{stats.median});
            print("p5:      {d:.8}\n", .{stats.p5});
            print("p95:     {d:.8}\n", .{stats.p95});
            print("min:     {d:.8}\n", .{stats.min});
            print("max:     {d:.8}\n", .{stats.max});
        }
        return;
    }

    const image_threads: usize = blk: {
        const t = thread_count_opt orelse cpu_threads;
        break :blk if (t == 0) 1 else t;
    };
    const use_threads = image_threads > 1;

    // decode the distorted image on a second thread while this one decodes the reference
    const Loader = struct {
        allocator: std.mem.Allocator,
        io: std.Io,
        path: []const u8,
        result: anyerror!io.Image = error.NotLoaded,

        fn run(self: *@This()) void {
            self.result = io.loadImage(self.allocator, self.io, self.path);
        }
    };
    var dist_loader: Loader = .{ .allocator = allocator, .io = proc_init.io, .path = dist_path };
    const loader_thread: ?std.Thread = if (use_threads)
        std.Thread.spawn(.{}, Loader.run, .{&dist_loader}) catch null
    else
        null;
    const ref_result = io.loadImage(allocator, proc_init.io, ref_path);
    if (loader_thread) |t| t.join() else dist_loader.run();

    var ref_image = ref_result catch |e| {
        if (dist_loader.result) |*img| img.deinit(allocator) else |_| {}
        return e;
    };
    defer ref_image.deinit(allocator);

    var dist_image = try dist_loader.result;
    defer dist_image.deinit(allocator);

    // Enforce matching original dimensions
    if (ref_image.width != dist_image.width or ref_image.height != dist_image.height)
        return fail("Input images must have identical dimensions (got {d}x{d} vs {d}x{d})", .{ ref_image.width, ref_image.height, dist_image.width, dist_image.height }, 2);

    // Avoid stripping alpha when both images are already 4-channel RGBA; otherwise normalize to RGB8
    const both_rgba = (ref_image.channels == 4 and dist_image.channels == 4);
    const score_channels: u32 = if (both_rgba) 4 else 3;

    const ref_needs_conv: bool = !both_rgba and ref_image.channels != 3;
    const ref_buf: []u8 = if (ref_needs_conv) try io.toRGB8(allocator, ref_image) else ref_image.data;
    defer if (ref_needs_conv) allocator.free(ref_buf);

    const dist_needs_conv: bool = !both_rgba and dist_image.channels != 3;
    const dist_buf: []u8 = if (dist_needs_conv) try io.toRGB8(allocator, dist_image) else dist_image.data;
    defer if (dist_needs_conv) allocator.free(dist_buf);

    // Allocate error map buffer if requested
    var error_map_buffer: ?[]u32 = null;
    defer if (error_map_buffer) |buf| allocator.free(buf);

    if (error_map_path != null) {
        const pixel_count = @as(usize, @intCast(ref_image.width)) * @as(usize, @intCast(ref_image.height));
        error_map_buffer = try allocator.alloc(u32, pixel_count);
    }

    const score_result = ssim.computeSsimu2Threaded(
        allocator,
        ref_buf,
        dist_buf,
        @intCast(ref_image.width),
        @intCast(ref_image.height),
        score_channels,
        error_map_buffer,
        image_threads,
    );
    const score = score_result catch |e| {
        switch (e) {
            ssim.Ssimu2Error.InvalidChannelCount => {
                return fail("Invalid channel count encountered.", .{}, 3);
            },
            ssim.Ssimu2Error.OutOfMemory => {
                return fail("Out of memory allocating working buffers.", .{}, 3);
            },
        }
    };

    // Save error map if requested
    if (error_map_path) |path| {
        if (error_map_buffer) |buf| {
            try io.saveErrorMap(allocator, proc_init.io, path, buf, @intCast(ref_image.width), @intCast(ref_image.height));
            if (!json_output) {
                print("Error map saved to: {s}\n", .{path});
            }
        }
    }

    if (json_output) {
        print(
            "{{\"metric\":\"SSIMULACRA2\",\"score\":{d:.8}}}\n",
            .{score},
        );
    } else print("{d:.8}\n", .{score});
    return;
}

const Stats = struct {
    avg: f64,
    count: usize,
    stddev: f64,
    median: f64,
    p5: f64,
    p95: f64,
    min: f64,
    max: f64,
};

fn computeStats(scores: []f64) Stats {
    var sum: f64 = 0;
    var min: f64 = scores[0];
    var max: f64 = scores[0];
    for (scores) |s| {
        sum += s;
        if (s < min) min = s;
        if (s > max) max = s;
    }
    const avg = sum / @as(f64, @floatFromInt(scores.len));

    var variance: f64 = 0;
    for (scores) |s| {
        const diff = s - avg;
        variance += diff * diff;
    }
    const stddev = @sqrt(variance / @as(f64, @floatFromInt(scores.len)));

    std.mem.sort(f64, scores, {}, std.sort.asc(f64));
    const median = scores[scores.len / 2];
    const p5 = scores[scores.len / 20];
    const p95 = scores[scores.len * 19 / 20];

    return .{
        .avg = avg,
        .count = scores.len,
        .stddev = stddev,
        .median = median,
        .p5 = p5,
        .p95 = p95,
        .min = min,
        .max = max,
    };
}

fn usage() void {
    print("\x1b[34mfssimu2\x1b[0m | {s}\n\n", .{VERSION});
    print(
        \\usage:
        \\  fssimu2 [options] <reference> <distorted>
        \\
        \\options:
        \\  --json                 output result as json
        \\  --err-map <out>        save error map to .png/.tga
        \\  -t, --threads <n>      worker threads (default: CPU threads)
        \\  -h, --help             show this help
        \\  -v, --version          show version information
    , .{});
    print("\n\n\x1b[37msRGB PNG, PNM/PAM, QOI, JPEG, WebP, AVIF, JXL, or Y4M input expected\x1b[0m\n", .{});
}

fn printVersion() void {
    const jpeg_version = c.LIBJPEG_TURBO_VERSION_NUMBER;
    const jpeg_major: comptime_int = jpeg_version / 1_000_000;
    const jpeg_minor: comptime_int = (jpeg_version / 1_000) % 1_000;
    const jpeg_patch: comptime_int = jpeg_version % 1_000;
    const jpeg_simd: bool = c.WITH_SIMD != 0;

    const webp_version = c.WebPGetDecoderVersion();
    const webp_major = webp_version >> 16;
    const webp_minor = (webp_version >> 8) & 0xFF;
    const webp_patch = webp_version & 0xFF;

    const avif_major: comptime_int = c.AVIF_VERSION_MAJOR;
    const avif_minor: comptime_int = c.AVIF_VERSION_MINOR;
    const avif_patch: comptime_int = c.AVIF_VERSION_PATCH;
    print("fssimu2 {s}\n", .{VERSION});
    print("libjpeg-turbo {d}.{d}.{d} ", .{ jpeg_major, jpeg_minor, jpeg_patch });
    print("[simd: {}]\n", .{jpeg_simd});
    print("libwebp {d}.{d}.{d}\n", .{ webp_major, webp_minor, webp_patch });
    print("libavif {d}.{d}.{d}\n", .{ avif_major, avif_minor, avif_patch });
    const jxl_version = c.JxlDecoderVersion();
    print("libjxl {d}.{d}.{d}\n", .{ jxl_version / 1000000, jxl_version / 1000 % 1000, jxl_version % 1000 });
}

fn usageExtra(msg: []const u8) void {
    print("Error: {s}\n\n", .{msg});
    usage();
}

fn fail(comptime fmt: []const u8, args: anytype, code: u8) void {
    print("Error: " ++ fmt ++ "\n", args);
    std.process.exit(code);
}
