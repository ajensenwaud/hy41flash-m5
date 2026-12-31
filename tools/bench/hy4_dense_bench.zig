//! One decode step's dense Hy4-flash projections at their real shapes: MLX affine against EXL3 on tensor units.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const lane = tf.lane_projection;
const ex = tf.exl3_projection;
const nax = tf.exl3_nax;

const opts = mtl.ResourceOptions.shared;
/// n, k, how many the model has; kv_b is left out (Metal absorbs it into attention).
const shapes = [_][3]usize{
    .{ 3072, 16384, 30 }, .{ 16384, 3072, 30 }, .{ 3072, 8192, 12 },  .{ 8192, 3072, 12 }, .{ 16384, 1024, 30 },
    .{ 8192, 1024, 12 },  .{ 1024, 3072, 42 },  .{ 1536, 3072, 123 }, .{ 3072, 1536, 82 }, .{ 13824, 3072, 2 },
    .{ 3072, 13824, 1 },  .{ 120832, 3072, 1 },
};
const max_rows = 1024;
var tiled = false;
const Item = union(enum) {
    affine: struct { p: *const lane.Projection, prompt: *const lane.Projection, w: mtl.Buffer, sb: mtl.Buffer },
    exl3: ex.Matrix,
    units: struct { m: ex.Matrix, r: mtl.Buffer },
};

fn noise(b: mtl.Buffer, seed: *u64) void {
    for (b.slice(u64, b.length() / 8)) |*v| {
        seed.* ^= seed.* << 13;
        seed.* ^= seed.* >> 7;
        seed.* ^= seed.* << 17;
        v.* = seed.*;
    }
}

fn step(queue: mtl.Queue, pipes: *const ex.Pipelines, units: *const nax.Pipelines, items: []const Item, x: mtl.Buffer, y: mtl.Buffer, s: mtl.Buffer, rows: u32) !f64 {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.compute(.concurrent);
    errdefer e.end();
    for (items) |it| {
        switch (it) {
            .affine => |a| try (if (rows > 8) a.prompt else a.p).encode(e, .{ .buf = x }, .{ .buf = a.w }, .{ .buf = a.sb }, .{ .buf = y }, rows),
            .units => |u| {
                const r: ex.Rows = .{ .count = rows, .x_stride = u.m.k, .y_stride = u.m.n, .output = .bf16 };
                const kind = nax.FastKind.from(.mul1, u.m.width.halves).?;
                if (!tiled) try units.encode(pipes, e, u.m, kind, u.r, 0, .{ .buffer = x }, .{ .buffer = y }, .{ .buffer = s }, r) else {
                    const sums: usize = try ex.rotatedBytes(u.m.k, rows);
                    try nax.encodeRotateIn(pipes, e, u.m, .{ .buffer = x }, .{ .buffer = s }, r);
                    e.barrier();
                    var at: usize = 0;
                    while (at < rows) : (at += 64) try units.encodeMatmul(e, u.m, kind, u.r, 0, .{ .buffer = s, .offset = at * u.m.k * 2 }, .{ .buffer = s, .offset = sums + at * u.m.n * 4 }, @min(64, rows - at));
                    e.barrier();
                    try nax.encodeRotateOut(pipes, e, u.m, .{ .buffer = s, .offset = sums }, .{ .buffer = y }, r);
                }
            },
            .exl3 => |m| try ex.encode(pipes, e, m, .{ .buffer = x }, .{ .buffer = y }, .{ .buffer = s }, .{ .count = rows, .x_stride = m.k, .y_stride = m.n, .output = .bf16 }),
        }
        e.barrier();
    }
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |why| {
        std.debug.print("GPU failure: {s}\n", .{why});
        return error.GpuFailure;
    }
    return cb.gpuSeconds() * 1e3;
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    const queue = try device.queue();
    const x = try device.buffer(16384 * 2 * max_rows, opts);
    const y = try device.buffer(120832 * 2 * max_rows, opts);
    const s = try device.buffer(1 << 30, opts);
    for (x.slice(u16, 16384 * max_rows), 0..) |*v, i| v.* = @intCast(0x3c00 + i % 64);
    var seed: u64 = 0x9e3779b97f4a7c15;
    var units = try nax.Pipelines.load(device);
    defer units.deinit();
    const cases = [_]struct { exl3: bool, bits: u8, split: u32, units: bool = false }{
        .{ .exl3 = false, .bits = 4, .split = 0 },
        .{ .exl3 = true, .bits = 4, .split = 0, .units = true },
        .{ .exl3 = true, .bits = 5, .split = 0, .units = true },
    };
    for (cases) |c| {
        var arena_state = std.heap.ArenaAllocator.init(gpa);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        var pipes = try ex.Pipelines.loadWith(device, .{ .split_k = c.split });
        defer pipes.deinit();
        var items: std.ArrayList(Item) = .empty;
        var owned: std.ArrayList(mtl.Buffer) = .empty;
        defer for (owned.items) |b| b.deinit();
        var weights: usize = 0;
        var bytes: usize = 0;
        for (shapes) |nk| {
            const n, const k, const count = nk;
            const p = try arena.create(lane.Projection);
            // metal_tensor_qkv.denseLayout with its inline sums, as Hy4's passes of up to 8 rows run
            const l: lane.Layout = .{ .n = n, .k = k, .sk = if (k < 2048) 2 else if (k <= 4096) 4 else 8, .format = .{ .bits = c.bits, .group = 64 }, .reg = true, .precompute_sums = true, .inline_sums = true, .rows = 512 };
            if (!c.exl3) p.* = try lane.Projection.init(arena, device, l);
            const prompt = try arena.create(lane.Projection);
            var pl = l;
            pl.inline_sums = false;
            pl.rows = max_rows;
            pl.row_blocks = false;
            if (!c.exl3) prompt.* = try lane.Projection.init(arena, device, pl);
            for (0..count) |_| {
                weights += n * k;
                if (c.exl3) {
                    const t = try device.buffer(n * k * c.bits / 8, opts);
                    const su = try device.buffer(k * 2, opts);
                    const sv = try device.buffer(n * 2, opts);
                    noise(t, &seed);
                    for (su.slice(f16, k)) |*v| v.* = 1.125;
                    for (sv.slice(f16, n)) |*v| v.* = 0.875;
                    try owned.appendSlice(arena, &.{ t, su, sv });
                    bytes += n * k * c.bits / 8;
                    const mat: ex.Matrix = .{ .trellis = .{ .buffer = t }, .suh = .{ .buffer = su }, .svh = .{ .buffer = sv }, .k = k, .n = n, .width = .{ .halves = @as(u16, c.bits) * 2 }, .codebook = .mul1 };
                    if (c.units) {
                        const rep = try device.buffer(try nax.repackedBytes(k, n, mat.width), opts);
                        try owned.append(arena, rep);
                        const cb = queue.commandBuffer();
                        const e = cb.compute(.concurrent);
                        try units.encodeRepack(e, mat, rep, 0);
                        e.end();
                        cb.commit();
                        cb.wait();
                        try items.append(arena, .{ .units = .{ .m = mat, .r = rep } });
                    } else try items.append(arena, .{ .exl3 = mat });
                } else {
                    const w = try device.buffer(l.weightWords() * 4, opts);
                    const sb = try device.buffer(l.metadataElements() * 2, opts);
                    noise(w, &seed);
                    for (sb.slice(u16, l.metadataElements())) |*v| v.* = 0x3c00;
                    try owned.appendSlice(arena, &.{ w, sb });
                    bytes += l.weightWords() * 4 + l.metadataElements() * 2;
                    try items.append(arena, .{ .affine = .{ .p = p, .prompt = prompt, .w = w, .sb = sb } });
                }
            }
        }
        for ([_]u32{ 1, 8, 64, 1024, 1024 }, 0..) |rows, ri| {
            tiled = ri == 4;
            if (tiled and !c.units) continue;
            // the portable kernels are only asked about decode
            if (rows > 8 and c.exl3 and !c.units) continue;
            for (0..if (rows > 8) @as(usize, 1) else 4) |_| _ = try step(queue, &pipes, &units, items.items, x, y, s, rows);
            var times: [15]f64 = undefined;
            for (&times) |*t| t.* = try step(queue, &pipes, &units, items.items, x, y, s, rows);
            std.mem.sort(f64, &times, {}, std.sort.asc(f64));
            std.debug.print("{s} {d}-bit split={d} rows={d} tiled={}: median {d:.2} ms, best {d:.2} ms, {d:.2} GB, {d:.2} B weights\n", .{ if (c.units) "units " else if (c.exl3) "EXL3  " else "affine", c.bits, c.split, rows, tiled, times[7], times[0], @as(f64, @floatFromInt(bytes)) / 1e9, @as(f64, @floatFromInt(weights)) / 1e9 });
        }
    }
}
