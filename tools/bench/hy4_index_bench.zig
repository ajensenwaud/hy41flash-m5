//! The index search's three steps at depth, rows 1, 4 and 512 (synthetic keys).
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");

pub fn main() !void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const d = try mtl.Device.init();
    const q = try d.queue();
    var gpa = std.heap.DebugAllocator(.{}).init;
    const text = try @import("core/frags.zig").source(d, gpa.allocator(), sources.hy4_flash_index_scores_nax);
    const units = try mtl.Library.fromSource(d, text, mtl.CompileOptions.mlx());
    const lib = try mtl.Library.fromSource(d, sources.hy4_flash_index_recall, mtl.CompileOptions.mlx());
    const pipes = [3]mtl.Pipeline{ try mtl.Pipeline.init(d, units, "tf_hy4_group_scores_nax", false), try mtl.Pipeline.init(d, lib, "tf_hy4_recall_screened", false), try mtl.Pipeline.init(d, lib, "tf_hy4_recall_groups", false) };
    const opts = mtl.ResourceOptions.shared;
    const most: usize = 262272;
    const cap: u32 = 512;
    var prng = std.Random.DefaultPrng.init(41);
    const rng = prng.random();
    const query = try d.buffer(cap * 16 * 128 * 2, opts);
    const keys = try d.buffer(most * 128 * 2, opts);
    const weights = try d.buffer(cap * 16 * 2, opts);
    for ([_]mtl.Buffer{ query, keys, weights }) |b| for (b.slice(u16, b.length() / 2)) |*v| {
        v.* = @truncate(@as(u32, @bitCast(rng.floatNorm(f32))) >> 16);
    };
    const at = try d.buffer(cap * 8, opts);
    const scores = try d.buffer(cap * most * 4, opts);
    const tops = try d.buffer(cap * (most + 31) / 32 * 4, opts);
    const tokens = try d.buffer(cap * 2048 * 4, opts);
    const counts = try d.buffer(cap * 4, opts);
    for ([_]u32{ 8192, 65536, 262144 }) |groups| for ([_]u32{ 1, 4, 512 }) |rows| {
        for (at.slice([2]u32, rows)) |*r| r.* = .{ 0, groups * 4 - 1 };
        const shape = [3]u32{ rows, @intCast(most), 512 };
        var times: [3][9]f64 = undefined;
        for (0..11) |rep| for (0..3) |part| {
            const cb = q.commandBuffer();
            const e = cb.compute(.concurrent);
            for (0..12) |_| {
                e.setPipeline(pipes[part]);
                if (part < 2) {
                    for ([_]mtl.Buffer{ query, keys, weights, at, scores }, 0..) |b, i| e.setBuffer(b, 0, i);
                    e.setValue(shape, 5);
                    e.setValue(@as(f32, 0.02209708691207961), 6);
                    if (part == 0) e.setBuffer(tops, 0, 7) else e.setValue(@as(f32, 15), 7);
                    for ([_]mtl.Buffer{ tops, tokens, counts }, 8..) |b, i| e.setBuffer(b, 0, i);
                } else {
                    for ([_]mtl.Buffer{ scores, at, tokens, counts }, 0..) |b, i| e.setBuffer(b, 0, i);
                    e.setValue(shape, 4);
                }
                if (part == 0) e.dispatchGroups(mtl.Size.of((groups + 31) / 32, (rows + 15) / 16, 1), mtl.Size.of(128, 1, 1)) else e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
                e.barrier();
            }
            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure() != null) return error.GpuFailure;
            if (rep >= 2) times[part][rep - 2] = cb.gpuSeconds() * 1e3;
        };
        for (&times) |*t| std.mem.sort(f64, t, {}, std.sort.asc(f64));
        var left: usize = 0;
        for (scores.slice(f32, groups)) |v| left += @intFromBool(v != -std.math.inf(f32));
        std.debug.print("{d:7} deep, {d:3} rows: 12 layers score {d:6.2} screened {d:6.2} (left {d}) old recall {d:6.2} ms\n", .{ groups * 4, rows, times[0][4], times[1][4], left, times[2][4] });
    };
}
