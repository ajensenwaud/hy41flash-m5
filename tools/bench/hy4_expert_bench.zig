//! One decode step's routed Hy4-flash experts on the fast EXL3 kernels, by bit width (synthetic weights).
const std = @import("std");
const mtl = @import("metal");
const fast = @import("core/exl3_fast.zig");
const ex = @import("core/exl3_projection.zig");
pub const safetensors = @import("core/safetensors.zig");
pub const checkpoint_file_cache = @import("core/checkpoint_file_cache.zig");
pub const quant = @import("core/quant/quant.zig");
pub const exl3_load = @import("core/exl3_load.zig");
pub const exl3_layout = @import("core/exl3_layout.zig");
pub const exl3_format = @import("core/exl3_format.zig");
pub const exl3_fast_dispatch = @import("core/exl3_fast_dispatch.zig");

const opts = mtl.ResourceOptions.shared;
const width = 1536;
const experts = 512;
const picks = 16;
const layers = 41;
const max_rows = 8;

const Case = struct { name: []const u8, opts: fast.encode.Options, hot: bool = false, share: bool = false };
const cases = [_]Case{
    .{ .name = "32 columns", .opts = .{ .direct = true, .force_moe128 = false } },
};

fn noise(b: mtl.Buffer, seed: *u64) void {
    for (b.slice(u64, b.length() / 8)) |*v| {
        seed.* ^= seed.* << 13;
        seed.* ^= seed.* >> 7;
        seed.* ^= seed.* << 17;
        v.* = seed.*;
    }
}

pub fn main() !void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    const queue = try device.queue();
    var pipes = try fast.Pipelines.load(device);
    defer pipes.deinit();
    var seed: u64 = 0x9e3779b97f4a7c15;
    var prng = std.Random.DefaultPrng.init(41);
    const rand = prng.random();
    const stride = width * width / 2;
    const slots_max = max_rows * picks;
    const scales = try device.buffer(width * 2, opts);
    for (scales.slice(f16, width)) |*v| v.* = 1.0;
    const trellis = [3]mtl.Buffer{ try device.buffer(experts * stride, opts), try device.buffer(experts * stride, opts), try device.buffer(experts * stride, opts) };
    for (trellis) |t| noise(t, &seed);
    const x = try device.buffer(slots_max * width * 2, opts);
    for (x.slice(u16, slots_max * width), 0..) |*v, i| v.* = @intCast(0x3c00 + i % 64);
    const mid = try device.buffer(2 * slots_max * width * 2, opts);
    const out = try device.buffer(slots_max * width * 2, opts);
    const scratch = try device.buffer(try fast.moeScratchBytes(width, width, slots_max), opts);
    const gate_up = try device.buffer(2 * experts * @sizeOf(ex.ExpertDescriptor), opts);
    const down = try device.buffer(experts * @sizeOf(ex.ExpertDescriptor), opts);
    const ids = try device.buffer(layers * 3 * slots_max * 4, opts);
    const rows_in = try device.buffer(2 * slots_max * 4, opts);

    for (cases) |c| {
        for (trellis, 0..) |t, side| for (0..experts) |i| {
            const m: ex.Matrix = .{ .trellis = .{ .buffer = t, .offset = (if (c.hot) i % 4 else i) * stride }, .suh = .{ .buffer = scales }, .svh = .{ .buffer = scales }, .k = width, .n = width, .width = .{ .halves = if (side == 2 or i % 4 == 0) 8 else 6 }, .codebook = .mul1 };
            const d = try ex.descriptor(m);
            if (side < 2) gate_up.slice(ex.ExpertDescriptor, 2 * experts)[side * experts + i] = d else down.slice(ex.ExpertDescriptor, experts)[i] = d;
        };
        for ([_]u32{ 1, 4 }) |rows| {
            const slots = rows * picks;
            for (0..2 * slots) |i| rows_in.slice(u32, 2 * slots)[i] = @intCast(i % slots / picks);
            var times: [15]f64 = undefined;
            for (0..19) |rep| {
                const all = ids.slice(u32, layers * 3 * slots_max);
                for (0..layers) |l| for (0..rows) |r| {
                    var order: [experts]u32 = undefined;
                    for (&order, 0..) |*v, i| v.* = @intCast(i);
                    for (0..picks) |p| {
                        std.mem.swap(u32, &order[p], &order[rand.intRangeLessThan(usize, p, experts)]);
                        const at = l * 3 * slots_max + r * picks + p;
                        all[at] = order[p];
                        all[at + slots] = order[p] + experts;
                        all[at + 2 * slots_max] = order[p];
                    }
                };
                const inner = mtl.objc.Pool.push();
                defer inner.pop();
                const cb = queue.commandBuffer();
                const e = cb.compute(.concurrent);
                for (trellis) |t| e.useResource(t, mtl.ResourceUsage.read);
                e.useResource(scales, mtl.ResourceUsage.read);
                for (0..layers) |l| {
                    const base = l * 3 * slots_max * 4;
                    try fast.encode.encodeIndexed(&pipes, e, .{ .descriptors = .{ .buffer = gate_up }, .count = 2 * experts, .k = width, .n = width }, .{ .buffer = x }, .{ .buffer = mid }, .{ .buffer = scratch }, .{ .count = 2 * slots, .x_stride = width, .y_stride = width, .input_ids = .{ .buffer = rows_in }, .input_rows = rows, .routes = .{ .ids = .{ .buffer = ids, .offset = base } } }, c.opts);
                    e.barrier();
                    try fast.encode.encodeIndexed(&pipes, e, .{ .descriptors = .{ .buffer = down }, .count = experts, .k = width, .n = width }, .{ .buffer = x }, .{ .buffer = out }, .{ .buffer = scratch }, .{ .count = slots, .x_stride = width, .y_stride = width, .routes = .{ .ids = .{ .buffer = ids, .offset = base + 2 * slots_max * 4 } } }, c.opts);
                    e.barrier();
                }
                e.end();
                cb.commit();
                cb.wait();
                if (cb.failure()) |why| {
                    std.debug.print("GPU failure: {s}\n", .{why});
                    return error.GpuFailure;
                }
                if (rep >= 4) times[rep - 4] = cb.gpuSeconds() * 1e3;
            }
            std.mem.sort(f64, &times, {}, std.sort.asc(f64));
            std.debug.print("{s:14} {d} rows: median {d:6.2} ms, best {d:6.2} ms\n", .{ c.name, rows, times[7], times[0] });
        }
    }
}
