//! One prompt chunk's routed Hy4-flash experts: rows a few at a time against one grouped tensor-unit launch (synthetic weights).
const std = @import("std");
const mtl = @import("metal");
const ex = @import("core/exl3_projection.zig");
const moe = @import("core/exl3_tensorops_moe.zig");
const experts_metal = @import("families/hy4_flash/metal_exl3_experts.zig");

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
const layers = 6;

const Owner = struct {
    d: mtl.Device,
    pub fn alloc(self: Owner, n: usize) !mtl.Buffer {
        return self.d.buffer(n, opts);
    }
};

pub fn main() !void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    const queue = try device.queue();
    const owner: Owner = .{ .d = device };
    var plain = try experts_metal.Kernels.load(device);
    var tensor = try moe.Pipelines.load(device);
    const stride = width * width / 2;
    const held = try device.buffer(3 * experts * stride, opts);
    var seed: u64 = 0x9e3779b97f4a7c15;
    for (held.slice(u64, held.length() / 8)) |*v| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        v.* = seed;
    }
    const scales = try device.buffer(width * 2, opts);
    for (scales.slice(f16, width)) |*v| v.* = 1.0;
    const gate_up = try device.buffer(2 * experts * @sizeOf(ex.ExpertDescriptor), opts);
    const down = try device.buffer(experts * @sizeOf(ex.ExpertDescriptor), opts);
    for (0..3) |side| for (0..experts) |i| {
        const halves: u16 = if (side == 2 or i % 4 == 0) 8 else 6;
        const d = try ex.descriptor(.{ .trellis = .{ .buffer = held, .offset = (side * experts + i) * stride }, .suh = .{ .buffer = scales }, .svh = .{ .buffer = scales }, .k = width, .n = width, .width = .{ .halves = halves }, .codebook = .mul1 });
        if (side < 2) gate_up.slice(ex.ExpertDescriptor, 2 * experts)[side * experts + i] = d else down.slice(ex.ExpertDescriptor, experts)[i] = d;
    };
    const w: experts_metal.Weights = .{ .gate_up = gate_up, .down = down, .held = .{ held, scales }, .count = experts };
    const most = 512;
    const x = try device.buffer(most * width * 2, opts);
    for (x.slice(u16, most * width), 0..) |*v, i| v.* = @intCast(0x3c00 + i % 64);
    const ids = try device.buffer(most * picks * 4, opts);
    const act = try device.buffer(most * picks * width * 2, opts);
    const pair = try device.buffer(2 * most * picks * width * 2, opts);
    const out = try device.buffer(most * picks * width * 4, opts);
    const s = try experts_metal.Scratch.init(owner, 24, picks, width, width);
    var prng = std.Random.DefaultPrng.init(41);
    for ([_]u32{ 32, 64, 128, 256, 512 }) |rows| for ([_]bool{ false, true }) |grouped| {
        var times: [7]f64 = undefined;
        for (0..9) |rep| {
            const all = ids.slice(u32, rows * picks);
            for (0..rows) |r| for (0..picks) |p| {
                all[r * picks + p] = @intCast((prng.random().uintLessThan(u32, experts / picks)) * picks + p);
            };
            const inner = mtl.objc.Pool.push();
            defer inner.pop();
            const cb = queue.commandBuffer();
            const e = cb.compute(.concurrent);
            e.useResource(held, mtl.ResourceUsage.read);
            e.useResource(scales, mtl.ResourceUsage.read);
            for (0..layers) |_| if (!grouped) {
                try plain.run(e, w, s, .{ .buffer = x }, .{ .buffer = ids }, .{ .buffer = act }, .{ .buffer = out }, .{ .rows = rows, .picks = picks, .width = width, .inner = width, .limit = 10 });
            } else {
                const slots = rows * picks;
                for (0..2) |side| moe.encodeProjection(&tensor, e, .{ .buffer = gate_up, .offset = side * experts * @sizeOf(ex.ExpertDescriptor) }, .{ .buffer = ids }, .{ .buffer = x }, .{ .buffer = pair, .offset = side * slots * width * 2 }, rows, experts, picks, width, width, width, 0);
                e.setPipeline(plain.act);
                e.setBuffer(pair, 0, 0);
                e.setBuffer(pair, @as(usize, slots) * width * 2, 1);
                e.setBuffer(act, 0, 2);
                e.setValue(@as(f32, 10), 3);
                e.dispatchThreads(mtl.Size.of(slots * width, 1, 1), mtl.Size.of(256, 1, 1));
                e.barrier();
                moe.encodeProjection(&tensor, e, .{ .buffer = down }, .{ .buffer = ids }, .{ .buffer = act }, .{ .buffer = out }, rows, experts, picks, width, width, width, 1);
            };
            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure()) |why| {
                std.debug.print("GPU failure: {s}\n", .{why});
                return error.GpuFailure;
            }
            if (rep >= 2) times[rep - 2] = cb.gpuSeconds() * 1e3 / layers;
        }
        std.mem.sort(f64, &times, {}, std.sort.asc(f64));
        std.debug.print("{d:4} rows {s:12}: {d:7.2} ms a layer (best {d:.2}), {d:.0} tok/s over 41 layers\n", .{ rows, if (grouped) "tensor units" else "now", times[3], times[0], @as(f64, @floatFromInt(rows)) / (times[3] * 41e-3) });
    };
    tensor.deinit();
    plain.deinit();
}
